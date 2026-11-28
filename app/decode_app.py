"""Decode process (Flask service on port 8002).

Takes over a job after the prefill process has produced its first token.
Handover plan per job:

  * The decode process may recompute the first R prompt tokens locally
    (bounded by the recompute budget).
  * The remaining (N - R) KV rows are fetched over HTTP from the prefill
    process, each response body counted against the transfer-byte budget.
  * Preparation runs in small chunks in a worker thread and can be interrupted
    after any chunk. A retry resumes from the already-prepared state, reusing
    that KV for free; only newly transferred bytes / newly recomputed tokens
    are charged against the original budgets.
  * Once preparation finishes, tokens are generated one at a time. The first
    token was computed by the prefill process; every later token is computed
    here.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request

import numpy as np
from flask import Flask, jsonify, request

from model import (
    KV_BYTES_PER_TOKEN,
    greedy_id,
    kv_body_bytes,
    load_weights,
    new_cache,
    parse_kv_slice,
    recompute_prefix,
    step,
)

WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS", "/data/weights.npz")
PREFILL_URL = os.environ.get("PREFILL_URL", "http://127.0.0.1:8001")
RECOMPUTE_CHUNK = int(os.environ.get("RECOMPUTE_CHUNK", "2"))
TRANSFER_CHUNK = int(os.environ.get("TRANSFER_CHUNK", "2"))
STEP_DELAY = float(os.environ.get("DECODE_STEP_DELAY", "0.15"))
HTTP_TIMEOUT = float(os.environ.get("HTTP_TIMEOUT", "10"))

app = Flask(__name__)
WEIGHTS = load_weights(WEIGHTS_PATH)

_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_cond = threading.Condition(_lock)


def _public(j: dict) -> dict:
    return {
        "job_id": j["job_id"],
        "source_prefill_job": j["source_prefill_job"],
        "prompt": j["prompt"],
        "gen_len": j["gen_len"],
        "status": j["status"],
        "process": "decode",
        # Handover plan and budgets
        "plan_recompute_tokens": j["plan_recompute"],
        "plan_transfer_tokens": j["plan_transfer"],
        "recompute_budget": j["recompute_budget"],
        "transfer_budget_bytes": j["transfer_budget"],
        # Actual usage (cumulative across retries)
        "recompute_used": j["recompute_used"],
        "transfer_used_bytes": j["transfer_used"],
        "recompute_remaining": max(0, j["recompute_budget"] - j["recompute_used"]),
        "transfer_remaining_bytes": max(0, j["transfer_budget"] - j["transfer_used"]),
        # Preparation progress
        "prepared_recompute": j["prepared_recompute"],
        "prepared_transfer": j["prepared_transfer"],
        "interrupt_after_suffix": j["interrupt_after"],
        "interrupted": j["interrupted"],
        # Generation
        "first_token": j["first_token"],
        "generated": j["generated"],
        "tokens": j["tokens"],
        "attempts": j["attempts"],
        "reason": j.get("reason"),
        "error": j.get("error"),
    }


def _plan(prompt_len: int, transfer_budget: int, recompute_budget: int):
    """Decide how many KV rows to transfer vs recompute.

    Recomputing one prefix token saves KV_BYTES_PER_TOKEN of transfer but
    consumes one unit of the recompute budget. Pick the smallest recompute
    count that makes the plan fit both limits; return None if impossible.
    """
    max_by_transfer = transfer_budget // KV_BYTES_PER_TOKEN
    max_transfer = min(prompt_len, max_by_transfer)
    need_recompute = prompt_len - max_transfer
    if need_recompute < 0:
        need_recompute = 0
    if need_recompute > recompute_budget:
        return None
    return need_recompute, prompt_len - need_recompute


def _fetch_kv_slice(source_job: str, start: int, end: int) -> bytes:
    url = (f"{PREFILL_URL}/jobs/{source_job}/kv"
           f"?start={start}&end={end}")
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        return resp.read()


def _do_recompute_chunk(job: dict) -> bool:
    """Recompute up to RECOMPUTE_CHUNK prefix tokens. Returns False on failure."""
    target = min(job["plan_recompute"],
                 job["prepared_recompute"] + RECOMPUTE_CHUNK)
    while job["prepared_recompute"] < target:
        pos = job["prepared_recompute"]
        if job["recompute_used"] + 1 > job["recompute_budget"]:
            job["status"] = "failed"
            job["reason"] = (
                f"recompute budget exhausted: need token at position {pos} "
                f"but only {job['recompute_budget']} recompute tokens allowed")
            return False
        step(job["prompt"][pos], pos, WEIGHTS, job["cache"])
        job["prepared_recompute"] += 1
        job["recompute_used"] += 1
        time.sleep(STEP_DELAY)
    return True


def _do_transfer_chunk(job: dict) -> bool:
    """Fetch up to TRANSFER_CHUNK suffix KV rows and append them to cache."""
    r = job["plan_recompute"]
    n = len(job["prompt"])
    have = job["prepared_transfer"]
    end_offset = min(job["plan_transfer"], have + TRANSFER_CHUNK)
    start, end = r + have, r + end_offset
    if start >= end:
        return True
    try:
        body = _fetch_kv_slice(job["source_prefill_job"], start, end)
    except (urllib.error.URLError, urllib.error.HTTPError, OSError) as exc:
        job["status"] = "failed"
        job["reason"] = f"KV transfer request failed: {exc}"
        return False

    n_tokens = end - start
    if len(body) != kv_body_bytes(n_tokens):
        job["status"] = "failed"
        job["reason"] = (f"KV body size mismatch: got {len(body)} bytes, "
                         f"expected {kv_body_bytes(n_tokens)}")
        return False
    if job["transfer_used"] + len(body) > job["transfer_budget"]:
        job["status"] = "failed"
        job["reason"] = (
            f"transfer budget exhausted: chunk of {len(body)} bytes would "
            f"exceed {job['transfer_budget']} bytes "
            f"(already used {job['transfer_used']})")
        return False

    slc = parse_kv_slice(body, n_tokens)
    job["cache"]["K"] = np.vstack([job["cache"]["K"], slc["K"]])
    job["cache"]["V"] = np.vstack([job["cache"]["V"], slc["V"]])
    job["prepared_transfer"] = end_offset
    job["transfer_used"] += len(body)  # only real payload counts
    time.sleep(STEP_DELAY)
    return True


def _preparation_worker() -> None:
    while True:
        with _cond:
            job = None
            for j in _jobs.values():
                if j["status"] == "preparing":
                    job = j
                    break
            if job is None:
                _cond.wait(timeout=0.2)
                continue

        ok = True
        # Phase 1: local prefix recomputation.
        if ok and job["prepared_recompute"] < job["plan_recompute"]:
            ok = _do_recompute_chunk(job)
        # Phase 2: suffix KV transfer from the prefill process.
        if ok and (job["prepared_recompute"] >= job["plan_recompute"]
                   and job["prepared_transfer"] < job["plan_transfer"]):
            ok = _do_transfer_chunk(job)

        with _cond:
            if not ok:
                _cond.notify_all()
                continue
            done = (job["prepared_recompute"] >= job["plan_recompute"]
                    and job["prepared_transfer"] >= job["plan_transfer"])
            if done:
                expected = len(job["prompt"])
                if job["cache"]["K"].shape[0] != expected:
                    job["status"] = "failed"
                    job["reason"] = ("internal error: prepared cache rows "
                                     f"{job['cache']['K'].shape[0]} != "
                                     f"prompt length {expected}")
                else:
                    job["status"] = "ready"
                    job["interrupted"] = False
            elif job["interrupt_requested"]:
                # Simulated/real interruption after a chunk boundary.
                job["status"] = "interrupted"
                job["interrupted"] = True
                job["reason"] = (
                    f"interrupted after preparing "
                    f"{job['prepared_recompute']} recompute + "
                    f"{job['prepared_transfer']} transferred KV rows; "
                    f"{job['transfer_used']} transfer bytes and "
                    f"{job['recompute_used']} recompute tokens already spent")
            # Auto-interrupt armed via handover parameter.
            elif (job["interrupt_after"] is not None
                  and job["prepared_transfer"] >= job["interrupt_after"]
                  and not done):
                job["interrupt_requested"] = True
                job["status"] = "interrupted"
                job["interrupted"] = True
                job["reason"] = (
                    f"simulated interruption: suffix KV prepared "
                    f"{job['prepared_transfer']}/{job['plan_transfer']} "
                    f"(threshold {job['interrupt_after']}); "
                    f"{job['transfer_used']} transfer bytes / "
                    f"{job['recompute_used']} recompute tokens used so far")
            _cond.notify_all()


threading.Thread(target=_preparation_worker, name="decode-worker",
                 daemon=True).start()


@app.post("/handoff")
def handoff():
    data = request.get_json(force=True)
    prompt = [int(x) for x in data["prompt"]]
    gen_len = int(data["gen_len"])
    first_token = int(data["first_token"])
    transfer_budget = int(data["transfer_budget_bytes"])
    recompute_budget = int(data["recompute_budget_tokens"])
    source = str(data["source_prefill_job"])
    interrupt_after = data.get("interrupt_after_suffix")
    if interrupt_after is not None:
        interrupt_after = int(interrupt_after)

    if transfer_budget < 0 or recompute_budget < 0:
        return jsonify({"error": "budgets must be non-negative"}), 400

    plan = _plan(len(prompt), transfer_budget, recompute_budget)
    if plan is None:
        # Cannot accept the handover even before spending anything.
        return jsonify({
            "accepted": False,
            "reason": (
                f"budgets insufficient for {len(prompt)} prompt KV rows: "
                f"transfer budget covers at most "
                f"{transfer_budget // KV_BYTES_PER_TOKEN} rows and recompute "
                f"budget covers {recompute_budget} tokens"),
            "kv_bytes_per_token": KV_BYTES_PER_TOKEN,
        }), 422

    plan_recompute, plan_transfer = plan
    job_id = f"dc-{len(_jobs) + 1}-{int(time.time() * 1000) % 100000}"
    job = {
        "job_id": job_id,
        "source_prefill_job": source,
        "prompt": prompt,
        "gen_len": gen_len,
        "status": "preparing",
        "plan_recompute": plan_recompute,
        "plan_transfer": plan_transfer,
        "recompute_budget": recompute_budget,
        "transfer_budget": transfer_budget,
        "recompute_used": 0,
        "transfer_used": 0,
        "prepared_recompute": 0,
        "prepared_transfer": 0,
        "interrupt_after": interrupt_after,
        "interrupt_requested": False,
        "interrupted": False,
        "first_token": first_token,
        "generated": [first_token],   # already displayed, produced by prefill
        "tokens": [{
            "token_id": first_token,
            "position": len(prompt),
            "process": "prefill",
            "note": "first token from prefill logits",
        }],
        "cache": new_cache(),
        "attempts": [{
            "attempt": 1,
            "plan_recompute": plan_recompute,
            "plan_transfer": plan_transfer,
            "event": "handover accepted",
        }],
        "reason": None,
        "error": None,
    }
    with _cond:
        _jobs[job_id] = job
        _cond.notify_all()
    return jsonify({"accepted": True, "job": _public(job)}), 202


@app.post("/jobs/<job_id>/interrupt")
def interrupt(job_id: str):
    with _cond:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        if job["status"] != "preparing":
            return jsonify({"error": f"cannot interrupt status={job['status']}"}), 409
        job["interrupt_requested"] = True
        return jsonify(_public(job))


@app.post("/jobs/<job_id>/retry")
def retry(job_id: str):
    """Resume an interrupted preparation. Already prepared KV is reused, so no
    bytes/tokens are re-charged for it; remaining work still counts against
    the same original budgets.
    """
    with _cond:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        if job["status"] not in ("interrupted", "failed"):
            return jsonify({"error": f"cannot retry status={job['status']}"}), 409

        remaining_recompute = job["plan_recompute"] - job["prepared_recompute"]
        remaining_transfer_tokens = job["plan_transfer"] - job["prepared_transfer"]
        remaining_bytes = kv_body_bytes(remaining_transfer_tokens)
        if (job["recompute_used"] + remaining_recompute > job["recompute_budget"]
                or job["transfer_used"] + remaining_bytes > job["transfer_budget"]):
            job["status"] = "failed"
            job["reason"] = (
                "retry infeasible under original budgets: remaining work needs "
                f"{remaining_recompute} recompute tokens and {remaining_bytes} "
                f"transfer bytes, but only "
                f"{job['recompute_budget'] - job['recompute_used']} and "
                f"{job['transfer_budget'] - job['transfer_used']} remain")
            return jsonify(_public(job)), 422

        job["attempts"].append({
            "attempt": len(job["attempts"]) + 1,
            "event": "retry: resuming with prepared KV reused",
            "reused_recompute": job["prepared_recompute"],
            "reused_transfer_tokens": job["prepared_transfer"],
            "reused_transfer_bytes": job["transfer_used"],
        })
        job["status"] = "preparing"
        job["interrupt_requested"] = False
        job["interrupted"] = False
        job["interrupt_after"] = None  # only the first attempt auto-interrupts
        job["reason"] = None
        _cond.notify_all()
        return jsonify(_public(job))


@app.post("/jobs/<job_id>/next")
def next_token(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        if job["status"] == "failed":
            return jsonify({"error": "handover failed", "reason": job["reason"]}), 422
        if job["status"] == "interrupted":
            return jsonify({"error": "job interrupted; call /retry first",
                            "reason": job["reason"]}), 409
        if job["status"] != "ready":
            return jsonify({"error": f"not ready (status={job['status']})"}), 409
        if len(job["generated"]) >= job["gen_len"]:
            return jsonify({"error": "generation complete"}), 409
        cache = job["cache"]
        prompt_len = len(job["prompt"])
        token_id = job["generated"][-1]
        position = prompt_len + len(job["generated"]) - 1

    # NumPy work outside the lock so other HTTP requests stay responsive.
    time.sleep(STEP_DELAY)
    logits = step(token_id, position, WEIGHTS, cache)
    nxt = greedy_id(logits)
    with _cond:
        job["generated"].append(nxt)
        job["tokens"].append({
            "token_id": nxt,
            "position": position + 1,
            "process": "decode",
            "note": f"decode step {len(job['generated']) - 1}",
        })
        if len(job["generated"]) >= job["gen_len"]:
            job["status"] = "done"
        _cond.notify_all()
        return jsonify({"token_id": nxt, "job": _public(job)})


@app.get("/jobs/<job_id>")
def get_job(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        return jsonify(_public(job))


@app.get("/health")
def health():
    return jsonify({"process": "decode", "jobs": len(_jobs),
                    "kv_bytes_per_token": KV_BYTES_PER_TOKEN})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8002")),
            threaded=True, use_reloader=False)
