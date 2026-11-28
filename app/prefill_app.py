"""Prefill process (Flask service on port 8001).

Runs the same deterministic model as the decode process. A background worker
thread advances each prompt one token at a time so a job can be paused and
resumed while other requests keep flowing. When the prompt is finished the
first generated token is immediately available (greedy argmax of the last
prefill logits); the decode process later pulls KV slices over HTTP.
"""
from __future__ import annotations

import os
import threading
import time

from flask import Flask, jsonify, request

from model import (
    greedy_id,
    kv_body_bytes,
    load_weights,
    new_cache,
    serialize_kv_slice,
    step,
)

WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS", "/data/weights.npz")
# Simulated per-token compute latency so pause/handover behavior is observable.
TOKEN_DELAY = float(os.environ.get("PREFILL_TOKEN_DELAY", "0.25"))

app = Flask(__name__)
WEIGHTS = load_weights(WEIGHTS_PATH)

_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_cond = threading.Condition(_lock)


def _job_public(j: dict) -> dict:
    return {
        "job_id": j["job_id"],
        "prompt": j["prompt"],
        "gen_len": j["gen_len"],
        "processed": j["processed"],
        "status": j["status"],
        "paused": j["paused"],
        "first_token": j["first_token"],
        "process": "prefill",
        "error": j.get("error"),
    }


def _worker() -> None:
    while True:
        with _cond:
            job = None
            for j in _jobs.values():
                # Skip paused jobs so other requests keep being processed.
                if j["status"] == "running" and not j["paused"]:
                    job = j
                    break
            if job is None:
                # Short poll so newly submitted / resumed jobs are picked up.
                _cond.wait(timeout=0.1)
                continue
            # Snapshot under the lock, then compute outside it.
            pos = job["processed"]
            token_id = job["prompt"][pos]
            cache = job["cache"]

        # One token step outside the lock; the GIL is released during the
        # NumPy matmuls, so HTTP handlers (including pause and other jobs)
        # stay responsive.
        time.sleep(TOKEN_DELAY)
        logits = step(token_id, pos, WEIGHTS, cache)
        with _cond:
            # The job may have been paused while this token was computing;
            # the step itself still completes atomically, then we stop.
            job["processed"] += 1
            if job["processed"] == len(job["prompt"]):
                job["first_token"] = greedy_id(logits)
                job["status"] = "first_token_ready"
            _cond.notify_all()


threading.Thread(target=_worker, name="prefill-worker", daemon=True).start()


@app.post("/prefill")
def submit_prefill():
    data = request.get_json(force=True)
    prompt = [int(x) for x in data["prompt"]]
    gen_len = int(data["gen_len"])
    if not prompt:
        return jsonify({"error": "prompt must be non-empty"}), 400
    if gen_len < 1:
        return jsonify({"error": "gen_len must be >= 1"}), 400
    job_id = f"pf-{len(_jobs) + 1}-{int(time.time() * 1000) % 100000}"
    job = {
        "job_id": job_id,
        "prompt": prompt,
        "gen_len": gen_len,
        "processed": 0,
        "status": "running",
        "paused": False,
        "first_token": None,
        "cache": new_cache(),
        "error": None,
    }
    with _cond:
        _jobs[job_id] = job
        _cond.notify_all()
    return jsonify(_job_public(job)), 202


@app.get("/jobs/<job_id>")
def get_job(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        return jsonify(_job_public(job))


@app.post("/jobs/<job_id>/pause")
def pause_job(job_id: str):
    with _cond:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        job["paused"] = True
        _cond.notify_all()
        return jsonify(_job_public(job))


@app.post("/jobs/<job_id>/resume")
def resume_job(job_id: str):
    with _cond:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        job["paused"] = False
        _cond.notify_all()
        return jsonify(_job_public(job))


@app.get("/jobs/<job_id>/kv")
def get_kv(job_id: str):
    """Serve a raw KV slice [start, end).

    The response body is pure float32 payload (K rows then V rows), so its
    Content-Length equals the bytes charged against the transfer budget.
    """
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        if job["status"] not in ("first_token_ready", "handed_over", "done"):
            return jsonify({"error": "prefill not finished yet",
                            "status": job["status"]}), 409
        cache = job["cache"]
        total = cache["K"].shape[0]

    start = int(request.args.get("start", 0))
    end = int(request.args.get("end", total))
    if not (0 <= start <= end <= total):
        return jsonify({"error": f"bad range, total={total}"}), 400

    body = serialize_kv_slice(cache, start, end)
    resp = app.response_class(body, mimetype="application/octet-stream")
    resp.headers["X-KV-Tokens"] = str(end - start)
    resp.headers["X-KV-Bytes"] = str(kv_body_bytes(end - start))
    return resp


@app.post("/jobs/<job_id>/handed-over")
def mark_handed_over(job_id: str):
    with _cond:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        job["status"] = "handed_over"
        _cond.notify_all()
        return jsonify(_job_public(job))


@app.get("/health")
def health():
    return jsonify({"process": "prefill", "jobs": len(_jobs),
                    "kv_bytes_per_token": kv_body_bytes(1)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8001")),
            threaded=True, use_reloader=False)
