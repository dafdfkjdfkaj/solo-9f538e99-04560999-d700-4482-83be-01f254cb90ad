"""Decode process (Flask service on port 8002).

Takes over a job after the prefill process has produced its first token.
Handover plan per job:

  * The decode process may recompute the first R prompt tokens locally
    (bounded by the recompute budget).
  * The remaining (N - R) KV rows are fetched over HTTP from the prefill
    process, each response body counted against the transfer-byte budget.
  * Preparation runs in small chunks and can be interrupted after any chunk.
    Every job has its own worker thread, so a job whose KV source hangs or
    disconnects never blocks a later handover.

Disconnected transfers
----------------------
A KV response may be cut short: the prefill process sends only part of the
declared body and closes the connection.  In that case:

  * the first token and every already prepared KV row are kept;
  * all bytes that did arrive -- including bytes of an incomplete row -- are
    charged against the original transfer budget and retained on the job;
  * the job becomes ``interrupted`` with an explanatory ``reason`` and can be
    retried against the *same* two original limits.

On retry only the missing bytes of the interrupted chunk are requested (the
prefill process serves raw byte windows), so a remaining transfer budget that
is exactly large enough for those bytes finishes the handover.  If the KV
source is still unavailable, the decode process falls back to recomputing the
remaining prompt rows locally when the remaining recompute budget covers them;
otherwise the job fails with a reason while keeping every bit of progress and
all already-charged usage.

Once preparation finishes, tokens are generated one at a time.  The first
token was computed by the prefill process; every later token is computed here.
"""
from __future__ import annotations

import http.client
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

import numpy as np
from flask import Flask, jsonify, request

from model import (
    KV_BYTES_PER_TOKEN,
    greedy_id,
    kv_body_bytes,
    load_weights,
    new_cache,
    parse_kv_slice,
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
_workers: dict[str, tuple[threading.Thread, int]] = {}


# ---------------------------------------------------------------------------
# Public state
# ---------------------------------------------------------------------------

def _cache_rows(job: dict) -> int:
    return int(job["cache"]["K"].shape[0])


def _pending_partial(job: dict) -> int:
    pending = job.get("pending")
    return len(pending["data"]) if pending else 0


def _public(j: dict) -> dict:
    transfer_left = max(0, j["transfer_budget"] - j["transfer_used"])
    recompute_left = max(0, j["recompute_budget"] - j["recompute_used"])
    pending = j.get("pending")
    return {
        "job_id": j["job_id"],
        "source_prefill_job": j["source_prefill_job"],
        "prompt": j["prompt"],
        "gen_len": j["gen_len"],
        "status": j["status"],
        "process": "decode",
        # Handover plan and budgets (the original two limits)
        "plan_recompute_tokens": j["plan_recompute"],
        "plan_transfer_tokens": j["plan_transfer"],
        "plan_transfer_bytes": kv_body_bytes(j["plan_transfer"]),
        "recompute_budget": j["recompute_budget"],
        "transfer_budget_bytes": j["transfer_budget"],
        # Actual usage (cumulative across retries, never charged twice)
        "recompute_used": j["recompute_used"],
        "transfer_used_bytes": j["transfer_used"],
        "recompute_remaining": recompute_left,
        "transfer_remaining_bytes": transfer_left,
        # Preparation progress
        "prepared_recompute": j["prepared_recompute"],
        "prepared_transfer": j["prepared_transfer"],
        "prepared_fallback": j["prepared_fallback"],
        "prepared_cache_rows": _cache_rows(j),
        "pending_partial_bytes": _pending_partial(j),
        "pending_missing_bytes": (
            pending["total"] - len(pending["data"]) if pending else 0),
        "interrupt_after_suffix": j["interrupt_after"],
        "interrupted": j["interrupted"],
        # Connection-fault drill state
        "drop_after_bytes": j.get("drop_after"),
        "stall_after_bytes": j.get("stall_after"),
        "simulate_source_down": j.get("simulate_source_down", False),
        "disconnects": j["disconnects"],
        "fallback_mode": j["fallback_mode"],
        # Generation
        "first_token": j["first_token"],
        "generated": j["generated"],
        "tokens": j["tokens"],
        "attempts": j["attempts"],
        "reason": j.get("reason"),
        "error": j.get("error"),
    }


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

def _plan(prompt_len: int, transfer_budget: int, recompute_budget: int):
    """Decide how many KV rows to transfer vs recompute.

    Recomputing one prefix token saves KV_BYTES_PER_TOKEN of transfer but
    consumes one unit of the recompute budget.  Pick the smallest recompute
    count that makes the plan fit both limits; return None if impossible.
    """
    max_by_transfer = transfer_budget // KV_BYTES_PER_TOKEN
    max_transfer = min(prompt_len, max_by_transfer)
    need_recompute = max(0, prompt_len - max_transfer)
    if need_recompute > recompute_budget:
        return None
    return need_recompute, prompt_len - need_recompute


# ---------------------------------------------------------------------------
# KV transfer
# ---------------------------------------------------------------------------

@dataclass
class _FetchResult:
    body: bytes = b""
    requested: int = 0
    complete: bool = False
    unreachable: bool = False
    detail: str = ""


def _fetch_kv_slice(source_job: str, start: int, end: int,
                    byte_start: int = 0, byte_len: int | None = None,
                    drop_after: int | None = None, stall_after: int | None = None,
                    stall_seconds: int | None = None) -> _FetchResult:
    """Fetch a raw KV byte window from the prefill process.

    `[start, end)` selects cache rows and `[byte_start, byte_start+byte_len)`
    selects raw bytes inside that serialized range.  The body is read in small
    pieces and accumulated, so if the peer closes or resets the connection
    mid-body every byte that did arrive is returned (``complete = False``)
    instead of being lost with the exception.
    """
    params = {"start": int(start), "end": int(end)}
    if byte_start:
        params["byte_start"] = int(byte_start)
    if byte_len is not None:
        params["byte_len"] = int(byte_len)
    if drop_after is not None:
        params["drop_after"] = int(drop_after)
        params["drop_after_bytes"] = int(drop_after)
    if stall_after is not None:
        params["stall_after"] = int(stall_after)
        params["stall_after_bytes"] = int(stall_after)
        params["stall_seconds"] = int(stall_seconds if stall_seconds is not None
                                       else 5)
    url = (f"{PREFILL_URL}/jobs/{source_job}/kv?"
           + urllib.parse.urlencode(params))
    req = urllib.request.Request(url, method="GET")
    requested = int(byte_len) if byte_len is not None else kv_body_bytes(end - start)

    try:
        resp = urllib.request.urlopen(req, timeout=HTTP_TIMEOUT)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError,
            http.client.HTTPException) as exc:
        # Nothing arrived: the source itself is unreachable / refusing.
        return _FetchResult(
            body=b"", requested=requested, complete=False, unreachable=True,
            detail=f"KV source unavailable: {exc}")

    declared = resp.length
    buf = bytearray()
    failure = None
    range_honored = True
    try:
        with resp:
            while True:
                try:
                    piece = resp.read(65536)
                except http.client.IncompleteRead as exc:
                    buf.extend(exc.partial)
                    failure = "connection dropped"
                    break
                except (OSError, http.client.HTTPException) as exc:
                    failure = f"connection dropped ({exc})"
                    break
                if not piece:
                    break
                buf.extend(piece)
                if declared is not None and len(buf) >= declared:
                    break
                if byte_len is not None and len(buf) >= requested:
                    break
    except (OSError, http.client.HTTPException) as exc:
        failure = f"connection dropped ({exc})"
    # A source that ignores the byte window would answer with the whole
    # slice; the caller's "already received" prefix is what overlaps.
    header_range = resp.headers.get("X-KV-Byte-Start")
    if header_range is not None:
        range_honored = int(header_range) == byte_start
    elif byte_start > 0:
        # No confirmation header: assume a plain slice from byte 0.
        range_honored = False

    body = bytes(buf)
    if not range_honored:
        body = body[byte_start:byte_start + requested]
    else:
        body = body[:requested] if byte_len is not None else body
    if failure is not None:
        return _FetchResult(
            body=body, requested=requested, complete=False,
            detail=(f"{failure} after {len(body)} of "
                    f"{declared if declared is not None else requested} "
                    f"KV bytes"))
    expected = declared if declared is not None else requested
    if len(body) < expected:
        return _FetchResult(
            body=body, requested=requested, complete=False,
            detail=(f"connection dropped after {len(body)} of {expected} "
                    f"KV bytes"))
    if len(body) != requested:
        return _FetchResult(
            body=body[:requested], requested=requested, complete=False,
            detail=(f"KV body size mismatch: got {len(body)} bytes, "
                    f"expected {requested}"))
    return _FetchResult(body=body, requested=requested, complete=True)


# ---------------------------------------------------------------------------
# Preparation state machine
# ---------------------------------------------------------------------------

def _new_pending(job: dict) -> dict | None:
    """Describe the next suffix chunk to fetch (rows plus byte window)."""
    remaining_rows = job["plan_transfer"] - job["prepared_transfer"]
    if remaining_rows <= 0:
        return None
    take = min(TRANSFER_CHUNK, remaining_rows)
    start = job["plan_recompute"] + job["prepared_transfer"]
    end = start + take
    total = kv_body_bytes(take)
    return {
        "start": start,
        "end": end,
        "start_offset": job["prepared_transfer"],
        "end_offset": job["prepared_transfer"] + take,
        "total": total,
        "data": bytearray(),
    }


def _complete_pending(job: dict) -> bool:
    pending = job.get("pending")
    if pending is None:
        return True
    if len(pending["data"]) != pending["total"]:
        return False
    n_rows = pending["end"] - pending["start"]
    slc = parse_kv_slice(bytes(pending["data"]), n_rows)
    job["cache"]["K"] = np.vstack([job["cache"]["K"], slc["K"]])
    job["cache"]["V"] = np.vstack([job["cache"]["V"], slc["V"]])
    job["prepared_transfer"] = pending["end_offset"]
    job["pending"] = None
    return True


def _can_fallback(job: dict) -> bool:
    need = len(job["prompt"]) - _cache_rows(job)
    left = job["recompute_budget"] - job["recompute_used"]
    return need >= 0 and left >= need


def _enter_fallback(job: dict, why: str) -> bool:
    """Drop the pending transfer chunk and recompute the remaining rows.

    Already charged transfer bytes stay charged and already prepared rows stay
    in the cache; only the still-missing prompt rows are recomputed.
    """
    if not _can_fallback(job):
        return False
    need = len(job["prompt"]) - _cache_rows(job)
    job["fallback_mode"] = True
    job["pending"] = None
    job["reason"] = (
        f"{why}; falling back to local recompute of the remaining {need} "
        f"prompt rows within the recompute budget "
        f"({job['recompute_used']}/{job['recompute_budget']} used)")
    return True


def _fail(job: dict, reason: str) -> None:
    job["status"] = "failed"
    job["reason"] = (
        f"{reason}. Progress kept: {job['prepared_recompute']} prefix "
        f"recompute rows + {job['prepared_transfer']} transferred KV rows "
        f"({_cache_rows(job)}/{len(job['prompt'])} cache rows), "
        f"{job['transfer_used']} transfer bytes and "
        f"{job['recompute_used']} recompute tokens already used")


def _mark_interrupted(job: dict, why: str) -> None:
    job["status"] = "interrupted"
    job["interrupted"] = True
    partial = _pending_partial(job)
    suffix = (f"; {partial} partial bytes of the in-flight chunk retained"
              if partial else "")
    job["reason"] = (
        f"{why}. Progress kept: {job['prepared_recompute']} prefix recompute "
        f"rows + {job['prepared_transfer']} transferred KV rows; "
        f"{job['transfer_used']} transfer bytes and "
        f"{job['recompute_used']} recompute tokens already spent{suffix}")


def _ready_if_complete(job: dict) -> bool:
    return (_cache_rows(job) == len(job["prompt"])
            and job.get("pending") is None
            and job["prepared_recompute"] >= job["plan_recompute"]
            and (job["fallback_mode"]
                 or job["prepared_transfer"] >= job["plan_transfer"]))


def _after_step(job: dict, kind: str = "transfer") -> None:
    """Bookkeeping after one recompute/transfer unit, at a chunk boundary.

    Interrupts are only honored at chunk boundaries: every completed transfer
    chunk, or every RECOMPUTE_CHUNK recomputed rows.
    """
    if _ready_if_complete(job):
        job["status"] = "ready"
        job["interrupted"] = False
        if not job["fallback_mode"]:
            job["reason"] = None
        _cond.notify_all()
        return
    if job.get("pending") is not None:
        return  # never interrupt in the middle of a transfer chunk
    if kind == "recompute_prefix" and job["prepared_recompute"] % RECOMPUTE_CHUNK:
        return
    if kind == "recompute_fallback" and job["prepared_fallback"] % RECOMPUTE_CHUNK:
        return
    if job["interrupt_requested"]:
        _mark_interrupted(job, "interrupted by request")
    elif (job["interrupt_after"] is not None
          and job["prepared_transfer"] >= job["interrupt_after"]
          and job["prepared_transfer"] < job["plan_transfer"]
          and not job["fallback_mode"]):
        _mark_interrupted(
            job, f"simulated interruption after suffix KV prepared "
                 f"{job['prepared_transfer']}/{job['plan_transfer']} rows "
                 f"(threshold {job['interrupt_after']})")
    _cond.notify_all()


def _next_action(job: dict):
    """Decide the next preparation step.  Called with the lock held.

    Returns ``{"kind": "recompute", "pos": ...}``,
    ``{"kind": "transfer", "pending": ..., "drop_after": ...}`` or ``None``
    when the worker should stop (ready / interrupted / failed).
    """
    if job["status"] != "preparing":
        return None

    # Finish an in-flight chunk already fully received.
    if job.get("pending") is not None:
        if _complete_pending(job):
            _after_step(job)
            if job["status"] != "preparing":
                return None

    # Phase 1: local prefix recomputation.
    if job["prepared_recompute"] < job["plan_recompute"]:
        if job["recompute_used"] >= job["recompute_budget"]:
            _fail(job, "recompute budget exhausted before prefix was rebuilt")
            return None
        return {"kind": "recompute", "pos": _cache_rows(job),
                "fallback": False}

    if job["interrupt_requested"] and job.get("pending") is None:
        _mark_interrupted(job, "interrupted by request")
        return None

    # Phase 2: suffix KV transfer from the prefill process.
    if (not job["fallback_mode"]
            and (job.get("pending") is not None
                 or job["prepared_transfer"] < job["plan_transfer"])):
        pending = job.get("pending") or _new_pending(job)
        if pending is None:  # nothing left to transfer
            return None
        missing = pending["total"] - len(pending["data"])
        transfer_left = job["transfer_budget"] - job["transfer_used"]
        if transfer_left < missing:
            if ((job["fallback_allowed"] or job["fallback_mode"])
                    and _enter_fallback(
                        job, "transfer budget cannot cover the remaining "
                             f"{missing} KV bytes (only {transfer_left} left)")):
                return _next_action(job)
            _fail(job, "transfer budget exhausted and recompute budget "
                       "cannot cover the remaining prompt rows")
            return None
        # Auto-interrupt is honored only at chunk boundaries (never while a
        # chunk is waiting for the rest of its body).
        if (job["interrupt_after"] is not None
                and not pending["data"]
                and job["prepared_transfer"] >= job["interrupt_after"]):
            _mark_interrupted(
                job, f"simulated interruption after suffix KV prepared "
                     f"{job['prepared_transfer']}/{job['plan_transfer']} rows "
                     f"(threshold {job['interrupt_after']})")
            return None
        if job["interrupt_requested"]:
            _mark_interrupted(job, "interrupted by request")
            return None
        job["pending"] = pending
        drop = None
        fault_at = job.get("drop_after")
        stream_offset = kv_body_bytes(job["prepared_transfer"]) + len(
            pending["data"])
        if fault_at is not None:
            # The drill offset counts bytes of the whole suffix KV stream, so
            # translate it into a position inside this response window.
            rel = max(0, fault_at - stream_offset)
            if rel < missing:
                drop = rel
                job["drop_after"] = None  # injected once; retry = recovered
        stall = None
        stall_at = job.get("stall_after")
        if stall_at is not None:
            rel = max(0, stall_at - stream_offset)
            if rel < missing:
                stall = rel
                job["stall_after"] = None  # only the first response stalls
        return {"kind": "transfer", "pending": pending, "drop_after": drop,
                "stall_after": stall}

    # Phase 3: fallback recompute of the remaining prompt rows.
    if _cache_rows(job) < len(job["prompt"]):
        if job["recompute_used"] >= job["recompute_budget"]:
            _fail(job, "recompute budget exhausted while reconstructing the "
                       "remaining prompt rows after transfer failure")
            return None
        return {"kind": "recompute", "pos": _cache_rows(job),
                "fallback": True}

    _after_step(job)
    return None


# ---------------------------------------------------------------------------
# Per-job preparation workers
# ---------------------------------------------------------------------------

def _worker_loop(job_id: str, generation: int) -> None:
    while True:
        try:
            if not _worker_iteration(job_id, generation):
                return
        except Exception as exc:  # a single bad step must never wedge a job
            app.logger.exception("preparation worker %s crashed", job_id)
            with _cond:
                job = _jobs.get(job_id)
                if (job is not None and job["gen"] == generation
                        and job["status"] == "preparing"):
                    _fail(job, f"internal preparation error: {exc}")
                _retire_worker(job_id)
                _cond.notify_all()
            return


def _retire_worker(job_id: str) -> None:
    """Remove this thread from the registry if it is still the current one."""
    entry = _workers.get(job_id)
    if entry is not None and entry[0] is threading.current_thread():
        _workers.pop(job_id, None)


def _worker_iteration(job_id: str, generation: int) -> bool:
    """Run one preparation unit.  Returns False when the worker should exit."""
    with _cond:
        job = _jobs.get(job_id)
        if (job is None or job["status"] != "preparing"
                or job["gen"] != generation):
            _retire_worker(job_id)
            return False
        action = _next_action(job)
        if action is None:
            _retire_worker(job_id)
            return False

    if action["kind"] == "recompute":
        pos = action["pos"]
        # Model math outside the lock so HTTP handlers stay responsive.
        time.sleep(STEP_DELAY)
        step(job["prompt"][pos], pos, WEIGHTS, job["cache"])
        with _cond:
            # The row is already in the cache, so the counters must follow
            # even if an interrupt arrived meanwhile; otherwise a retry would
            # append a duplicate row.
            job["recompute_used"] += 1
            if action["fallback"]:
                job["prepared_fallback"] += 1
            else:
                job["prepared_recompute"] += 1
            if job["status"] == "preparing":
                _after_step(
                    job,
                    kind="recompute_fallback" if action["fallback"]
                    else "recompute_prefix")
            else:
                _cond.notify_all()
        return True

    pending = action["pending"]
    byte_start = len(pending["data"])
    byte_len = pending["total"] - byte_start
    if job.get("simulate_source_down"):
        result = _FetchResult(
            body=b"", requested=byte_len, complete=False, unreachable=True,
            detail="KV source unavailable: simulated outage")
    else:
        result = _fetch_kv_slice(
            job["source_prefill_job"], pending["start"], pending["end"],
            byte_start=byte_start, byte_len=byte_len,
            drop_after=action.get("drop_after"),
            stall_after=action.get("stall_after"))

    with _cond:
        if job["status"] != "preparing" or job["gen"] != generation:
            _retire_worker(job_id)
            return False
        # Never accept more than the window asked for.
        body = result.body[:result.requested]
        if body:
            pending["data"].extend(body)
            job["transfer_used"] += len(body)  # all received bytes count

        if result.complete and len(pending["data"]) == pending["total"]:
            _complete_pending(job)
            _after_step(job)
        elif result.unreachable:
            job["disconnects"] += 1
            # A retry may continue by recomputing the still-missing prompt
            # rows when the remaining recompute budget covers them.
            if job["fallback_allowed"] or job["fallback_mode"]:
                if _enter_fallback(job, result.detail):
                    _after_step(job)
                else:
                    _fail(job, result.detail + "; not enough recompute "
                                          "budget remains to rebuild the "
                                          "missing rows")
            else:
                _mark_interrupted(
                    job, f"KV source unavailable during transfer "
                         f"({result.detail}); first token and prepared KV "
                         f"retained -- retry to continue")
        else:
            # Short read: keep and charge every received byte, keep the
            # in-flight chunk so a retry only fetches the missing tail.
            job["disconnects"] += 1
            missing = pending["total"] - len(pending["data"])
            detail = result.detail or "connection dropped"
            _mark_interrupted(
                job, f"KV transfer disconnected: {detail}; retained "
                     f"first token and prepared KV, {missing} bytes still "
                     f"missing (retry will fetch only those bytes)")
        _cond.notify_all()
    return True


def _ensure_worker(job_id: str) -> None:
    """Start a preparation worker for `job_id` unless the current one runs.

    Each worker is bound to the job's attempt generation; bumping the
    generation (on retry) retires any straggler from the previous attempt.
    """
    entry = _workers.get(job_id)
    job = _jobs[job_id]
    if entry is not None and entry[1] == job["gen"] and entry[0].is_alive():
        return
    t = threading.Thread(target=_worker_loop, args=(job_id, job["gen"]),
                         daemon=True, name=f"decode-{job_id}")
    _workers[job_id] = (t, job["gen"])
    t.start()


# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------

def _int_or_none(value):
    if value is None or value == "":
        return None
    return int(value)


def _first_present(data: dict, names: tuple[str, ...], default=None):
    for name in names:
        if name in data and data[name] is not None:
            return data[name]
    return default


_DROP_KEYS = ("drop_after_bytes", "drop_after", "truncate_after_bytes",
              "simulate_drop_after_bytes", "fail_after_bytes")
_STALL_KEYS = ("stall_after_bytes", "stall_after")
_SOURCE_DOWN_KEYS = ("simulate_source_down", "source_unavailable",
                     "simulate_kv_source_down")


@app.post("/handoff")
def handoff():
    data = request.get_json(force=True)
    prompt = [int(x) for x in data["prompt"]]
    gen_len = int(data["gen_len"])
    first_token = int(data["first_token"])
    transfer_budget = int(data["transfer_budget_bytes"])
    recompute_budget = int(data["recompute_budget_tokens"])
    source = str(data["source_prefill_job"])
    interrupt_after = _int_or_none(data.get("interrupt_after_suffix"))
    drop_after = _int_or_none(_first_present(data, _DROP_KEYS))
    stall_after = _int_or_none(_first_present(data, _STALL_KEYS))
    source_down = bool(_first_present(data, _SOURCE_DOWN_KEYS, False))

    if transfer_budget < 0 or recompute_budget < 0:
        return jsonify({"error": "budgets must be non-negative"}), 400
    if drop_after is not None and drop_after < 0:
        return jsonify({"error": "drop_after_bytes must be non-negative"}), 400
    if stall_after is not None and stall_after < 0:
        return jsonify({"error": "stall_after_bytes must be non-negative"}), 400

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
        "prepared_fallback": 0,
        "pending": None,
        "drop_after": drop_after,
        "stall_after": stall_after,
        "simulate_source_down": source_down,
        "disconnects": 0,
        "fallback_mode": False,
        "fallback_allowed": False,
        "gen": 1,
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
        _ensure_worker(job_id)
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
        _cond.notify_all()
        return jsonify(_public(job))


def _remaining_transfer_bytes(job: dict) -> int:
    """Bytes still needed to finish the *whole* transfer plan.

    Includes the missing tail of an in-flight chunk plus every later planned
    chunk, so an exact-fit retry budget is recognised as sufficient.
    """
    pending = job.get("pending")
    if pending is not None:
        missing_tail = pending["total"] - len(pending["data"])
        rows_after = job["plan_transfer"] - pending["end_offset"]
        return missing_tail + kv_body_bytes(max(0, rows_after))
    return kv_body_bytes(max(0, job["plan_transfer"] - job["prepared_transfer"]))


@app.post("/jobs/<job_id>/retry")
def retry(job_id: str):
    """Resume an interrupted preparation.

    Already prepared KV rows and already received partial bytes are reused, so
    no bytes/tokens are re-charged for them; only the still-missing work counts
    against the same original budgets.  If the transfer budget can no longer
    cover the missing bytes but the recompute budget can rebuild the remaining
    prompt rows, the job continues by local recompute instead of failing.
    """
    data = request.get_json(silent=True) or {}
    with _cond:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        if job["status"] not in ("interrupted", "failed"):
            return jsonify({"error": f"cannot retry status={job['status']}"}), 409

        # Optional fault-drill overrides for the retried attempt.
        override_drop = _int_or_none(_first_present(data, _DROP_KEYS))
        if override_drop is not None:
            job["drop_after"] = override_drop
        override_stall = _int_or_none(_first_present(data, _STALL_KEYS))
        if override_stall is not None:
            job["stall_after"] = override_stall
        source_down = _first_present(data, _SOURCE_DOWN_KEYS)
        if source_down is not None:
            job["simulate_source_down"] = bool(source_down)

        missing_bytes = _remaining_transfer_bytes(job)
        transfer_left = job["transfer_budget"] - job["transfer_used"]
        recompute_need = len(job["prompt"]) - _cache_rows(job)
        recompute_left = job["recompute_budget"] - job["recompute_used"]

        transfer_ok = transfer_left >= missing_bytes
        fallback_ok = recompute_left >= recompute_need
        source_down = bool(job.get("simulate_source_down"))

        if source_down and not fallback_ok:
            # The KV source is known to be unavailable and the remaining
            # recompute budget cannot rebuild what is missing.
            _fail(job, "retry infeasible: KV source still unavailable and the "
                       f"remaining recompute budget ({recompute_left}) cannot "
                       f"rebuild the {recompute_need} missing prompt rows; "
                       f"transfer would still need {missing_bytes} bytes "
                       f"(only {transfer_left} left)")
            return jsonify(_public(job)), 422
        if not transfer_ok and not fallback_ok:
            _fail(job, "retry infeasible under original budgets: remaining "
                       f"work needs {missing_bytes} transfer bytes (only "
                       f"{transfer_left} left) and at least {recompute_need} "
                       f"recompute tokens (only {recompute_left} left)")
            return jsonify(_public(job)), 422

        job["attempts"].append({
            "attempt": len(job["attempts"]) + 1,
            "event": "retry: resuming with prepared KV reused",
            "reused_recompute": job["prepared_recompute"],
            "reused_transfer_rows": job["prepared_transfer"],
            "reused_transfer_bytes": job["transfer_used"],
            "pending_partial_bytes": _pending_partial(job),
            "missing_transfer_bytes": missing_bytes,
            "fallback_used": not transfer_ok,
        })
        job["fallback_allowed"] = fallback_ok
        job["gen"] += 1  # retires any straggler worker from the last attempt
        job["status"] = "preparing"
        job["interrupt_requested"] = False
        job["interrupted"] = False
        job["interrupt_after"] = None  # only the first attempt auto-interrupts
        job["reason"] = None
        _ensure_worker(job_id)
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
