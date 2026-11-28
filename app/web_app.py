"""Web gateway (Flask service on port 8000).

Orchestrates the two worker processes:
  * prefill process (PREFILL_URL) computes prompt KV + the first token;
  * decode process (DECODE_URL) takes over KV handover and continuation.

The gateway itself never runs model math; it only forwards requests and
aggregates state for the drill page. Single-process greedy reference decoding
is exposed for correctness comparison.
"""
from __future__ import annotations

import os
import urllib.error
import urllib.request
import json

from flask import Flask, jsonify, render_template, request

from model import KV_BYTES_PER_TOKEN, load_weights, reference_greedy

PREFILL_URL = os.environ.get("PREFILL_URL", "http://127.0.0.1:8001")
DECODE_URL = os.environ.get("DECODE_URL", "http://127.0.0.1:8002")
WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS", "/data/weights.npz")
HTTP_TIMEOUT = float(os.environ.get("HTTP_TIMEOUT", "10"))

app = Flask(__name__)
WEIGHTS = load_weights(WEIGHTS_PATH)


def _http(method: str, url: str, payload: dict | None = None,
          raw: bool = False):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
            body = resp.read()
            if raw:
                return resp.status, body
            return resp.status, json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read()
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"error": body.decode("utf-8", "replace")}


@app.get("/")
def index():
    return render_template(
        "index.html",
        kv_bytes_per_token=KV_BYTES_PER_TOKEN,
        default_prompt="3,17,42,8,55,21,9,33",
    )


@app.post("/api/jobs")
def submit_job():
    """Submit a prefill request. The first token is visible as soon as the
    prefill process finishes the prompt."""
    data = request.get_json(force=True)
    prompt = [int(x) for x in data["prompt"]]
    gen_len = int(data["gen_len"])
    status, body = _http("POST", f"{PREFILL_URL}/prefill",
                         {"prompt": prompt, "gen_len": gen_len})
    return jsonify(body), status


@app.get("/api/prefill/<job_id>")
def prefill_status(job_id: str):
    status, body = _http("GET", f"{PREFILL_URL}/jobs/{job_id}")
    return jsonify(body), status


@app.post("/api/prefill/<job_id>/pause")
def prefill_pause(job_id: str):
    status, body = _http("POST", f"{PREFILL_URL}/jobs/{job_id}/pause")
    return jsonify(body), status


@app.post("/api/prefill/<job_id>/resume")
def prefill_resume(job_id: str):
    status, body = _http("POST", f"{PREFILL_URL}/jobs/{job_id}/resume")
    return jsonify(body), status


@app.post("/api/prefill/<job_id>/handed-over")
def prefill_handed_over(job_id: str):
    status, body = _http("POST", f"{PREFILL_URL}/jobs/{job_id}/handed-over")
    return jsonify(body), status


@app.post("/api/handoff")
def handoff():
    """Forward a handover request with both limits to the decode process."""
    data = request.get_json(force=True)
    status, body = _http("POST", f"{DECODE_URL}/handoff", data)
    return jsonify(body), status


@app.get("/api/decode/<job_id>")
def decode_status(job_id: str):
    status, body = _http("GET", f"{DECODE_URL}/jobs/{job_id}")
    return jsonify(body), status


@app.post("/api/decode/<job_id>/interrupt")
def decode_interrupt(job_id: str):
    status, body = _http("POST", f"{DECODE_URL}/jobs/{job_id}/interrupt")
    return jsonify(body), status


@app.post("/api/decode/<job_id>/retry")
def decode_retry(job_id: str):
    """Forward optional fault-drill overrides for the retried attempt."""
    data = request.get_json(silent=True) or {}
    status, body = _http("POST", f"{DECODE_URL}/jobs/{job_id}/retry", data)
    return jsonify(body), status


@app.post("/api/decode/<job_id>/next")
def decode_next(job_id: str):
    status, body = _http("POST", f"{DECODE_URL}/jobs/{job_id}/next")
    return jsonify(body), status


@app.post("/api/reference")
def reference():
    """Single-process greedy decoding baseline for correctness comparison."""
    data = request.get_json(force=True)
    prompt = [int(x) for x in data["prompt"]]
    gen_len = int(data["gen_len"])
    result = reference_greedy(prompt, gen_len, WEIGHTS)
    return jsonify(result)


@app.get("/health")
def health():
    out = {"gateway": "ok", "kv_bytes_per_token": KV_BYTES_PER_TOKEN}
    for name, base in (("prefill", PREFILL_URL), ("decode", DECODE_URL)):
        try:
            _, body = _http("GET", f"{base}/health")
            out[name] = body
        except OSError as exc:
            out[name] = {"error": str(exc)}
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")),
            threaded=True, use_reloader=False)
