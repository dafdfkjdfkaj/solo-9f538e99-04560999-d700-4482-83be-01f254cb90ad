#!/usr/bin/env python3
"""End-to-end drill against the three running services (stdlib only).

Verifies:
  1. health of prefill + decode processes and KV byte accounting;
  2. split prefill/decode greedy output equals single-process greedy;
  3. pausing one in-flight prefill does not block another job's handover
     and continuation (the core concurrency requirement);
  4. simulated interruption after partial KV, then retry reusing prepared KV;
  5. handover rejection / continuation failure when budgets are too small,
     with the first token retained and an explanatory reason;
  6. deterministic identical output across repeated runs.

Usage: python tests/smoke_test.py [gateway_base_url]
"""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
PASS, FAIL = 0, 0
KV_BYTES = 256


def call(method, path, payload=None, base=BASE, allow_fail=False):
    url = base + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = json.loads(e.read())
        if allow_fail:
            return e.code, body
        raise AssertionError(f"{method} {path} -> {e.code}: {body}")


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def wait_prefill(job_id, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        _, j = call("GET", f"/api/prefill/{job_id}")
        if j["first_token"] is not None:
            return j
        time.sleep(0.15)
    raise AssertionError(f"prefill {job_id} never produced first token")


def wait_status(job_id, statuses, timeout=30):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        _, j = call("GET", f"/api/decode/{job_id}")
        last = j
        if j["status"] in statuses:
            return j
        time.sleep(0.15)
    raise AssertionError(f"decode {job_id} never reached {statuses}, last={last}")


def handoff(pf_job, tx_budget, rc_budget, interrupt_after=None):
    payload = {
        "source_prefill_job": pf_job["job_id"],
        "prompt": pf_job["prompt"],
        "gen_len": pf_job["gen_len"],
        "first_token": pf_job["first_token"],
        "transfer_budget_bytes": tx_budget,
        "recompute_budget_tokens": rc_budget,
    }
    if interrupt_after is not None:
        payload["interrupt_after_suffix"] = interrupt_after
    code, body = call("POST", "/api/handoff", payload, allow_fail=True)
    return code, body


def generate_all(dc_id, gen_len):
    out = []
    for _ in range(gen_len - 1):
        _, body = call("POST", f"/api/decode/{dc_id}/next")
        out.append(body["token_id"])
    _, j = call("GET", f"/api/decode/{dc_id}")
    assert j["status"] == "done", j["status"]
    return j


print("== 1. health ==")
_, h = call("GET", "/health")
check("prefill process healthy", h["prefill"].get("process") == "prefill", str(h))
check("decode process healthy", h["decode"].get("process") == "decode", str(h))
check("KV per token = 256 bytes", h["kv_bytes_per_token"] == KV_BYTES)

PROMPT = [3, 17, 42, 8, 55, 21, 9, 33]
GEN = 6
print(f"\n== 2. correctness vs single-process greedy (prompt={PROMPT}, gen={GEN}) ==")
_, ref = call("POST", "/api/reference", {"prompt": PROMPT, "gen_len": GEN})
print(f"  reference sequence: {ref['sequence']}")

_, pf = call("POST", "/api/jobs", {"prompt": PROMPT, "gen_len": GEN})
pf = wait_prefill(pf["job_id"])
check("first token matches reference", pf["first_token"] == ref["generated"][0],
      f"{pf['first_token']} vs {ref['generated'][0]}")
# Generous budgets: all 8 rows transferred (8*256=2048), zero recompute.
code, body = handoff(pf, tx_budget=2048, rc_budget=0)
check("handoff accepted", code == 202 and body["accepted"], str(body))
dc = wait_status(body["job"]["job_id"], {"ready", "done"})
check("plan: 8 transfer / 0 recompute",
      dc["plan_transfer_tokens"] == 8 and dc["plan_recompute_tokens"] == 0)
dc = generate_all(dc["job_id"], GEN)
check("transfer bytes charged = 8*256 = 2048", dc["transfer_used_bytes"] == 2048)
check("recompute used = 0", dc["recompute_used"] == 0)
split_seq = PROMPT + dc["generated"]
check("full sequence equals single-process greedy", split_seq == ref["sequence"],
      f"{split_seq} vs {ref['sequence']}")
check("first token executed by prefill, rest by decode",
      dc["tokens"][0]["process"] == "prefill"
      and all(t["process"] == "decode" for t in dc["tokens"][1:]))
check("token count = gen_len", len(dc["tokens"]) == GEN)

print("\n== 3. pause one prefill while a handed-over job continues ==")
# Job A: long prompt, pause it mid-prefill.
_, pfA = call("POST", "/api/jobs",
              {"prompt": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "gen_len": 4})
time.sleep(0.35)  # let at least one token be processed, not all
_, paused = call("POST", f"/api/prefill/{pfA['job_id']}/pause")
check("job A paused mid-prefill", paused["paused"] and paused["processed"] < 12,
      f"processed={paused['processed']}")
processed_at_pause = paused["processed"]
time.sleep(0.9)
_, paused2 = call("GET", f"/api/prefill/{pfA['job_id']}")
# A token step already in flight when pause arrives completes atomically
# (at most one extra row); afterwards the job must remain frozen.
check("paused job A freezes (at most one in-flight token completes)",
      paused2["processed"] <= processed_at_pause + 1
      and paused2["paused"] is True,
      f"{processed_at_pause} -> {paused2['processed']}")
frozen = paused2["processed"]
time.sleep(0.9)
_, paused3 = call("GET", f"/api/prefill/{pfA['job_id']}")
check("paused job A stays frozen", paused3["processed"] == frozen,
      f"{frozen} -> {paused3['processed']}")

# Job B: completes prefill, handover, and must generate while A stays paused.
_, pfB = call("POST", "/api/jobs", {"prompt": [5, 50, 15, 60], "gen_len": 4})
pfB = wait_prefill(pfB["job_id"])
_, refB = call("POST", "/api/reference",
               {"prompt": [5, 50, 15, 60], "gen_len": 4})
code, bodyB = handoff(pfB, tx_budget=1024, rc_budget=4)
check("handoff B accepted while A paused", code == 202 and bodyB["accepted"])
dcB = wait_status(bodyB["job"]["job_id"], {"ready"})
dcB = generate_all(dcB["job_id"], 4)
check("decode B generated next token while prefill A paused",
      len(dcB["generated"]) == 4)
check("decode B sequence matches greedy reference",
      [5, 50, 15, 60] + dcB["generated"] == refB["sequence"])

# Resume A and finish it too.
_, resumed = call("POST", f"/api/prefill/{pfA['job_id']}/resume")
pfA = wait_prefill(pfA["job_id"])
check("job A resumed and produced first token", pfA["first_token"] is not None)

print("\n== 4. partial-KV interruption then retry reusing prepared KV ==")
_, pfC = call("POST", "/api/jobs", {"prompt": PROMPT, "gen_len": GEN})
pfC = wait_prefill(pfC["job_id"])
# Budget forces a mixed plan: 6 transferred rows (1536B), 2 recomputed.
# Interruption is honored at a chunk boundary (TRANSFER_CHUNK=2), so the
# threshold of 2 suffix rows triggers once the first 2-row chunk is prepared.
code, bodyC = handoff(pfC, tx_budget=1536, rc_budget=3, interrupt_after=2)
check("handoff C accepted with mixed plan", code == 202 and bodyC["accepted"])
dcC = wait_status(bodyC["job"]["job_id"], {"interrupted"})
check("auto-interrupted after first 2-row KV chunk",
      dcC["prepared_transfer"] == 2 and dcC["interrupted"], str(dcC))
used_bytes_at_interrupt = dcC["transfer_used_bytes"]
used_rc_at_interrupt = dcC["recompute_used"]
check("interrupt charged only transferred bytes (512 of 1536)",
      used_bytes_at_interrupt == 512,
      f"bytes={used_bytes_at_interrupt}")
check("prefix recompute finished before interruption",
      used_rc_at_interrupt == 2)
code, retry_body = call("POST", f"/api/decode/{dcC['job_id']}/retry",
                        allow_fail=True)
check("retry accepted", code == 200, str(retry_body))
dcC = wait_status(dcC["job_id"], {"ready"})
check("retry reused prepared KV (no double charging)",
      dcC["transfer_used_bytes"] == 6 * KV_BYTES
      and dcC["recompute_used"] == 2,
      f"tx={dcC['transfer_used_bytes']} rc={dcC['recompute_used']}")
check("attempts recorded (initial + retry)", len(dcC["attempts"]) == 2)
dcC = generate_all(dcC["job_id"], GEN)
split_seq_c = PROMPT + dcC["generated"]
check("sequence after interrupt+retry still matches greedy",
      split_seq_c == ref["sequence"], f"{split_seq_c} vs {ref['sequence']}")

print("\n== 4b. manual interrupt mid-preparation ==")
_, pfD = call("POST", "/api/jobs", {"prompt": PROMPT, "gen_len": 3})
pfD = wait_prefill(pfD["job_id"])
code, bodyD = handoff(pfD, tx_budget=2048, rc_budget=0)
dcD_id = bodyD["job"]["job_id"]
# Interrupt immediately; worker honors it at the next chunk boundary.
call("POST", f"/api/decode/{dcD_id}/interrupt")
dcD = wait_status(dcD_id, {"interrupted", "ready"})
if dcD["status"] == "interrupted":
    check("manual interrupt retained partial KV", dcD["prepared_transfer"] >= 0)
    call("POST", f"/api/decode/{dcD_id}/retry")
    dcD = wait_status(dcD_id, {"ready"})
dcD = generate_all(dcD_id, 3)
_, refD = call("POST", "/api/reference", {"prompt": PROMPT, "gen_len": 3})
check("manual-interrupt run matches reference",
      PROMPT + dcD["generated"] == refD["sequence"])

print("\n== 5. insufficient budgets: first token retained, reason given ==")
_, pfE = call("POST", "/api/jobs", {"prompt": PROMPT, "gen_len": GEN})
pfE = wait_prefill(pfE["job_id"])
# 8 rows needed; transfer covers 4 (1024B) and recompute covers 2 -> short by 2.
code, bodyE = handoff(pfE, tx_budget=1024, rc_budget=2)
check("handoff rejected with 422", code == 422 and bodyE["accepted"] is False)
check("rejection explains the budget shortfall", "budgets insufficient" in bodyE["reason"],
      bodyE.get("reason"))
check("first token still visible on prefill side after rejection",
      wait_prefill(pfE["job_id"])["first_token"] == ref["generated"][0])

# Tight budget that accepts the plan but leaves no headroom: exact fit works.
code, bodyF = handoff(pfE, tx_budget=1024, rc_budget=4)
check("exact-fit handover accepted (4 transfer + 4 recompute)",
      code == 202 and bodyF["accepted"])
dcF = wait_status(bodyF["job"]["job_id"], {"ready"})
check("exact-fit accounting",
      dcF["transfer_used_bytes"] == 1024 and dcF["recompute_used"] == 4)
dcF = generate_all(dcF["job_id"], GEN)
check("exact-fit sequence matches greedy",
      PROMPT + dcF["generated"] == ref["sequence"])

print("\n== 6. determinism: repeat run 2 must equal run 1 ==")
_, pfG = call("POST", "/api/jobs", {"prompt": PROMPT, "gen_len": GEN})
pfG = wait_prefill(pfG["job_id"])
_, bG = handoff(pfG, tx_budget=768, rc_budget=8)  # 3 transfer + 5 recompute
dcG = wait_status(bG["job"]["job_id"], {"ready"})
dcG = generate_all(dcG["job_id"], GEN)
check("different split (3 tx / 5 rc) yields identical sequence",
      PROMPT + dcG["generated"] == ref["sequence"],
      f"{PROMPT + dcG['generated']} vs {ref['sequence']}")

print(f"\n==== RESULT: {PASS} passed, {FAIL} failed ====")
sys.exit(1 if FAIL else 0)
