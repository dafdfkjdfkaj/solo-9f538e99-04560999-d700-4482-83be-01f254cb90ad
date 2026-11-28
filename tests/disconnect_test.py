#!/usr/bin/env python3
"""Disconnect / short-read drill against the running three services.

Covers:
  * a KV body cut short mid-chunk keeps the first token and the KV already
    prepared, charges every received byte (including a partial row) and
    reports the disconnect reason;
  * a later handover continues normally while the interrupted job waits;
  * retry asks only for the missing bytes, so an original transfer budget with
    exactly enough left still finishes the handover;
  * when the KV source is still unavailable on retry, the remaining recompute
    budget rebuilds the missing rows and generation continues;
  * when neither limit can cover the remaining work, retry fails with a
    reason while keeping progress and used budgets;
  * every completed sequence equals the single-process greedy reference.

Usage: python tests/disconnect_test.py [gateway_base_url]
"""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
PASS, FAIL = 0, 0
KV = 256


def call(method, path, payload=None, allow_fail=False):
    url = BASE + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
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
        time.sleep(0.1)
    raise AssertionError("prefill never finished")


def wait_status(job_id, statuses, timeout=30):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        _, last = call("GET", f"/api/decode/{job_id}")
        if last["status"] in statuses:
            return last
        time.sleep(0.1)
    raise AssertionError(f"never reached {statuses}, last={last}")


def submit(prompt, gen_len):
    _, pf = call("POST", "/api/jobs", {"prompt": prompt, "gen_len": gen_len})
    return wait_prefill(pf["job_id"])


def handoff(pf, tx, rc, **extra):
    payload = {
        "source_prefill_job": pf["job_id"],
        "prompt": pf["prompt"],
        "gen_len": pf["gen_len"],
        "first_token": pf["first_token"],
        "transfer_budget_bytes": tx,
        "recompute_budget_tokens": rc,
    }
    payload.update(extra)
    return call("POST", "/api/handoff", payload, allow_fail=True)


def generate(job_id, gen_len):
    for _ in range(gen_len - 1):
        call("POST", f"/api/decode/{job_id}/next")
    _, j = call("GET", f"/api/decode/{job_id}")
    return j


PROMPT = [3, 17, 42, 8, 55, 21, 9, 33]
GEN = 6
_, REF = call("POST", "/api/reference", {"prompt": PROMPT, "gen_len": GEN})

print("== A. short read mid-chunk, then exact-fit retry after recovery ==")
pf = submit(PROMPT, GEN)
# 8 rows need 2048 bytes; drop after 600 bytes (first 512B chunk complete,
# second chunk stops 88 bytes in).
code, body = handoff(pf, tx=2048, rc=0, drop_after_bytes=600)
check("handover accepted with disconnect drill", code == 202 and body["accepted"])
dc = wait_status(body["job"]["job_id"], {"interrupted", "ready", "failed"})
check("disconnect interrupts preparation", dc["status"] == "interrupted", str(dc))
check("first token kept after short read", dc["first_token"] == REF["generated"][0])
check("one complete KV chunk retained", dc["prepared_transfer"] == 2, str(dc))
check("all received bytes charged (600 incl. partial row)",
      dc["transfer_used_bytes"] == 600, str(dc["transfer_used_bytes"]))
check("partial bytes retained for resumption", dc["pending_partial_bytes"] == 88,
      str(dc["pending_partial_bytes"]))
check("reason names the disconnect", "disconnected" in (dc["reason"] or ""),
      str(dc.get("reason")))

# While A waits, an unrelated handover must still prepare and generate.
pf2 = submit([5, 50, 15, 60], 4)
code2, body2 = handoff(pf2, tx=1024, rc=4)
check("later handover accepted while A waits", code2 == 202 and body2["accepted"])
dc2 = wait_status(body2["job"]["job_id"], {"ready"})
dc2 = generate(dc2["job_id"], 4)
_, ref2 = call("POST", "/api/reference",
               {"prompt": [5, 50, 15, 60], "gen_len": 4})
check("later handover prepared and continued",
      [5, 50, 15, 60] + dc2["generated"] == ref2["sequence"])

# Connection restored; the original budget has exactly the missing 1448 bytes
# left (424 tail + 1024 for the remaining two chunks).
code, retry = call("POST", f"/api/decode/{dc['job_id']}/retry",
                   {"simulate_source_down": False}, allow_fail=True)
check("exact-fit retry accepted", code == 200, str(retry))
dc = wait_status(dc["job_id"], {"ready", "failed", "interrupted"})
check("exact-fit retry finished preparation", dc["status"] == "ready", str(dc))
check("retry did not re-charge received bytes",
      dc["transfer_used_bytes"] == 2048, str(dc["transfer_used_bytes"]))
dc = generate(dc["job_id"], GEN)
check("sequence after short-read retry matches greedy",
      PROMPT + dc["generated"] == REF["sequence"],
      f"{PROMPT + dc['generated']} vs {REF['sequence']}")

print("\n== B. source still down on retry: recompute the missing rows ==")
pf = submit(PROMPT, GEN)
# 2 prefix rows recomputed + 6 transferred (1536B); drop after 640 bytes.
code, body = handoff(pf, tx=1536, rc=6, drop_after_bytes=640)
dc = wait_status(body["job"]["job_id"], {"interrupted"})
check("mixed plan interrupted by short read", dc["status"] == "interrupted", str(dc))
check("only 640 bytes charged", dc["transfer_used_bytes"] == 640,
      str(dc["transfer_used_bytes"]))
used_before = dc["transfer_used_bytes"]
code, retry = call("POST", f"/api/decode/{dc['job_id']}/retry",
                   {"simulate_source_down": True}, allow_fail=True)
check("retry with unavailable source accepted", code == 200, str(retry))
dc = wait_status(dc["job_id"], {"ready", "failed", "interrupted"})
check("source-down retry reached ready via fallback", dc["status"] == "ready",
      str(dc))
check("fallback recomputed the missing rows", dc["fallback_mode"] is True
      and dc["recompute_used"] == 6, str(dc))
check("fallback kept transfer usage", dc["transfer_used_bytes"] == used_before,
      str(dc["transfer_used_bytes"]))
dc = generate(dc["job_id"], GEN)
check("sequence after source-down fallback matches greedy",
      PROMPT + dc["generated"] == REF["sequence"],
      f"{PROMPT + dc['generated']} vs {REF['sequence']}")

print("\n== C. neither limit can cover the rest: fail with reason, keep usage ==")
pf = submit(PROMPT, GEN)
# transfer covers 4 rows (1024B), recompute covers 4 -> exact fit on attempt 1.
code, body = handoff(pf, tx=1024, rc=4, drop_after_bytes=300)
dc = wait_status(body["job"]["job_id"], {"interrupted"})
check("attempt 1 interrupted with partial row", dc["status"] == "interrupted",
      str(dc))
check("300 bytes charged on attempt 1", dc["transfer_used_bytes"] == 300,
      str(dc["transfer_used_bytes"]))
# Missing: 212 tail + 512 for the second planned chunk = 724 > 724 left?
# tx left = 1024-300 = 724, so resume is still possible; make it infeasible by
# retrying with the source down and only 2 recompute tokens left (need 6).
code, retry = call("POST", f"/api/decode/{dc['job_id']}/retry",
                   {"simulate_source_down": True}, allow_fail=True)
check("retry rejected with 422 when both limits fall short", code == 422,
      str(retry))
check("rejection explains both remaining limits", "infeasible" in retry["reason"],
      retry.get("reason"))
_, after = call("GET", f"/api/decode/{dc['job_id']}")
check("failed retry kept progress and used budgets",
      after["transfer_used_bytes"] == 300
      and after["recompute_used"] == dc["recompute_used"]
      and after["first_token"] == REF["generated"][0],
      str(after))

print("\n== D. source down from the start, retry recomputes within budget ==")
pf = submit(PROMPT, 2)
code, body = handoff(pf, tx=2048, rc=8, simulate_source_down=True)
dc = wait_status(body["job"]["job_id"], {"interrupted"})
check("initial source outage interrupts without charging", dc["disconnects"] == 1
      and dc["transfer_used_bytes"] == 0, str(dc))
code, retry = call("POST", f"/api/decode/{dc['job_id']}/retry",
                   {"simulate_source_down": True}, allow_fail=True)
check("retry with outage accepted when recompute covers all",
      code == 200, str(retry))
dc = wait_status(dc["job_id"], {"ready", "failed"})
check("all-recompute fallback reached ready", dc["status"] == "ready", str(dc))
check("fallback used exactly prompt rows", dc["recompute_used"] == 8,
      str(dc["recompute_used"]))
dc = generate(dc["job_id"], 2)
check("outage fallback sequence matches greedy",
      PROMPT + dc["generated"] == REF["sequence"][:len(PROMPT) + 2])

print("\n== E. one job waiting for the rest of its body does not block others ==")
pf = submit(PROMPT, GEN)
# Hold the first chunk open for a while after sending 100 bytes.
code, body = handoff(pf, tx=2048, rc=0, stall_after_bytes=100)
dc = wait_status(body["job"]["job_id"], {"preparing", "ready", "interrupted"})
check("waiting job is still preparing (holding partial body)",
      dc["status"] == "preparing", str(dc["status"]))
# A later handover must prepare and continue while the first is mid-body.
pf2 = submit([9, 4, 20, 63], 3)
t0 = time.time()
code2, body2 = handoff(pf2, tx=1024, rc=4)
check("later handover accepted while body is pending",
      code2 == 202 and body2["accepted"])
dc2 = wait_status(body2["job"]["job_id"], {"ready", "failed"})
elapsed2 = time.time() - t0
check("later handover prepared without waiting for the stalled body",
      dc2["status"] == "ready" and elapsed2 < 4.0,
      f"status={dc2['status']} after {elapsed2:.1f}s")
dc2 = generate(dc2["job_id"], 3)
_, ref2 = call("POST", "/api/reference",
               {"prompt": [9, 4, 20, 63], "gen_len": 3})
check("later sequence matches greedy",
      [9, 4, 20, 63] + dc2["generated"] == ref2["sequence"])
# The stalled job finishes once the rest of the body arrives.
dc = wait_status(dc["job_id"], {"ready", "interrupted", "failed"}, timeout=30)
check("stalled job eventually completes", dc["status"] == "ready", str(dc["status"]))
dc = generate(dc["job_id"], GEN)
check("stalled-then-completed sequence matches greedy",
      PROMPT + dc["generated"] == REF["sequence"],
      f"{PROMPT + dc['generated']} vs {REF['sequence']}")

print(f"\n==== RESULT: {PASS} passed, {FAIL} failed ====")
sys.exit(1 if FAIL else 0)
