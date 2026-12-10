#!/usr/bin/env python3
"""Decode throughput benchmark for Qwen4-35B-A3B EXL3 on TensorFold:
Workloads: en, th, code; 1 stream (2 runs), 4 streams, 8 streams; 512 tokens out;
temperature=0.7, top_p=0.8, top_k=20, enable_thinking=False.
Usage: fbench_tf.py BASE MODEL LABEL OUT.json [streams_csv]
"""
import json, random, sys, threading, time, urllib.request

BASE = sys.argv[1].rstrip("/")
MODEL = sys.argv[2]
LABEL = sys.argv[3]
OUT = sys.argv[4]
STREAMS = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "1,1,4,8").split(",")]

P = {
    "en": "Write a detailed, multi-section technical essay (at least 1500 words) on the history of the GPU, from "
          "fixed-function graphics pipelines to modern AI accelerators. Use headings.",
    "th": "เขียนบทความภาษาไทยยาวอย่างน้อย 1,500 คำ แบ่งเป็นหัวข้อ เรื่องประวัติการรถไฟในประเทศไทย ตั้งแต่สมัยรัชกาลที่ 5 "
          "จนถึงรถไฟความเร็วสูงในปัจจุบัน",
    "code": "Write a Python LRU cache class (O(1) get and put, using a dict plus a doubly linked list) with type hints "
            "and docstrings, then a set of pytest unit tests for it.",
}


def get_draft_stats():
    for path in ("/v1/stats", "/stats", "/status"):
        try:
            d = json.loads(urllib.request.urlopen(BASE + path, timeout=5).read())
            if isinstance(d, dict):
                drafted = d.get("drafted_tokens") or d.get("drafted") or d.get("tokens", {}).get("drafted", 0)
                accepted = d.get("accepted_tokens") or d.get("accepted") or d.get("tokens", {}).get("accepted", 0)
                rounds = d.get("draft_rounds") or d.get("rounds") or d.get("tokens", {}).get("rounds", 0)
                if drafted or accepted or rounds:
                    return {"drafted": float(drafted), "accepted": float(accepted), "rounds": float(rounds)}
        except Exception:
            pass
    try:
        txt = urllib.request.urlopen(BASE + "/metrics", timeout=5).read().decode()
        out = {"drafted": 0.0, "accepted": 0.0, "rounds": 0.0}
        for line in txt.splitlines():
            if line.startswith("#") or " " not in line:
                continue
            k, v = line.rsplit(" ", 1)
            try:
                fv = float(v)
            except ValueError:
                continue
            if "draft" in k and "accept" in k and "pos" not in k:
                out["accepted"] += fv
            elif ("drafted" in k or "num_drafts" in k) and "accept" not in k:
                out["drafted"] += fv
            elif "round" in k:
                out["rounds"] += fv
        return out
    except Exception:
        return {"drafted": 0.0, "accepted": 0.0, "rounds": 0.0}


def chat(prompt):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": f"[run {random.randrange(10**9)}] {prompt}"}],
        "max_tokens": 512,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=900).read())
    usage = resp.get("usage", {})
    toks = usage.get("completion_tokens", 0)
    extra_d = resp.get("drafted_tokens") or resp.get("timings", {}).get("drafted", 0) or 0
    extra_a = resp.get("accepted_tokens") or resp.get("timings", {}).get("accepted", 0) or 0
    extra_r = resp.get("draft_rounds") or resp.get("timings", {}).get("rounds", 0) or 0
    return toks, float(extra_d), float(extra_a), float(extra_r)


def section(prompt, n):
    m0 = get_draft_stats()
    res = [None] * n
    def one(i):
        res[i] = chat(prompt)
    t0 = time.time()
    ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in ts: t.start()
    for t in ts: t.join()
    dt = time.time() - t0
    m1 = get_draft_stats()
    tot_toks = sum(r[0] for r in res)
    d_drafted = max(m1["drafted"] - m0["drafted"], sum(r[1] for r in res))
    d_accepted = max(m1["accepted"] - m0["accepted"], sum(r[2] for r in res))
    d_rounds = max(m1["rounds"] - m0["rounds"], sum(r[3] for r in res))
    al = round(tot_toks / d_rounds, 2) if d_rounds > 0 else (round(1.0 + d_accepted / d_rounds, 2) if d_rounds > 0 else None)
    return {
        "streams": n,
        "tokens": tot_toks,
        "seconds": round(dt, 2),
        "tok_s": round(tot_toks / dt, 1),
        "drafted": int(d_drafted),
        "accepted": int(d_accepted),
        "rounds": int(d_rounds),
        "al": al,
    }


out = {"label": LABEL, "streams": STREAMS, "sections": {}}
for w, prompt in P.items():
    chat(prompt)  # warm-up
    rows = [section(prompt, n) for n in STREAMS]
    out["sections"][w] = rows
    summary = ", ".join(f"{r['streams']}s={r['tok_s']} tok/s (AL={r['al']})" for r in rows)
    print(f"   {w:4s}: {summary}", flush=True)
json.dump(out, open(OUT, "w"), indent=2)
