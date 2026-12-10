#!/usr/bin/env python3
"""Solo 36K prefill tok/s + TTFT and optional 490K 3-needle test on OpenAI-compatible server.
Usage: prefill_needle.py BASE MODEL [mode: prefill36k | needle490k | both]
"""
import json, random, sys, time, urllib.request

BASE = sys.argv[1].rstrip("/")
MODEL = sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else "prefill36k"

FILLER = (
    "In distributed systems engineering, careful instrumentation of memory bandwidth, "
    "cache hierarchy behavior, and synchronization overhead reveals bottlenecks that "
    "theoretical FLOP counts conceal across heterogeneous accelerators. "
)

def stream_chat(prompt, max_tokens=64):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    ttft = None
    text_parts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}")
        for raw in r:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("error"):
                raise RuntimeError(f"Server error: {obj}")
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {})
                c = delta.get("content") or ""
                if c:
                    if ttft is None:
                        ttft = time.time() - t0
                    text_parts.append(c)
    total_s = time.time() - t0
    return ttft or total_s, total_s, "".join(text_parts), usage

if MODE in ("prefill36k", "both"):
    # ~36K tokens (~1200 repeats of ~30-token paragraph)
    salt = f"[prefill-bench-{random.randrange(10**9)}] "
    prompt = salt + (FILLER * 1180) + "\nSummarize the core theme in one short sentence."
    ttft, tot, txt, usage = stream_chat(prompt, max_tokens=32)
    ptoks = usage.get("prompt_tokens", 0)
    pps = ptoks / ttft if ttft > 0 and ptoks else 0.0
    print(f"PREFILL36K: prompt_tokens={ptoks} ttft={ttft:.2f}s prefill_tok_s={pps:.1f} total={tot:.2f}s reply={txt[:100]!r}", flush=True)

if MODE in ("needle200k", "needle100k"):
    target_chunks = 3300 if MODE == "needle100k" else 6600
    n1 = f"ALPHA-{random.randrange(1000,9999)}"
    n2 = f"BRAVO-{random.randrange(1000,9999)}"
    n3 = f"CHARLIE-{random.randrange(1000,9999)}"
    c1 = FILLER * (target_chunks // 6)
    c2 = FILLER * (target_chunks // 3)
    salt = f"[needle-bench-{random.randrange(10**9)}] "
    prompt = (
        salt + c1 + f"\nSECRET CODE 1: {n1}\n"
        + c2 + f"\nSECRET CODE 2: {n2}\n"
        + c2 + f"\nSECRET CODE 3: {n3}\n"
        + c1
        + "\nList the exact values of SECRET CODE 1, SECRET CODE 2, and SECRET CODE 3 only."
    )
    ttft, tot, txt_out, usage = stream_chat(prompt, max_tokens=64)
    hits = sum(1 for k in (n1, n2, n3) if k in txt_out)
    ptoks = usage.get("prompt_tokens", 0)
    pps = ptoks / ttft if ttft > 0 and ptoks else 0.0
    print(f"{MODE.upper()}: prompt_tokens={ptoks} hits={hits}/3 ttft={ttft:.2f}s prefill_tok_s={pps:.1f} total={tot:.2f}s expected=({n1},{n2},{n3}) reply={txt_out!r}", flush=True)

if MODE in ("needle490k", "both"):
    # 3 needles embedded at 15%, 50%, 85% of ~490K tokens
    n1 = f"ALPHA-{random.randrange(1000,9999)}"
    n2 = f"BRAVO-{random.randrange(1000,9999)}"
    n3 = f"CHARLIE-{random.randrange(1000,9999)}"
    chunk = FILLER * 3600  # ~122.5K tokens per chunk (4 chunks -> ~490K tokens)
    salt = f"[needle-bench-{random.randrange(10**9)}] "
    prompt = (
        salt
        + chunk[:len(chunk)//2]
        + f"\nSECRET CODE 1: {n1}\n"
        + chunk
        + f"\nSECRET CODE 2: {n2}\n"
        + chunk
        + f"\nSECRET CODE 3: {n3}\n"
        + chunk[:len(chunk)//2]
        + chunk[:len(chunk)]
        + "\nList the exact values of SECRET CODE 1, SECRET CODE 2, and SECRET CODE 3 only."
    )
    ttft, tot, txt, usage = stream_chat(prompt, max_tokens=64)
    hits = sum(1 for k in (n1, n2, n3) if k in txt)
    ptoks = usage.get("prompt_tokens", 0)
    pps = ptoks / ttft if ttft > 0 and ptoks else 0.0
    print(f"NEEDLE490K: prompt_tokens={ptoks} hits={hits}/3 ttft={ttft:.2f}s prefill_tok_s={pps:.1f} total={tot:.2f}s expected=({n1},{n2},{n3}) reply={txt!r}", flush=True)
