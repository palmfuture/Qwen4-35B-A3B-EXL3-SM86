#!/usr/bin/env python3
"""tooltest.py BASE MODEL OUT.json [ROUNDS]: tool calls and JSON output, for comparing two server configurations.
(1) 10 chat requests (Thai and English) with OpenAI-style tools: the reply must call the expected function with
arguments that parse as JSON and carry the required keys (and the expected value where one is fixed). (2) 6 requests
with response_format json_object: the content must parse and carry the asked keys. Thinking off, temperature 0, then
the served sampling for the remaining rounds. Standard library only."""
import json, sys, urllib.request

BASE, MODEL, OUT = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
ROUNDS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert an amount between currencies",
     "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from": {"type": "string"},
                    "to": {"type": "string"}}, "required": ["amount", "from", "to"]}}},
    {"type": "function", "function": {"name": "create_event", "description": "Create a calendar event",
     "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "date": {"type": "string",
                    "description": "YYYY-MM-DD"}, "time": {"type": "string", "description": "HH:MM"},
                    "attendees": {"type": "array", "items": {"type": "string"}}},
                    "required": ["title", "date", "time"]}}},
    {"type": "function", "function": {"name": "search_products", "description": "Search the shop catalogue",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "max_price": {"type": "number"},
                    "category": {"type": "string"}}, "required": ["query"]}}},
]
CALLS = [
    ("อากาศที่เชียงใหม่ตอนนี้เป็นยังไง ขอเป็นองศาเซลเซียส", "get_weather", {"city": None, "unit": "celsius"}),
    ("What's the weather in Osaka right now?", "get_weather", {"city": None}),
    ("แปลงเงิน 2500 บาทเป็นเงินเยนให้หน่อย", "convert_currency", {"amount": 2500, "from": None, "to": None}),
    ("Convert 120.5 USD to EUR.", "convert_currency", {"amount": 120.5, "from": None, "to": None}),
    ("นัดประชุมทีมเรื่องงบประมาณวันที่ 2026-12-10 เวลา 14:30 เชิญคุณสมชายกับคุณวิภา", "create_event",
     {"title": None, "date": "2026-12-10", "time": "14:30", "attendees": None}),
    ("Schedule 'Dentist' on 2027-01-05 at 09:00.", "create_event", {"title": None, "date": "2027-01-05", "time": "09:00"}),
    ("หาหูฟังไร้สายราคาไม่เกิน 3000 บาท", "search_products", {"query": None, "max_price": 3000}),
    ("Find me running shoes under 80 dollars in the sports category.", "search_products",
     {"query": None, "max_price": 80, "category": None}),
    ("ช่วยดูสภาพอากาศที่ภูเก็ตแบบฟาเรนไฮต์", "get_weather", {"city": None, "unit": "fahrenheit"}),
    ("I need 50 GBP in Thai baht, how much is it?", "convert_currency", {"amount": 50, "from": None, "to": None}),
]
JSONS = [
    ("สรุปข้อความนี้เป็น JSON ที่มีคีย์ title, summary, tags (array): 'ร้านกาแฟเปิดใหม่ย่านอารีย์ เน้นกาแฟดริปจากน่าน'",
     ["title", "summary", "tags"]),
    ("Return JSON with keys name, age, city for: 'Anna is 31 and lives in Lisbon.'", ["name", "age", "city"]),
    ("แยกข้อมูลเป็น JSON คีย์ product, price, currency: 'โทรศัพท์รุ่นใหม่ราคา 15,990 บาท'", ["product", "price", "currency"]),
    ("Give a JSON object with keys steps (array of strings) and total_minutes for boiling an egg.",
     ["steps", "total_minutes"]),
    ("ตอบเป็น JSON คีย์ question, answer: 2 + 2 เท่ากับเท่าไร", ["question", "answer"]),
    ("JSON with keys language, greeting for Japanese, Korean and Thai, as a list under key items.", ["items"]),
]


def post(body):
    body = {"model": MODEL, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False}} | body
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]


res, ok_calls, ok_json, n_calls, n_json = [], 0, 0, 0, 0
for r in range(ROUNDS):
    temp = {"temperature": 0.0} if r == 0 else {}
    for q, fn, need in CALLS:
        m = post({"messages": [{"role": "user", "content": q}], "tools": TOOLS, "tool_choice": "auto"} | temp)
        tc = m.get("tool_calls") or []
        ok, why = False, "no tool call"
        if tc:
            f = tc[0]["function"]
            try:
                args = json.loads(f["arguments"])
                miss = [k for k in need if k not in args]
                bad = [k for k, v in need.items() if v is not None and k in args and str(args[k]).lower() != str(v).lower()
                       and not (isinstance(v, (int, float)) and str(args[k]).replace(",", "") in (str(v), f"{v}.0"))]
                ok = f["name"] == fn and not miss and not bad
                why = f"{f['name']} {args}" + (f" missing {miss}" if miss else "") + (f" wrong {bad}" if bad else "")
            except Exception as e:  # noqa: BLE001 - a broken call is a result
                why = f"arguments do not parse: {f.get('arguments')!r:.120} ({e})"
        ok_calls += ok; n_calls += 1
        res.append({"round": r, "kind": "tool", "q": q, "ok": ok, "detail": why})
        if not ok:
            print(f"   FAIL r{r} tool {q[:40]!r}: {why[:160]}", flush=True)
    for q, keys in JSONS:
        m = post({"messages": [{"role": "user", "content": q}], "response_format": {"type": "json_object"}} | temp)
        try:
            obj = json.loads(m["content"])
            ok = all(k in obj for k in keys)
            why = "" if ok else f"keys {list(obj)}"
        except Exception as e:  # noqa: BLE001
            ok, why = False, f"does not parse: {m.get('content')!r:.120} ({e})"
        ok_json += ok; n_json += 1
        res.append({"round": r, "kind": "json", "q": q, "ok": ok, "detail": why})
        if not ok:
            print(f"   FAIL r{r} json {q[:40]!r}: {why[:160]}", flush=True)
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"tool calls {ok_calls}/{n_calls}, JSON {ok_json}/{n_json}", flush=True)
