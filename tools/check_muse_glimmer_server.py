#!/usr/bin/env python3
"""End-to-end HTTP/SSE server & ATEM tool-calling check for Muse Glimmer 1.5.

Usage:
  tools/capped.sh 36G python3 tools/check_muse_glimmer_server.py bazel-bin/app/rattlenode MODEL [extra args...]
"""
import http.client
import json
import subprocess
import sys
import threading
import time

PORT = 18089
bad = 0

server = subprocess.Popen(
    [sys.argv[1], "-m", sys.argv[2], "--serve", "--port", str(PORT), *sys.argv[3:]],
    stderr=subprocess.PIPE,
    text=True,
)
log = []
threading.Thread(target=lambda: [log.append(l.rstrip()) for l in server.stderr], daemon=True).start()

deadline = time.time() + 120
while not any("listening" in l for l in log):
    if server.poll() is not None:
        sys.exit("server exited early:\n" + "\n".join(log))
    if time.time() > deadline:
        server.terminate()
        sys.exit("server startup timeout:\n" + "\n".join(log))
    time.sleep(0.2)


def check(name, ok, seen=""):
    global bad
    if not ok:
        bad += 1
    print(("ok    " if ok else "FAILED"), name, "" if ok else str(seen)[:400], flush=True)


def req(method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    if body is not None:
        c.request(method, path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    else:
        c.request(method, path)
    r = c.getresponse()
    text = r.read().decode()
    c.close()
    return r.status, text


try:
    # 1. /health and /v1/models
    st, txt = req("GET", "/health")
    check("GET /health", st == 200, (st, txt))
    st, txt = req("GET", "/v1/models")
    models = json.loads(txt) if st == 200 else {}
    check("GET /v1/models", st == 200 and any("Muse-Glimmer" in m.get("id", "") for m in models.get("data", [])), (st, txt))

    # 2. OpenAI /v1/chat/completions (non-streaming, thinking + answer)
    st, txt = req(
        "POST",
        "/v1/chat/completions",
        {
            "model": "Muse-Glimmer-1.5-30B",
            "messages": [{"role": "user", "content": "What is 2+2? Reply with just the number."}],
            "reasoning_effort": "low",
            "temperature": 0,
            "max_tokens": 96,
        },
    )
    resp = json.loads(txt) if st == 200 else {}
    msg = resp.get("choices", [{}])[0].get("message", {}) if resp else {}
    check(
        "POST /v1/chat/completions non-stream (thinking + content)",
        st == 200 and "4" in (msg.get("content") or "") and len(msg.get("reasoning_content") or "") > 0,
        (st, msg),
    )

    # 3. OpenAI /v1/chat/completions (streaming SSE)
    st, txt = req(
        "POST",
        "/v1/chat/completions",
        {
            "model": "Muse-Glimmer-1.5-30B",
            "messages": [{"role": "user", "content": "What is 2+2? Reply with just the number."}],
            "reasoning_effort": "low",
            "temperature": 0,
            "max_tokens": 96,
            "stream": True,
        },
    )
    events = [json.loads(e[6:]) for e in txt.split("\n\n") if e.startswith("data: ") and e[6:] != "[DONE]"]
    s_content = "".join((ev["choices"][0]["delta"].get("content") or "") for ev in events if ev.get("choices"))
    s_reason = "".join((ev["choices"][0]["delta"].get("reasoning_content") or "") for ev in events if ev.get("choices"))
    check(
        "POST /v1/chat/completions SSE stream",
        st == 200 and "4" in s_content and len(s_reason) > 0 and "[DONE]" in txt,
        (st, s_content, len(s_reason)),
    )

    # 4. Anthropic /v1/messages (thinking + text blocks)
    st, txt = req(
        "POST",
        "/v1/messages",
        {
            "model": "Muse-Glimmer-1.5-30B",
            "messages": [{"role": "user", "content": "What is 2+2? Reply with just the number."}],
            "thinking": {"type": "enabled", "budget_tokens": 64},
            "temperature": 0,
            "max_tokens": 96,
        },
    )
    aresp = json.loads(txt) if st == 200 else {}
    blocks = aresp.get("content", [])
    has_think = any(b.get("type") == "thinking" and len(b.get("thinking", "")) > 0 for b in blocks)
    has_text = any(b.get("type") == "text" and "4" in b.get("text", "") for b in blocks)
    check("POST /v1/messages (thinking + text)", st == 200 and has_think and has_text, (st, blocks))

    # 5. OpenAI /v1/chat/completions with forced ATEM tool_choice + strict: true grammar
    weather_tool = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "units": {"type": "string", "enum": ["c", "f"]},
                    },
                    "required": ["city", "units"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    st, txt = req(
        "POST",
        "/v1/chat/completions",
        {
            "model": "Muse-Glimmer-1.5-30B",
            "messages": [{"role": "user", "content": "What is the weather in Paris in Celsius?"}],
            "tools": weather_tool,
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "reasoning_effort": "low",
            "temperature": 0,
            "max_tokens": 64,
        },
    )
    tresp = json.loads(txt) if st == 200 else {}
    ch0 = tresp.get("choices", [{}])[0] if tresp else {}
    tcalls = ch0.get("message", {}).get("tool_calls") or []
    ok_tool = False
    if st == 200 and len(tcalls) == 1 and tcalls[0]["function"]["name"] == "get_weather":
        args = json.loads(tcalls[0]["function"]["arguments"])
        ok_tool = isinstance(args.get("city"), str) and args.get("units") in ("c", "f")
    check(
        "POST /v1/chat/completions ATEM strict tool_choice",
        ok_tool and ch0.get("finish_reason") == "tool_calls",
        (st, ch0),
    )

finally:
    server.terminate()
    try:
        server.wait(timeout=10)
    except subprocess.TimeoutExpired:
        server.kill()

print("\nServer log (tail):")
for line in log[-10:]:
    print(" ", line)
sys.exit(1 if bad else 0)
