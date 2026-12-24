#!/usr/bin/env python3
"""Asks a server that follows the chat template of its model's file, and compares its prompts with the ones that transformers makes.

Usage: ref/.venv/bin/python tools/check_layout.py RATTLENODE MODEL.gguf [MMPROJ.gguf] [MORE OPTIONS OF THE SERVER]
"""
import base64, json, os, subprocess, sys, tempfile, time, urllib.error, urllib.request
sys.path[:0] = ["/mnt/Stuff/llama.cpp/gguf-py", "tools"]
from gguf import GGUFReader
from transformers.utils.chat_template_utils import _compile_jinja_template

PORT = 8105
program, model, *more = sys.argv[1:]
eyes = more.pop(0) if more and more[0].endswith(".gguf") else None
fields = GGUFReader(model).fields
source = fields["tokenizer.chat_template"].contents()
names = fields["tokenizer.ggml.tokens"]
def token(name): return names.contents(int(fields[f"tokenizer.ggml.{name}_token_id"].contents())) if f"tokenizer.ggml.{name}_token_id" in fields else ""
bad = 0


def say(right, what):
    global bad
    bad += not right
    print(("ok     " if right else "FAILED ") + what, flush=True)


def ask(path, body):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as answer: return answer.status, json.load(answer)
    except urllib.error.HTTPError as error: return error.code, json.loads(error.read())


def start(template):
    server = subprocess.Popen([program, "-m", model, "--serve", "--port", str(PORT), "--chat-template", template, *(["--mmproj", eyes] if eyes else []), *more], stdout=subprocess.DEVNULL, stderr=open("logs/layout.log", "w"))
    for _ in range(600):
        try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); return server
        except OSError: time.sleep(0.2)
        if server.poll() is not None: sys.exit("the server ended: " + open("logs/layout.log").read()[-500:])


def stop(server): server.terminate(); server.wait(60)


TOOLS = [{"type": "function", "function": {"name": "weather", "description": "The weather of a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
CALL = {"id": "abc123def", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Rome"}'}}
TALKS = {
    "a question": ([{"role": "user", "content": "Hello there"}], None),
    "a system text": ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "\n Hi  "}], None),
    "a longer talk": ([{"role": "user", "content": "One"}, {"role": "assistant", "content": "Two", "reasoning_content": "Hm."}, {"role": "user", "content": "Three"}], None),
    "tools": ([{"role": "user", "content": "How is Rome?"}, {"role": "assistant", "content": "", "tool_calls": [CALL]}, {"role": "tool", "tool_call_id": "abc123def", "content": "sunny"}], TOOLS),
}


def official(messages, tools):
    messages = json.loads(json.dumps(messages))
    names = {}
    for message in messages:
        for own in message.get("tool_calls", []):
            own["function"]["arguments"] = json.loads(own["function"]["arguments"])
            names[own["id"]] = own["function"]["name"]
        if message["role"] == "tool": message["name"] = names[message["tool_call_id"]]
        if message.get("content") == "" and message.get("tool_calls"): message["content"] = ""
    own = {"tools": tools} if tools else {}
    return _compile_jinja_template(source).render(messages=messages, add_generation_prompt=True, enable_thinking=True, reasoning_effort="high", preserve_thinking=False, bos_token=token("bos"), eos_token=token("eos"), **own)


server = start("own")
try:
    for name, (messages, tools) in TALKS.items():
        try: wanted = official(messages, tools)
        except Exception as error: wanted = None; print("transformers:", error)
        status, answer = ask("/apply-template", {"messages": messages, **({"tools": tools} if tools else {})})
        if wanted is None: say(status == 400, f"{name} is refused by both: {str(answer)[:150]}"); continue
        same = status == 200 and answer["prompt"] == wanted
        say(same, f"{name}: the same text as transformers")
        if not same: print(repr(wanted)[-700:]); print(repr(answer.get("prompt", answer))[-700:])
    mark = token("eos")
    status, answer = ask("/v1/chat/completions", {"messages": [{"role": "user", "content": "What is 17 + 25? Answer with the number."}], "temperature": 0, "max_tokens": 1500})
    say(status == 200 and "42" in answer["choices"][0]["message"]["content"], f"an answer: {str(answer)[:300]}")
    say(status == 200 and answer["choices"][0]["finish_reason"] == "stop" and answer["choices"][0]["message"].get("reasoning_content"), "the thoughts are apart from the answer")
    status, answer = ask("/v1/chat/completions", {"messages": [{"role": "user", "content": "How is the weather in Paris? Use the tool."}], "tools": TOOLS, "temperature": 0, "max_tokens": 1500})
    calls = answer["choices"][0]["message"].get("tool_calls") if status == 200 else None
    say(bool(calls) and "Paris" in calls[0]["function"]["arguments"], f"a tool is called: {calls}")
    if eyes:
        import check_seeing
        for detail in ("high", "low"):
            status, answer = ask("/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": check_seeing.url(check_seeing.SHAPES), "detail": detail}}, {"type": "text", "text": "What shapes and colors are here?"}]}], "temperature": 0, "max_tokens": 1500})
            say(status == 200 and all(word in answer["choices"][0]["message"]["content"].lower() for word in ("red", "blue")), f"a picture with detail {detail}: {answer.get('usage', answer)}")
finally: stop(server)

with tempfile.NamedTemporaryFile("w", suffix=".jinja") as own:
    own.write("{{ bos_token }}{% for m in messages %}{{ m.role }}: {{ m.content }}{{ own_token|default('') }}{{ word|default('') }}" + mark + "\n{% endfor %}{% if refuse %}{{ raise_exception('not like that') }}{% endif %}")
    own.flush()
    server = start(own.name)
    try:
        talk = [{"role": "user", "content": "A" + mark}]
        count = lambda text, special: len(ask("/tokenize", {"content": text, "parse_special": special})[1]["tokens"])
        status, answer = ask("/apply-template", {"messages": talk, "chat_template_kwargs": {"word": mark, "own_token": "XYZ"}})
        say(status == 200 and answer["prompt"] == f"{token('bos')}user: A{mark}{mark}{mark}\n", f"an own template with an own variable, and none that would count as the model's: {answer}")
        status, answer = ask("/v1/chat/completions", {"messages": talk, "max_tokens": 1})
        wanted = count(f"user: A{mark}", False) + 1 + count("\n", False) + bool(token("bos"))
        say(status == 200 and answer["usage"]["prompt_tokens"] == wanted, f"a mark in a message stays plain text: {answer.get('usage', answer)}, wanted {wanted}")
        status, answer = ask("/apply-template", {"messages": talk, "chat_template_kwargs": {"refuse": True}})
        say(status == 400 and "not like that" in str(answer), f"the template refuses: {answer}")
    finally: stop(server)
print(f"{bad} FAILED" if bad else "all ok")
sys.exit(bool(bad))
