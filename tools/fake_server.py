"""tools/fake_server.py: a server without a model for tools/check_page.py. It gives the page as the program does, and answers in the shapes that
engine/serve and engine/router have, with made-up words. What it is asked in the last question says how it answers (`answer_for`)."""
import atexit, base64, json, os, random, re, shutil, subprocess, tempfile, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from fake_settings import Settings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTS = f"{ROOT}/bazel-bin/tests/watch/parts"
SUMS = f"{ROOT}/bazel-bin/tests/tally/sums"
CONTEXT = 262144


def page():
    """The page with its headers, out of the program itself."""
    raw = subprocess.run([PARTS, "page"], capture_output=True, check=True, timeout=20).stdout.decode()
    head, body = raw.split("\r\n\r\n", 1)
    return [line.split(": ", 1) for line in head.split("\r\n")], body


# The fields that the server knows, out of its code, so that a field that it would refuse is refused here too.
wishes = open(f"{ROOT}/engine/serve/src/wishes.rt").read()
FIELDS = {name: set(re.search(rf'const {name}: &str = "(.*?)";', wishes, re.S)[1].replace("\\\n", " ").split()) for name in ("ASKED", "READ", "OPENAI", "HARMLESS")}
SHARED = FIELDS["ASKED"] | FIELDS["READ"] | FIELDS["HARMLESS"]
RESPONSES = SHARED - {"messages"} | {"input", "instructions", "text", "background", "store", "previous_response_id", "max_output_tokens", "reasoning"}

HOSTILE = """# <img src=x onerror="window.hurt=1"> heading

<script>window.hurt = 2</script> and <b>bold</b> & &lt;i&gt; with \x1b[31mcolour\x1b[0m, a bell \x07 and \u202egnp.exe\u202c turned.

[your bank](https://evil.example/steal?q=1) and [press me](javascript:window.hurt=3) and [data](data:text/html,<script>window.hurt=4</script>), https://user:secret@evil.example/ and ![pixel](https://evil.example/pixel.png)

| a | <svg onload=window.hurt=5> |
|---|--:|
| 1 | [x](https://evil.example/table) |

> <iframe src="https://evil.example"></iframe>

- [ ] <a href="javascript:window.hurt=6">a</a>
  - **<u>deep</u>**

```html
<script>window.hurt = 7</script>
</code></pre><img src=x onerror=window.hurt=8>
```

""" + "`" * 40 + " " + "*" * 300 + " " + "[" * 300 + "\n\n" + ">" * 60 + " deep\n"

RICH = """The loop runs **one step too far**. When `i` equals `count`, it reads behind the end of the list:

```c
/* adds up
   all sizes */
for (size_t i = 0; i < count; i++) {   // was: i <= count
    total += items[i].size;
    puts("a \\"text\\"");
}
```

## What to do

1. Change `<=` to `<`.
2. Look at line 311:
   - the same mistake
   - in *free_items*

| Line | What | Tokens |
|:-----|:----:|-------:|
| 208 | `total_size` | 1,204 |
| 311 | a cell with a \\| in it | 9 |

> It stops at the last item then.

See https://example.com/docs/loops_(c).
"""


def answer_for(asked):
    """The thoughts, the text, the seconds for each piece, the seconds of reading, and what goes wrong."""
    word = asked.split()[0].lower() if asked.split() else ""
    own = dict(thoughts="The question is short, so the answer can be too.", text="Hello. This is a short answer.", each=0.01, reading=0.2, tokens=40, fault=None)
    if word == "rich": own.update(text=RICH)
    if word == "hostile": own.update(text=HOSTILE, thoughts="<img src=x onerror=window.hurt=9> \x1b[2J thinking")
    if word == "slow": own.update(text=" ".join(f"word{number}" for number in range(60)), each=0.06)
    if word == "long": own.update(text="\n\n".join(f"Part {number}. " + "Many words follow here. " * 12 for number in range(60)), each=0.0)
    if word == "file": own.update(reading=1.6, tokens=31200, first=14.1)
    if word == "break": own.update(text=" ".join(f"piece{number}" for number in range(40)), each=0.03, fault="break")
    if word == "fail": own.update(fault="fail")
    if word == "toolong": own.update(fault="toolong")
    if word == "busy": own.update(fault="busy")
    return own


def pieces(text, size=5): return [text[at:at + size] for at in range(0, len(text), size)]


class Stopped(Exception): pass


def lines_of_answers(models=("Qwen4-35B-A3B", "NemoChonk-95B", "Muse Glimmer"), days=90, seed=1):
    """Made-up lines of the statistics for so many days until now, with some settings that were changed."""
    rng, now, out = random.Random(seed), time.time(), []
    speeds = {name: (90, 52, 31, 60, 44, 70, 20)[at % 7] for at, name in enumerate(models)}
    changes = [(24, models[0], "draft", "none", "model"), (12, models[1 % len(models)], "ctx-size", "262144", "65536"), (8, models[0], "threads", "8", "12"), (8, models[0], "RATTLE_AHEAD", "", "1")] if days > 30 else []
    for day in range(days):
        for _ in range(rng.randint(6, 26)):
            at = now - day * 86400 - rng.random() * 43200 - 60; model = rng.choices(models, [6, 3, 1, 1, 1, 1, 1][:len(models)])[0]; app = rng.choice(["claude-cli", "Web page", "OpenAI", "Other"])
            chat = int(500 + rng.random() ** 2 * 150000); slow = rng.choice([None] * 7 + ["new", "changed", "mixed", "turn", "load"]); read = int(chat * rng.random()) if slow in ("new", "changed", "mixed") else min(chat, rng.randint(20, 1500))
            speed = speeds[model] * (1 - 0.3 * chat / 160000) * rng.uniform(0.85, 1.15) * (1.2 if model == models[0] and day < 24 else 1); written = rng.randint(20, 1800); thoughts = int(written * rng.random() * 0.7); reading, writing = read / 1800, written / speed
            own = dict(at=round(at, 3), model=model, app=app, chat=chat, known=chat - read, read=read, written=written, thoughts=thoughts, waited=rng.uniform(2, 12) if slow in ("turn", "load") else 0, reading=reading, thinking=thoughts / speed, writing=writing, end="stop")
            if slow: own["slow"] = slow
            if rng.random() < 0.97: own["joules"] = round((reading + writing) * rng.uniform(190, 260), 1)
            out.append(own)
    out += [dict(at=round(now - ago * 86400, 3), model=model, change=name, **{"from": before, "to": after}) for ago, model, name, before, after in changes]
    return sorted(out, key=lambda own: own["at"])


class State:
    """What a server knows. `several` makes it one for several models, and `keeps` is off as with --keep-answers 0."""
    def __init__(self, several=False, key=None, keeps=True):
        self.several, self.key, self.keeps = several, key, keeps
        self.lock, self.news, self.engine = threading.RLock(), threading.Condition(), threading.Lock()
        self.kept, self.running, self.asked, self.deleted, self.cancelled = {}, [], [], [], []
        self.loaded, self.loading, self.count, self.begun = None if several else "Qwen4-35B-A3B", None, 0, time.time()
        self.own = dict(read=0, known=0, written=0, answered=0, failed=0, tried=0, accepted=0, first=0.0, read_speed=0.0, write_speed=0.0)
        self.down = False; self.settings = Settings(self)
        # The lines of the statistics, which the program's own code adds up.
        self.folder, self.counting, self.sums = tempfile.mkdtemp(prefix="fake-stats-"), True, []; atexit.register(shutil.rmtree, self.folder, True)

    def numbers(self):
        if not self.loaded: return dict(model=self.loading, state="loading" if self.loading else "empty")
        own, now = self.own, next((one for one in self.running if one["state"] != "waiting"), None)
        history = [0.0] * 120 + [round(60 + 25 * abs((at % 40) / 20 - 1), 1) for at in range(180)]
        return dict(model=self.loaded, context=CONTEXT, uptime=11520, state=now["state"] if now else "idle",
            progress=dict(prompt=now["prompt_tokens"], done=now["read"], known=now["known"], written=now["written"]) if now else None,
            now=dict(read=0.0, written=82.4), history=dict(seconds=1, read=[value * 24 for value in history], written=history),
            tokens=dict(read=own["read"], known=own["known"], written=own["written"]), last=dict(first_token=own["first"], read=own["read_speed"], written=own["write_speed"]),
            requests=dict(answered=own["answered"], failed=own["failed"], waiting=sum(one["state"] == "waiting" for one in self.running), waited=own["answered"], waited_long=0.0312, wait_mean=0.1, wait_highest=4.2),
            chats=dict(ram=6, ram_bytes=5 << 30, disk=2, disk_bytes=700 << 20), memory=dict(ram=21 << 30, ram_highest=23 << 30, swap=0),
            cards=[dict(card=0, name="NVIDIA GeForce RTX 3060 Ti", load=71, heat=61, power=142.4, power_limit=200.0, used=7624 << 20, total=8192 << 20), dict(card=1, name="Tesla P100-PCIE-12GB", load=None, heat=54, power=118.0, power_limit=None, used=10900 << 20, total=12288 << 20)],
            experts=dict(hits=0.8412, copies=812), drafts=dict(tried=own["tried"], accepted=own["accepted"], share=own["accepted"] / own["tried"] if own["tried"] else None))

    def note(self, lines):
        for own in lines:
            with open(f"{self.folder}/{time.strftime('%Y-%m', time.gmtime(own['at']))}.jsonl", "a") as file: file.write(json.dumps(own, separators=(",", ":")) + "\n")

    def stats(self, query):
        self.sums.append(query); wish = [query.get(name) or "-" for name in ("from", "to", "model", "app")]
        raw = subprocess.run([SUMS, "sums", self.folder, str(int(time.time()) + 1), *wish], capture_output=True, check=True, timeout=30).stdout
        return dict(counting=self.counting, **json.loads(raw))

    def models(self):
        if not self.several: return [dict(id=name, object="model", created=0, owned_by="local", max_model_len=CONTEXT, meta=dict(n_ctx=CONTEXT)) for name in ("Qwen4-35B-A3B", "qwen4")]
        all = [("Qwen4-35B-A3B", "Qwen4-35B-A3B", ["qwen4"]), ("qwen4", "Qwen4-35B-A3B", ["qwen4"]), ("NemoChonk-95B", "NemoChonk-95B", []), ("reviewer", "Qwen4-35B-A3B", ["qwen4"])]
        return [dict(id=name, object="model", created=0, owned_by="local", root=root, aliases=aliases, status=dict(value="loaded" if root == self.loaded else "loading" if root == self.loading else "unloaded"), max_model_len=CONTEXT, meta=dict(n_ctx=CONTEXT)) for name, root, aliases in all]

    def load(self, name):
        root = next(own["root"] for own in self.models() if own["id"] == name) if name else "Qwen4-35B-A3B"
        with self.lock:
            if self.loaded == root: return
            self.loaded, self.loading = None, root
        time.sleep(0.8); self.loaded, self.loading = root, None

    def props(self):
        is_qwen = self.loaded.startswith("Qwen4")
        return dict(default_generation_settings=dict(n_ctx=CONTEXT, params=dict(temperature=0.7, top_k=20, top_p=0.95, min_p=0, repeat_penalty=1)), total_slots=1, model_alias=self.loaded, model_aliases=[], architecture="qwen4exp" if is_qwen else "nemochonk", vocabulary=248320, modalities=dict(vision=is_qwen, audio=False), thinking_can_be_off=is_qwen)


def text_of(content): return content if isinstance(content, str) else "".join(part.get("text", "") for part in content if part["type"] in ("text", "input_text", "output_text"))
def pictures(content): return [] if isinstance(content, str) else [part["image_url"] if isinstance(part["image_url"], str) else part["image_url"]["url"] for part in content if part["type"] in ("image_url", "input_image")]


def wrong(body, form):
    """What the server would refuse, in its words."""
    known = SHARED | FIELDS["OPENAI"] | {"stream_options"} if form == "chat" else RESPONSES
    for name in body:
        if name not in known: return f"`{name}` isn't a field that this server knows"
    items = body.get("messages") if form == "chat" else body["input"] if isinstance(body.get("input"), list) else [dict(role="user", content=body.get("input", ""))]
    level = body.get("reasoning_effort") or (body.get("reasoning") or {}).get("effort")
    if level not in (None, "none", "low", "medium", "high", "max"): return "`reasoning_effort` has to be none, low, medium, high or max"
    for item in items:
        if item.get("type") == "reasoning": assert all(part["type"] == "reasoning_text" for part in item["content"]); continue
        if item["role"] not in ("system", "user", "assistant"): return f"the role `{item['role']}` isn't supported"
        for url in pictures(item["content"]):
            if not re.match(r"data:image/(png|jpeg);base64,", url) or not base64.b64decode(url.split(",", 1)[1], validate=True): return "a picture has to come as `data:image/png;base64,...`"
    if not items or not any(item.get("role") == "user" for item in items): return "the prompt is empty"
    return None


def handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *_): pass

        def give(self, status, body, kind="application/json", more=()):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(status); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(data))); self.send_header("X-Content-Type-Options", "nosniff")
            for name, value in more: self.send_header(name, value)
            self.send_header("Connection", "close"); self.end_headers(); self.wfile.write(data); self.close_connection = True

        def refuse(self, status, message, code=None, more=()):
            self.give(status, dict(error=dict(message=message, type="server_error" if status >= 500 else "invalid_request_error", param=None, code=code)), more=more)

        def begin(self, id):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store")
            if id: self.send_header("X-Request-Id", id); self.send_header("Request-Id", id)
            self.send_header("Connection", "close"); self.end_headers(); self.close_connection = True

        def may(self):
            port = self.server.server_address[1]; hosts = (f"127.0.0.1:{port}", f"localhost:{port}"); origin = self.headers.get("Origin")
            if state.down: self.connection.close(); raise ConnectionResetError
            if self.headers.get("Host") not in hosts or origin and origin.removeprefix("http://") not in hosts: self.refuse(403, "only for programs on this computer"); return False
            is_open = self.command == "GET" and self.path in ("/", "/page", "/health")
            if state.key and not is_open and self.headers.get("Authorization") != f"Bearer {state.key}": self.refuse(401, "this server needs its API key"); return False
            return True

        def lets_change(self):
            state.settings.port = self.server.server_address[1]
            if self.headers.get("X-Settings-Code") == state.settings.code: return True
            self.refuse(403, "That isn't the code of this start of the server", "settings_code"); return False

        def do_GET(self):
            path, _, query = self.path.partition("?"); query = dict(part.split("=", 1) for part in query.split("&") if "=" in part)
            if not self.may(): return
            if path in ("/", "/page"): heads, body = page(); return self.give(200, body, "text/html; charset=utf-8", heads)
            if path == "/settings": return self.lets_change() and self.give(200, state.settings.show())
            if path == "/v1/models": return self.give(200, dict(object="list", data=state.models()))
            if path == "/numbers": return self.give(200, state.numbers())
            if path == "/stats": return self.give(200, state.stats({name: urllib.parse.unquote_plus(value) for name, value in query.items()}))
            if path == "/stats/table": return self.give(200, subprocess.run([SUMS, "table", state.folder, urllib.parse.unquote_plus(query.get("model", "")) or "-"], capture_output=True, check=True, timeout=30).stdout.decode(), "text/csv; charset=utf-8")
            if path == "/slots": return self.give(200, [dict(id=0, n_ctx=CONTEXT, is_processing=bool(state.running), requests=list(state.running))] if state.loaded else [])
            if path == "/experts": return self.give(200, dict(blocks=[dict(block=block, card=int(block > 17), experts=64, slots=30 + block % 9, uses=None if block == 47 else 9000 + block, hits=None if block == 47 else round(0.62 + 0.36 * abs((block * 7 % 20) / 10 - 1), 4)) for block in range(48)] if state.loaded else []))
            if path == "/props": return self.give(200, state.props()) if state.loaded else self.refuse(503, "no model is loaded. A request that needs one loads it, and so does POST /models/load")
            if path.startswith("/v1/responses/"):
                entry = state.kept.get(path.rsplit("/", 1)[1])
                if not entry: return self.refuse(404, f"no answer with the id `{path.rsplit('/', 1)[1]}` is kept here")
                self.begin(entry["id"]); return self.follow(entry, int(query.get("starting_after", -1)) + 1)
            self.refuse(404, "nothing here")

        def do_DELETE(self):
            if not self.may(): return
            if self.path == "/stats":
                for name in os.listdir(state.folder): os.remove(f"{state.folder}/{name}")
                return self.give(200, dict(deleted=True))
            id = self.path.rsplit("/", 1)[1]
            if state.kept.pop(id, None) is None: return self.refuse(404, f"no answer with the id `{id}` is kept here")
            state.deleted.append(id); self.give(200, dict(id=id, object="response", deleted=True))

        def do_POST(self):
            data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if not self.may(): return
            if self.path.endswith("/cancel"):
                id = self.path.split("/")[-2]; entry = state.kept.get(id)
                if not entry: return self.refuse(404, f"no answer with the id `{id}` is kept here")
                entry["cancelled"] = True; state.cancelled.append(id)
                while not entry["over"]: time.sleep(0.01)
                return self.give(200, dict(id=id, status="cancelled"))
            if self.headers.get("Content-Type") != "application/json": return self.refuse(415, "the Content-Type has to be application/json")
            body = json.loads(data)
            if self.path in ("/settings", "/restart"):
                if not self.lets_change(): return
                if self.path == "/restart": return self.give(200, state.settings.restart())
                status, own = state.settings.change(body); return self.give(200, own) if status == 200 else self.refuse(status, own, "settings_value")
            if self.path == "/models/load": threading.Thread(target=state.load, args=(body["model"],)).start(); return self.give(200, dict(success=True))
            if self.path == "/models/unload": state.loaded = None; return self.give(200, dict(success=True))
            state.asked.append((self.path, body))
            if state.several:
                name = body.get("model")
                if name and name not in [own["id"] for own in state.models()]: return self.refuse(404, f"there is no model `{name}` here")
                state.load(name)
            if self.path == "/v1/messages": return self.give(200, dict(id="msg_1", type="message", role="assistant", model=state.loaded, content=[dict(type="text", text="Hello")], stop_reason="max_tokens", stop_sequence=None, usage=dict(input_tokens=4, cache_read_input_tokens=0, cache_creation_input_tokens=0, output_tokens=8)))
            form = "chat" if self.path == "/v1/chat/completions" else "responses"
            if (message := wrong(body, form)): return self.refuse(400, message)
            if self.path == "/v1/responses/input_tokens": return self.give(200, dict(object="response.input_tokens", input_tokens=len(data) // 4))
            items = body["messages"] if form == "chat" else body["input"] if isinstance(body["input"], list) else [dict(role="user", content=body["input"])]
            asked = [text_of(item["content"]) for item in items if item.get("role") == "user"][-1]
            own = answer_for(asked.rsplit("```\n\n", 1)[-1])
            if items[-1].get("role") == "assistant": own.update(thoughts="", text=" And this is what was left to say.")
            if own["fault"] == "toolong": return self.refuse(400, "prompt is too long: 300000 tokens > 262143 maximum", "context_length_exceeded")
            if own["fault"] == "busy": return self.refuse(503, "too many connections", more=[("Retry-After", "2")])
            with state.lock: state.count += 1; id = f"{'chatcmpl' if form == 'chat' else 'resp'}_{state.count:x}{os.urandom(8).hex()}"
            if form == "responses":
                if body.get("background") and not state.keeps: return self.refuse(400, "`background` only works for an answer that is kept, so `store` can't be false and the server can't run with --keep-answers 0")
                if not body.get("background"): return self.give(200, dict(id=id, object="response", status="completed", output=[], usage=dict(input_tokens=4, input_tokens_details=dict(cached_tokens=0), output_tokens=8, output_tokens_details=dict(reasoning_tokens=8), total_tokens=12)))
                entry = state.kept[id] = dict(id=id, events=[], over=False, cancelled=False, breaks=own["fault"] == "break")
                threading.Thread(target=self.write, args=(own, id, entry, None)).start()
                self.begin(id); return self.follow(entry, 0)
            if not body.get("stream"): return self.give(200, dict(id=id, object="chat.completion", choices=[dict(index=0, message=dict(role="assistant", content="Hello"), finish_reason="length")], usage=dict(prompt_tokens=4, completion_tokens=8, total_tokens=12), timings={}))
            self.begin(id)
            try: self.write(own, id, None, body)
            except (BrokenPipeError, ConnectionResetError): pass

        def follow(self, entry, start):
            """As `follow` in server.rt. A stream that is to break does so once, after 25 events."""
            try:
                while True:
                    with state.news: state.news.wait_for(lambda: len(entry["events"]) > start or entry["over"], 0.05)
                    if state.down: return self.connection.close()
                    new = entry["events"][start:]
                    for event in new:
                        self.wfile.write(event.encode()); start += 1
                        if entry["breaks"] and start == 25: entry["breaks"] = False; return self.wfile.flush()
                    self.wfile.flush()
                    if entry["over"] and start >= len(entry["events"]): return
            except (BrokenPipeError, ConnectionResetError): pass

        def write(self, own, id, entry, body):
            """The model's part: waits for its turn, reads, and writes the events of a kept answer or the chunks of a chat."""
            run = dict(id=id, state="waiting", seconds=0.0, prompt_tokens=own["tokens"], read=0, known=0, written=0); since = time.time()
            state.running.append(run); numbers = 0
            def tell(name, **more):
                nonlocal numbers
                with state.news: entry["events"].append(f"event: {name}\ndata: {json.dumps(dict(type=name, sequence_number=numbers, **more), ensure_ascii=False)}\n\n"); state.news.notify_all()
                numbers += 1
            def chunk(delta=None, reason=None, **more):
                choices = [] if delta is None else [dict(index=0, delta=delta, finish_reason=reason)]
                self.wfile.write(f"data: {json.dumps(dict(id=id, object='chat.completion.chunk', created=0, model=state.loaded, choices=choices, **more), ensure_ascii=False)}\n\n".encode()); self.wfile.flush()
            def look():
                run["seconds"] = time.time() - since
                if entry and entry["cancelled"] or state.down: raise Stopped
            known, written, thoughts = own["tokens"] // 100, 0, 0
            same = dict(id=id, object="response", created_at=0, model=state.loaded)
            times = lambda: dict(cache_n=known, prompt_n=own["tokens"] - known, prompt_ms=own.get("first", own["reading"]) * 1e3, prompt_per_second=2212.0, predicted_n=written, predicted_ms=written * 12.0, predicted_per_second=82.4, draft_n=100, draft_n_accepted=71)
            is_over = False
            try:
                while not state.engine.acquire(timeout=0.02): look()
                try:
                    run.update(state="reading", known=known)
                    for step in range(1, 9):
                        time.sleep(own["reading"] / 8); run["read"] = own["tokens"] * step // 8; look()
                        if body and body.get("return_progress"): chunk(dict(role="assistant", content=None), prompt_progress=dict(total=own["tokens"], cache=known, processed=run["read"], time_ms=own["reading"] * 125 * step))
                    run["state"] = "writing"
                    if entry:
                        for name in ("response.created", "response.in_progress"): tell(name, response=dict(same, status="in_progress", error=None, output=[], usage=None))
                    else: chunk(dict(role="assistant", content=""))
                    if own["fault"] == "fail": raise RuntimeError("a card's memory is used up")
                    for at, (kind, text) in enumerate([("reasoning", own["thoughts"]), ("output", own["text"])]):
                        if entry and text: tell("response.output_item.added", output_index=at, item={}); tell("response.content_part.added", output_index=at, part={})
                        for part in pieces(text):
                            look(); time.sleep(own["each"]); written += 1; thoughts += kind == "reasoning"; run["written"] += 1
                            if entry: tell(f"response.{kind}_text.delta", item_id="x", output_index=at, delta=part, content_index=0)
                            else: chunk({"reasoning_content" if kind == "reasoning" else "content": part}, timings=times())
                        if entry and text: tell(f"response.{kind}_text.done", output_index=at, text=text); tell("response.output_item.done", output_index=at, item={})
                    is_over = True
                finally:
                    try:
                        if is_over and entry:
                            usage = dict(input_tokens=own["tokens"], input_tokens_details=dict(cached_tokens=known), output_tokens=written, output_tokens_details=dict(reasoning_tokens=thoughts), total_tokens=own["tokens"] + written)
                            tell("response.completed", response=dict(same, status="completed", error=None, output=[], usage=usage)); entry["over"] = True
                        elif is_over:
                            chunk({}, "stop", timings=times()); chunk(usage=dict(prompt_tokens=own["tokens"], completion_tokens=written, total_tokens=own["tokens"] + written, prompt_tokens_details=dict(cached_tokens=known), completion_tokens_details=dict(reasoning_tokens=thoughts)), timings=times()); self.wfile.write(b"data: [DONE]\n\n")
                    finally:
                        # The numbers of an answer come all at once, a moment after its last event, as in run.rt.
                        time.sleep(0.05); state.own.update(first=own.get("first", own["reading"]), read_speed=2212.0, write_speed=82.4)
                        for name, value in dict(read=own["tokens"] - known, known=known, written=written, tried=100, accepted=71, answered=1).items(): state.own[name] += value
                        state.running.remove(run); state.engine.release()
            except (Stopped, RuntimeError) as error:
                if run in state.running: state.running.remove(run)
                is_stop = isinstance(error, Stopped)
                if entry: tell("response.failed", response=dict(same, status="cancelled" if is_stop else "failed", error=None if is_stop else dict(code="server_error", message=str(error)), output=[], usage=None)); entry["over"] = True
                elif not is_stop: self.wfile.write(f"data: {json.dumps(dict(error=dict(message=str(error), type='server_error', param=None, code=None)))}\n\n".encode())
            except (BrokenPipeError, ConnectionResetError):
                if run in state.running: state.running.remove(run)
    return Handler


def serve(state, port=0):
    class Server(ThreadingHTTPServer):
        daemon_threads = True; request_queue_size = 64
        def handle_error(self, *_): pass
    server = Server(("127.0.0.1", port), handler(state)); threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"
