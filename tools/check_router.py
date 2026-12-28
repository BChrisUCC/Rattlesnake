#!/usr/bin/env python3
"""tools/check_router.py: checks the server for several models with programs that only act as models, so it needs no model and no card.
Build //tests/router/... first. The settings files are checked by a program of their own, which runs here too."""
import http.client, json, os, re, signal, socket, subprocess, sys, tempfile, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = f"{ROOT}/bazel-bin/tests/router"

# Acts as a model: it takes the flags of the real program, answers with what it got, and writes down what happens to it. The file name of the
# model says how it starts. It isn't there, since nobody reads it.
FAKE = r'''#!/usr/bin/python3 -IS
import json, os, socket, sys, threading, time
args = sys.argv[1:]
names = [args[i + 1] for i, word in enumerate(args) if word == "--alias"]
path, key, home = args[args.index("-m") + 1], os.environ["RATTLENODE_API_KEY"], os.path.dirname(os.path.abspath(__file__))
lock, running, health = threading.Lock(), [0], [""]
def note(*what):
    with open(home + "/log", "a") as log: log.write(json.dumps([time.monotonic(), names[0], os.getpid(), *what]) + "\n")
def say(text): os.write(2, (text + "\n").encode())
note("start", args)
if "broken" in path:
    say("reading the file"); say("no such tensor"); note("end"); sys.exit(3)
if "slow" in path: time.sleep(0.6)
if "endless" in path:
    sys.stdin.buffer.read(); note("end"); os._exit(0)
def answer(own):
    data = b""
    while b"\r\n\r\n" not in data: data += own.recv(65536)
    head, body = data.split(b"\r\n\r\n", 1)
    first, *lines = head.decode().split("\r\n")
    heads = {line.split(":", 1)[0].lower(): line.split(":", 1)[1].strip() for line in lines}
    if first.startswith("GET /health "):
        note("health", heads.get("host") == "127.0.0.1:%d" % port)
        text = json.dumps({"error": {"message": health[0]}} if health[0] else {"status": "ok"}).encode()
        own.sendall(b"HTTP/1.1 %s\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % (b"503 Service Unavailable" if health[0] else b"200 OK", len(text)) + text)
        return
    while len(body) < int(heads.get("content-length", 0)): body += own.recv(1 << 20)
    asked = json.loads(body) if body else {}
    health[0] = asked.get("health", health[0])
    tag = asked.get("tag", first)
    note("begin", tag)
    right = heads.get("authorization") == "Bearer " + key and heads.get("host") == "127.0.0.1:%d" % port and "x-api-key" not in heads and "origin" not in heads
    time.sleep(asked.get("wait", 0))
    if asked.get("crash") == "before": os._exit(9)
    count = asked.get("events", 0)
    if count:
        own.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
        try:
            for number in range(count):
                own.sendall(b"data: %d\n\n" % number)
                time.sleep(0.05)
                if asked.get("crash") == "within" and number == 2: os._exit(9)
        except OSError: note("left", tag); return
    else:
        if len(body) > 100000: asked = {"length": len(body)}
        text = json.dumps({"by": names[0], "pid": os.getpid(), "right": right, "first": first, "heads": heads, "got": asked}).encode()
        own.sendall(b"HTTP/1.1 200 OK\r\nX-Own: yes\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(text) + text)
    note("done", tag)
def one(own):
    with own:
        try: answer(own)
        finally:
            with lock: running[0] -= 1
def end():
    while sys.stdin.buffer.read(1): pass
    while running[0]: time.sleep(0.01)
    try: note("end")
    finally: os._exit(0)
server = socket.create_server(("127.0.0.1", 0)); port = server.getsockname()[1]
threading.Thread(target=end, daemon=True).start()
say("listening on http://127.0.0.1:%d" % port)
while True:
    own, _ = server.accept()
    with lock: running[0] += 1
    threading.Thread(target=one, args=(own,), daemon=True).start()
'''

SETTINGS = """# for all
ctx-size = 4096
[a]
model = /none/a.gguf
alias = first, 1st
[b]
model = /none/b.gguf
ctx-size = 8192
[warm]
base = b
temperature = 1.2
stop = ["x"]
[broken]
model = /none/broken.gguf
[slow]
model = /none/slow.gguf
[endless]
model = /none/endless.gguf
"""

done = 0


def check(is_right, what):
    global done
    if not is_right: raise SystemExit(f"WRONG: {what}")
    done += 1


def until(what, test, seconds=5):
    end = time.monotonic() + seconds
    while not test():
        if time.monotonic() > end: raise SystemExit(f"WRONG: {what} not within {seconds} s")
        time.sleep(0.01)
    check(True, what)


class Router:
    """The router with the fake program, in a folder of its own."""

    def __init__(self, home, idle="", key="", settings=SETTINGS, asks="10000", origin=""):
        self.home = tempfile.mkdtemp(dir=home)
        with open(f"{self.home}/model", "w") as file: file.write(FAKE)
        os.chmod(f"{self.home}/model", 0o700)
        with open(f"{self.home}/settings", "w") as file: file.write(settings)
        self.errors = []
        self.own = subprocess.Popen([f"{BIN}/trial", f"{self.home}/model", f"{self.home}/settings", "0", idle or "0", key, origin], stdin=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=dict(os.environ, RATTLE_ASKS=asks))
        self.port = int(self.own.stderr.readline().rsplit(":", 1)[1])
        threading.Thread(target=lambda: self.errors.extend(self.own.stderr), daemon=True).start()

    def ask(self, method, path, body=None, heads={}, seconds=10):
        """The status, the headers and the JSON of an answer."""
        line = http.client.HTTPConnection("127.0.0.1", self.port, timeout=seconds)
        text = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
        line.request(method, path, text, {"Content-Type": "application/json", **heads})
        answer = line.getresponse()
        text = answer.read()
        line.close()
        return answer.status, dict(answer.getheaders()), json.loads(text) if text else None

    def chat(self, model=None, path="/v1/chat/completions", **more): return self.ask("POST", path, {**({"model": model} if model else {}), **more})

    def later(self, *args, **more):
        """Asks in a thread. The list gets the answer."""
        out = []
        thread = threading.Thread(target=lambda: out.append(self.chat(*args, **more)))
        thread.start()
        return thread, out

    def raw(self, body, path="/v1/chat/completions"):
        """A connection that has sent a request."""
        line, text = socket.create_connection(("127.0.0.1", self.port), timeout=5), json.dumps(body)
        line.sendall(f"POST {path} HTTP/1.1\r\nHost: localhost:{self.port}\r\nContent-Type: application/json\r\nContent-Length: {len(text)}\r\n\r\n{text}".encode())
        return line

    def log(self, *kinds):
        if not os.path.exists(f"{self.home}/log"): return []
        with open(f"{self.home}/log") as log: return [own for own in map(json.loads, log.read().splitlines()) if own[3] in kinds]

    def states(self): return {own["id"]: own["status"] for own in self.ask("GET", "/v1/models")[2]["data"]}

    def living(self):
        """The programs of models that aren't quite gone, also as those of nobody."""
        return [pid for pid in {own[2] for own in self.log("start")} if os.path.exists(f"/proc/{pid}")]

    def end(self):
        self.own.stdin.close()
        check(self.own.wait(20) == 0, "the router ends once it is told to")
        check(not self.living(), "it leaves no program behind")
        starts = 0
        for own in self.log("start", "end"):
            starts += 1 if own[3] == "start" else -1
            check(starts <= 1, "never two models at once")


def check_plain(home):
    own = Router(home)
    check(own.ask("GET", "/health")[2] == {"status": "ok"}, "/health")
    check(own.ask("GET", "/slots")[2] == [] and own.ask("GET", "/metrics")[0] == 200 and own.ask("GET", "/metrics")[2] is None, "/slots and /metrics without a model")
    status, _, answer = own.ask("GET", "/props")
    check(status == 503 and "no model is loaded" in answer["error"]["message"], "/props without a model")
    check(not own.log("start"), "nothing is loaded before a request needs it")
    # Changing, and what the program gets.
    status, heads, answer = own.chat("first", tag="x", temperature=0.5)
    check(status == 200 and heads.get("X-Own") == "yes" and answer["by"] == "a" and answer["right"], "a request goes to the model with its name, and the answer comes back unchanged")
    check(answer["got"] == {"model": "first", "tag": "x", "temperature": 0.5}, "the request arrives unchanged")
    start = own.log("start")[0][4]
    check(start == ["--serve", "--host", "127.0.0.1", "--port", "0", "--end-with-stdin", "-m", "/none/a.gguf", "--alias", "a", "--alias", "first", "--alias", "1st", "--ctx-size", "4096"], "the program's flags")
    check(own.chat("b")[2]["by"] == "b" and own.chat()[2]["by"] == "b", "another model comes, and requests that name none go to it")
    status, _, answer = own.ask("GET", "/props?x=1", heads={"Accept": "text/x", "Origin": f"http://localhost:{own.port}", "X-Api-Key": "mine"})
    check(answer["by"] == "b" and answer["right"] and answer["first"] == "GET /props?x=1 HTTP/1.1" and answer["heads"]["accept"] == "text/x", "requests without a model go to the loaded one")
    check(own.ask("GET", "/props?model=b")[2]["by"] == "b" and own.ask("GET", "/props?x=1&model=w%61rm")[2]["by"] == "b", "/props of the loaded model by its name")
    status, _, answer = own.ask("GET", "/props?model=1st")
    check(status == 503 and "isn't loaded" in answer["error"]["message"], "/props of another model doesn't tell those of the loaded one")
    # Sets.
    got = own.chat("warm", temperature=0.1)[2]["got"]
    check(got == {"temperature": 0.1, "model": "b", "stop": ["x"]}, "a set fills in what is missing")
    check(own.chat("warm", temperature=None, stop=[])[2]["got"] == {"model": "b", "temperature": 1.2, "stop": []}, "null counts as missing, and an empty list doesn't")
    # What is refused.
    status, _, answer = own.chat("c")
    check(status == 404 and answer["error"]["type"] == "invalid_request_error" and all(name in answer["error"]["message"] for name in ("`c`", "first", "warm", "slow")), "an unknown name")
    status, _, answer = own.chat("c", path="/v1/messages")
    check(status == 404 and answer["type"] == "error" and answer["error"]["type"] == "not_found_error", "an unknown name in Anthropic's form")
    for heads in ({"Host": "evil.example"}, {"Host": f"localhost:{own.port + 1}"}, {"Origin": "https://evil.example"}, {"Origin": "null"}):
        check(own.ask("POST", "/v1/chat/completions", {"model": "a"}, heads)[0] == 403, f"{heads} is refused")
    check(own.ask("POST", "/v1/chat/completions", {"model": "a"}, {"Content-Type": "text/plain"})[0] == 415, "another Content-Type")
    check(own.ask("POST", "/v1/chat/completions", b"{")[0] == 400 and own.chat(["a"])[0] == 400, "what isn't JSON, and a model that isn't a name")
    check(own.ask("PUT", "/v1/models", {})[0] == 405 and own.ask("GET", "/models/load")[0] == 405, "wrong methods")
    check(own.chat("b", text="x" * (8 << 20))[2]["got"]["length"] > 8 << 20, "a long request passes")
    line = socket.create_connection(("127.0.0.1", own.port), timeout=5)
    line.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:{own.port}\r\nContent-Length: {65 << 20}\r\n\r\n".encode())
    check(b" 413 " in line.recv(100), "one that is too long doesn't")
    check([one[1] for one in own.log("start")] == ["a", "b"], "none of this changed the model")
    own.end()


def check_turns(home):
    own = Router(home)
    own.chat("a")
    # Two at a time.
    start = time.monotonic()
    both = [own.later("a", wait=0.4) for _ in range(2)]
    for thread, _ in both: thread.join()
    check(time.monotonic() - start < 0.75 and all(out[0][0] == 200 for _, out in both), "requests for the same model run at the same time")
    # The second needs another model, so the third can't pass it.
    threads = []
    for model, tag, wait in (("a", "one", 0.5), ("b", "two", 0), ("a", "three", 0), (None, "four", 0)):
        threads.append(own.later(model, tag=tag, wait=wait))
        time.sleep(0.08)
    # Requests about an answer don't stand in the line.
    status, _, answer = own.ask("POST", "/v1/chat/completions/control", {"id": "x"})
    check(status == 200 and answer["by"] == "a" and len(threads[0][1]) == 0, "a control request passes the line")
    for thread, _ in threads: thread.join()
    order = [one[4] for one in own.log("begin") if one[4] in ("one", "two", "three", "four")]
    check(order[:2] == ["one", "two"] and len(order) == 4, "first come, first served, and the last two at the same time")
    check([out[0][2]["by"] for _, out in threads] == ["a", "b", "a", "a"], "each by its model")
    # A client that leaves the line isn't waited for.
    count = len(own.log("start"))
    busy = own.later("a", wait=1.3)
    time.sleep(0.05)
    own.raw({"model": "b"}).close()
    time.sleep(0.05)
    check(own.chat("a", tag="behind")[0] == 200 and not busy[1] and len(own.log("start")) == count, "a client that left the line holds nobody up")
    busy[0].join()
    # A stream comes piece by piece, and ends with its client.
    line = own.raw({"model": "a", "events": 200, "tag": "stream"})
    text = b""
    while b"data: 3\n" not in text: text += line.recv(1000)
    check(b"data: 9\n" not in text, "a stream comes as it is written")
    line.close()
    until("the model is told that the client left", lambda: any(one[4] == "stream" for one in own.log("left")), 2)
    check(own.chat("a")[2]["pid"] == own.log("start")[-1][2], "the model is still there after that")
    # Ten changes.
    for number in range(10): check(own.chat("ab"[number % 2])[2]["by"] == "ab"[number % 2], "changes in a row")
    check(len(own.living()) == 1, "one program is left after ten changes")
    # At the end, the running answer is finished.
    last = own.later("b", wait=0.5)
    time.sleep(0.1)
    own.end()
    last[0].join()
    check(last[1][0][0] == 200, "the running answer is finished at the end")


def check_orders(home):
    own = Router(home, settings=SETTINGS.replace("model = /none/slow.gguf", "model = /none/slow.gguf\nload-on-start = true"))
    check(own.states()["slow"]["value"] == "loading" and own.states()["a"]["value"] == "unloaded", "the model for the start is loading")
    check(own.chat()[2]["by"] == "slow", "a request without a name waits for it")
    names = own.ask("GET", "/models")[2]["data"]
    check([one["id"] for one in names] == ["a", "first", "1st", "b", "broken", "slow", "endless", "warm"], "all names are listed")
    warm = next(one for one in names if one["id"] == "warm")
    check(warm["root"] == "b" and warm["max_model_len"] == warm["context_length"] == 8192 and warm["object"] == "model", "a set tells its model")
    check(own.ask("POST", "/models/load", {"model": "b"})[2] == {"success": True}, "a model is loaded by order")
    until("it is loaded", lambda: own.states()["b"]["value"] == "loaded")
    check(own.states()["warm"]["value"] == "loaded" and own.states()["slow"]["value"] == "unloaded", "a set has the state of its model")
    check(own.ask("POST", "/models/load", {"model": "b"})[0] == 400 and own.ask("POST", "/models/load", {})[0] == 400 and own.ask("POST", "/models/load", {"model": "c"})[0] == 404, "orders that make no sense")
    check(own.ask("POST", "/models/unload", {"model": "a"})[0] == 400 and own.ask("POST", "/models/unload", {})[2] == {"success": True}, "it is unloaded by order")
    until("it is gone", lambda: own.states()["b"]["value"] == "unloaded")
    check(not own.living() and own.ask("POST", "/models/unload", {})[0] == 400, "nothing is left to unload")
    # One that doesn't start.
    status, _, answer = own.chat("broken")
    check(status == 503 and "no such tensor" in answer["error"]["message"] and "status 3" in answer["error"]["message"], "a program that fails tells why")
    check(own.chat("broken", path="/v1/messages")[2]["error"]["type"] == "api_error", "also in Anthropic's form")
    check(own.states()["broken"] == {"value": "unloaded", "failed": True, "exit_code": 3}, "the list says so too")
    # One that never gets ready can be given up.
    stuck = own.later("endless")
    until("it is loading", lambda: own.states()["endless"]["value"] == "loading")
    until("its program runs", lambda: any(one[1] == "endless" for one in own.log("start")))
    check(own.ask("POST", "/models/unload", {"model": "endless"})[0] == 200, "a model that is loading can be unloaded")
    stuck[0].join()
    check(stuck[1][0][0] == 503 and own.chat("a")[2]["by"] == "a", "who waited for it is told, and others go on")
    own.end()


def check_crashes(home):
    own = Router(home)
    first = own.chat("a")[2]["pid"]
    status, _, answer = own.chat("a", crash="before")
    check(status == 502 and "ended before it answered" in answer["error"]["message"], "a program that dies before its answer")
    second = own.chat("a")[2]
    check(second["by"] == "a" and second["pid"] != first, "the next request starts it again")
    line, text = own.raw({"model": "a", "events": 9, "crash": "within"}), b""
    while part := line.recv(1000): text += part
    check(b"data: 2\n" in text and b"502" not in text, "one that dies within a stream just ends it")
    third = own.chat("a")[2]["pid"]
    os.kill(third, signal.SIGKILL)
    until("it is dead", lambda: not own.living())
    check(own.chat("a")[0] == 200, "one that died while nobody asked is started again")
    check(len(own.living()) == 1, "one program is left after the crashes")
    # The router dies, once with a model that is loaded and once with one that is loading.
    own.own.kill()
    own.own.wait()
    until("the program ends with the router", lambda: not own.living())
    own = Router(home)
    line = own.raw({"model": "endless"})
    until("another one is loading", lambda: own.log("start"))
    own.own.kill()
    own.own.wait()
    until("one that is loading ends too", lambda: not own.living())
    line.close()


def check_hanging(home):
    own = Router(home, asks="100")
    hangs = "a step of the model hasn't ended for 300 s"
    asked = lambda pid: [one[4] for one in own.log("health") if one[2] == pid]
    first = own.chat("a")[2]["pid"]
    until("the model's program is asked for its health", lambda: len(asked(first)) > 1)
    check(all(asked(first)), "with the Host that it takes")
    check(own.chat("a", wait=1, health="too many connections")[2]["pid"] == first, "one that is only busy isn't ended")
    own.chat("a", health="")
    count = len(asked(first))
    until("it is well again", lambda: len(asked(first)) > count + 1)
    status, _, answer = own.chat("a", wait=9, health=hangs)
    check(status == 502 and "ended before it answered" in answer["error"]["message"], "one whose step hangs is ended, and who waits is told")
    status, _, answer = own.chat("a")
    check(status == 200 and answer["pid"] != first and own.living() == [answer["pid"]], "the next request starts it again")
    check(any("a step of the model hangs" in line for line in own.errors), "the log tells it")
    # One that is loading isn't asked, and one that hangs while nobody waits comes back too.
    check(own.chat("slow")[0] == 200, "a model that loads slowly")
    slow = own.log("start")[-1][2]
    until("it is asked once it is there", lambda: len(asked(slow)) > 1)
    own.chat("slow", health=hangs)
    until("it is ended without a request", lambda: not own.living())
    check(own.chat("b")[2]["by"] == "b", "another model comes after it")
    # Its programs die without a word, so `end` can't count them.
    own.own.stdin.close()
    check(own.own.wait(20) == 0 and not own.living(), "the router ends after that as ever")


def check_watching(home):
    own = Router(home, key="secret")
    bearer = {"Authorization": "Bearer secret"}
    def page(path, heads={}):
        line = http.client.HTTPConnection("127.0.0.1", own.port, timeout=5)
        line.request("GET", path, headers=heads)
        answer = line.getresponse()
        return answer.status, answer.headers, answer.read().decode()
    for path in ("/", "/page"):
        status, heads, text = page(path)
        nonce = heads["Content-Security-Policy"].split("'nonce-")[1].split("'")[0]
        check(status == 200 and text.startswith("<!DOCTYPE html>") and text.count(f'nonce="{nonce}"') == 2 and "NONCE" not in text, "the live page opens without a key")
    check(page("/")[1]["Content-Security-Policy"] != heads["Content-Security-Policy"], "each page has its own nonce")
    check(page("/", {"Host": "evil.example"})[0] == 403 and page("/", {"Origin": "http://evil.example"})[0] == 403, "the page is only for this computer too")
    check(all(own.ask("GET", path)[0] == 401 for path in ("/numbers", "/experts", "/openapi.json")), "the numbers need the key")
    check(own.ask("GET", "/numbers", heads=bearer)[2] == {"model": None, "state": "empty"} and own.ask("GET", "/experts", heads=bearer)[2] == {"blocks": []}, "no model, no numbers")
    check("/models/load" in own.ask("GET", "/openapi.json", heads=bearer)[2]["paths"], "the description")
    check(not own.log("start"), "looking loads no model")
    check(own.ask("POST", "/v1/chat/completions", {"model": "a"}, bearer)[0] == 200 and own.ask("GET", "/numbers", heads=bearer)[2]["first"].startswith("GET /numbers "), "a loaded model tells its own numbers")
    # Connections that say nothing fill all places.
    idle = [socket.create_connection(("127.0.0.1", own.port), timeout=5) for _ in range(40)]
    time.sleep(0.2)
    texts = [line.recv(4096) for line in idle[-4:]]
    check(all(b" 503 " in text and 1 <= int(text.split(b"Retry-After: ")[1].split(b"\r")[0]) <= 600 for text in texts), "too many connections are told when to come back")
    for line in idle: line.close()
    own.end()


def check_key_and_idle(home):
    own = Router(home, idle="400", key="secret")
    bearer = {"Authorization": "Bearer secret"}
    check(own.ask("GET", "/health")[0] == 200, "/health needs no key")
    for heads in ({}, {"Authorization": "Bearer secreT"}, {"X-Api-Key": "secret2"}, {"Authorization": "secret"}):
        check(own.ask("POST", "/v1/chat/completions", {"model": "a"}, heads)[0] == 401 and own.ask("GET", "/v1/models", heads=heads)[0] == 401, f"{heads} is refused")
    check(not own.log("start"), "without a key nothing is loaded")
    for heads in (bearer, {"X-Api-Key": "secret"}):
        answer = own.ask("POST", "/v1/chat/completions", {"model": "a"}, heads)[2]
        check(answer["right"] and "secret" not in json.dumps(answer), "the program gets its own key, and not the client's")
    # A request that takes longer than the time isn't cut, and looking at the model doesn't keep it.
    check(own.ask("POST", "/v1/chat/completions", {"model": "a", "wait": 0.8}, bearer)[0] == 200 and len(own.log("start")) == 1, "a long request isn't idle time")
    until("a model that nobody uses is unloaded", lambda: own.ask("GET", "/slots", heads=bearer)[2] == [] and not own.living(), 3)
    check(own.ask("POST", "/v1/chat/completions", {"model": "a"}, bearer)[0] == 200, "it comes back with the next request")
    own.end()


def check_origins(home):
    own = Router(home)
    for heads in ({"Origin": "tauri://localhost"}, {"Origin": "http://localhost:1"}):
        for method in ("POST", "OPTIONS"):
            status, got, _ = own.ask(method, "/v1/chat/completions", {"model": "a"}, heads)
            check(status == 403 and not any(name.lower().startswith("access-control") for name in got), f"{method} from {heads} without --allow-origin")
    # The router's own page, for which nothing changes.
    status, got, _ = own.ask("OPTIONS", "/v1/models", heads={"Origin": f"http://localhost:{own.port}"})
    check(status == 405 and "Access-Control-Allow-Origin" not in got, "OPTIONS from a page of this server")
    own.end()
    own = Router(home, key="secret", origin="tauri://localhost")
    app, bearer = {"Origin": "tauri://localhost"}, {"Authorization": "Bearer secret"}
    for name in ("null", "*", "tauri://localhost/", "tauri://localhos", "Tauri://localhost", "tauri://localhost:1", "http://localhost", "http://localhost.evil.example", "tauri://localhost, http://evil.example"):
        if name == "http://localhost": continue  # It is of this computer, without a port, as before.
        status, got, _ = own.ask("POST", "/v1/chat/completions", {"model": "a"}, {**bearer, "Origin": name})
        check(status == 403 and "Access-Control-Allow-Origin" not in got, f"{name} is refused beside an allowed origin")
    check(own.ask("GET", "/v1/models", heads={**app, **bearer, "Host": "evil.example"})[0] == 403 and own.ask("OPTIONS", "/v1/models", heads={**app, "Host": "evil.example"})[0] == 403, "an allowed origin doesn't open another Host")
    status, got, _ = own.ask("OPTIONS", "/v1/chat/completions", heads={**app, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization, content-type"})
    check(status == 200 and got["Access-Control-Allow-Origin"] == "tauri://localhost" and "POST" in got["Access-Control-Allow-Methods"] and "Authorization" in got["Access-Control-Allow-Headers"], "a question before the request needs no key")
    status, got, _ = own.ask("GET", "/v1/models", heads=app)
    check(status == 401 and got["Access-Control-Allow-Origin"] == "tauri://localhost", "without the key, the app can read why it is refused")
    check(not own.log("start"), "none of this loaded a model")
    status, got, answer = own.ask("POST", "/v1/chat/completions", {"model": "a"}, {**app, **bearer})
    check(status == 200 and answer["right"] and got["Access-Control-Allow-Origin"] == "tauri://localhost" and got["Vary"] == "Origin" and got["X-Own"] == "yes", "an answer that is passed on has the headers, and the program never sees the origin")
    # What the program is told for its statistics.
    note = lambda model, heads: own.ask("POST", "/v1/chat/completions", {"model": model}, {**bearer, **heads})[2]["heads"]
    first, later = note("slow", {"User-Agent": "app/1"}), note("slow", {"Origin": f"http://127.0.0.1:{own.port}", "X-Rattlesnake-Router": "waited=99 loads"})
    check(first["user-agent"] == "app/1" and re.fullmatch(r"waited=0\.[6-9]\d\d loads|waited=[1-9]\.\d\d\d loads", first["x-rattlesnake-router"]), f"the program hears how long a request waited for its model: {first}")
    check(re.fullmatch(r"waited=0\.\d\d\d page", later["x-rattlesnake-router"]), f"and that this server's page asked, which no client can say itself: {later}")
    check("Access-Control-Allow-Origin" not in own.ask("POST", "/v1/chat/completions", {"model": "a"}, bearer)[1], "a program without an origin gets the same as ever")
    # A stream, byte for byte.
    line, text, body = socket.create_connection(("127.0.0.1", own.port), timeout=5), b"", b'{"model": "a", "events": 3}'
    line.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: tauri://localhost\r\nAuthorization: Bearer secret\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    while part := line.recv(1000): text += part
    first, rest = text.split(b"\r\n", 1)
    check(first == b"HTTP/1.1 200 OK" and rest.count(b"Access-Control-Allow-Origin: tauri://localhost\r\n") == 1 and rest.endswith(b"Connection: close\r\n\r\ndata: 0\n\ndata: 1\n\ndata: 2\n\n"), "a stream has them too, and is whole")
    own.end()


def main():
    start = time.monotonic()
    subprocess.run([f"{BIN}/settings"], check=True)
    with tempfile.TemporaryDirectory() as home:
        for part in (check_plain, check_turns, check_orders, check_crashes, check_hanging, check_watching, check_key_and_idle, check_origins): part(home)
    print(f"{done} checks of the router are right, in {time.monotonic() - start:.1f} s")


if __name__ == "__main__": main()
