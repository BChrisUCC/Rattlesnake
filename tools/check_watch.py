#!/usr/bin/env python3
"""tools/check_watch.py PROGRAM [MODEL [OPTIONS]]: starts the server and checks all that watches it: the live page, its numbers, the cards, the log, the
log of prompts, the map of experts, the waiting times and the report of a crash. Without a model, only what the program can do without one."""
import http.client, json, os, re, signal, socket, subprocess, sys, tempfile, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8098; KEY = "key-for-the-check-7431"; bad = 0
PROGRAM, MODEL, OPTIONS = sys.argv[1], (sys.argv[2:3] or [None])[0], sys.argv[3:]
LOCKED = {"Authorization": "Bearer " + KEY}


def check(name, ok, seen=""):
    global bad; bad += not ok
    print(f'{"ok    " if ok else "FAILED"} {name}' + ("" if ok else f": {str(seen)[:900]}"), flush=True)
    return ok


def raw(method, path, body=None, heads=LOCKED):
    line = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    line.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json", **heads})
    answer = line.getresponse()
    return answer.status, answer.headers, answer.read().decode()


def ask(path, body=None, heads=LOCKED):
    status, own, text = raw("GET" if body is None else "POST", path, body, heads)
    return status, json.loads(text), own


def chat(text, most=60, **more): return ask("/v1/chat/completions", dict(dict(messages=[dict(role="user", content=text)], max_tokens=most, temperature=0), **more))
def mode(path): return os.stat(path).st_mode & 0o777
def metric(text, name): return [float(line.rsplit(" ", 1)[1]) for line in text.splitlines() if line.split("{")[0].split(" ")[0] == name]


def until(test, seconds=10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if test(): return True
        time.sleep(0.05)
    return False


def smi():
    try: ran = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,power.limit,driver_version", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    except FileNotFoundError: return []
    return [line.split(", ") for line in ran.strip().splitlines()]


class Server:
    def __init__(self, *flags):
        self.log = []
        self.own = subprocess.Popen([PROGRAM, *flags, "--port", str(PORT)], stderr=subprocess.PIPE, text=True, env={**os.environ, "RATTLENODE_API_KEY": KEY})
        self.thread = threading.Thread(target=lambda: self.log.extend(iter(self.own.stderr.readline, "")), daemon=True); self.thread.start()
        while not any("listening on http://" in line for line in self.log):
            if self.own.poll() is not None: sys.exit("the server ended:\n" + "".join(self.log))
            time.sleep(0.1)

    def end(self):
        if self.own.poll() is None: self.own.terminate()
        self.own.wait(60); self.thread.join(5)
        return "".join(self.log)


def check_page():
    for path in ("/", "/page"):
        status, heads, text = raw("GET", path, heads={})
        policy = heads["Content-Security-Policy"] or ""; nonce = re.search(r"script-src 'nonce-([0-9a-f]{32})'", policy)
        check(f"{path} opens without the key", status == 200 and heads["Content-Type"].startswith("text/html") and text.startswith("<!DOCTYPE html>"), (status, text[:200]))
        check("its policy allows only its own script", nonce and text.count(f'nonce="{nonce[1]}"') == 2 and "default-src 'none'" in policy and "connect-src 'self'" in policy and "unsafe" not in policy, policy)
    outside = [own for own in re.findall(r"https?://[^\"'\s)]+", text) if own != "http://www.w3.org/2000/svg"]
    check("it names no outside address", not outside and "NONCE" not in text and KEY not in text, outside)
    check("another Host or Origin is refused before all else", all(raw("GET", path, heads=heads)[0] == 403 for path in ("/", "/numbers", "/openapi.json") for heads in ({"Host": "evil.example"}, {"Origin": "http://evil.example"}, {"Origin": "https://127.0.0.1"})))
    check("the rest needs the key", all(raw("GET", path, heads={})[0] == 401 for path in ("/numbers", "/experts", "/openapi.json", "/metrics")) and raw("GET", "/numbers", heads={"X-Api-Key": KEY})[0] == 200)
    check("only GET", raw("POST", "/", {})[0] == 405 and raw("POST", "/numbers", {})[0] == 405)
    status, doc, _ = ask("/openapi.json")
    check("the description", status == 200 and doc["openapi"].startswith("3.1") and "/v1/chat/completions" in doc["paths"], str(doc)[:200])


def check_report(folder, server, words, secrets):
    """Kills the program as a panic would, and looks at what it leaves."""
    before = set(os.listdir(folder)) if os.path.isdir(folder) else set()
    server.own.send_signal(signal.SIGILL); server.own.wait(60); server.thread.join(5)
    files = sorted(set(os.listdir(folder)) - before) if os.path.isdir(folder) else []
    if not check("a crash leaves a report", len(files) == 1 and re.fullmatch(r"rattlenode-crash-\d{8}T\d{6}Z(-\d+)?\.txt", files[0]) and server.own.returncode == -signal.SIGILL, (files, server.own.returncode, server.log[-5:])): return
    path = f"{folder}/{files[0]}"; text = open(path).read()
    check("its path is told, and only the user can read it", any(path in line for line in server.log) and mode(path) == 0o600 and mode(folder) == 0o700, server.log[-3:])
    check("what is in it", all(word in text for word in ["version: ", "flags: ", "VmRSS", "last lines of the log:", *words]), text)
    check("no key, prompt or answer is in it", not any(own in text for own in [KEY, *secrets]), text)


def without_model(home):
    refused = subprocess.run([PROGRAM, "--log-level", "loud"], capture_output=True, text=True)
    check("a level that isn't there is refused", refused.returncode != 0 and "--log-level is error, warn, info or debug" in refused.stderr, refused.stderr)
    refused = subprocess.run([PROGRAM, "-m", "x.gguf", "-p", "x", "--log-prompts", f"{home}/none"], capture_output=True, text=True)
    check("--log-prompts only goes with --serve", refused.returncode != 0 and "--log-prompts" in refused.stderr and not os.path.exists(f"{home}/none"), refused.stderr)
    for more, words in ((["--log-prompts-mib", "1"], "--log-prompts-mib needs --log-prompts"), (["--log-prompts", f"{home}/none", "--log-prompts-mib", "0"], "at least 1")):
        refused = subprocess.run([PROGRAM, "-m", "x.gguf", "--serve", *more], capture_output=True, text=True)
        check(f"refused: {words}", refused.returncode != 0 and words in refused.stderr and not os.path.exists(f"{home}/none"), refused.stderr)
    open(f"{home}/model.gguf", "w").close(); open(f"{home}/settings", "w").write(f"[a]\nmodel = {home}/model.gguf\n")
    server = Server("--models", f"{home}/settings", "--log-level", "error", "--log-file", f"{home}/router.log", "--crash-folder", f"{home}/router")
    try:
        check("the address is told at each level", "".join(server.log) == f"listening on http://127.0.0.1:{PORT}\n", server.log)
        check_page()
        check("no model is loaded", ask("/numbers")[1] == dict(model=None, state="empty") and ask("/experts")[1] == dict(blocks=[]))
        check("the log's file", re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z info  listening on http://\S+\n", open(f"{home}/router.log").read()) and mode(f"{home}/router.log") == 0o600, open(f"{home}/router.log").read())
        time.sleep(1)  # The cards' names come from a thread.
        check_report(f"{home}/router", server, ["model files: none", *(own[0] for own in smi()), *(own[3] for own in smi()[:1])], [])
    finally: server.end()


def with_model(home):
    prompts, crashes, log = f"{home}/prompts.jsonl", f"{home}/crashes", f"{home}/log"
    server = Server("-m", MODEL, "--serve", "--log-level", "debug", "--log-file", log, "--log-prompts", prompts, "--log-prompts-mib", "1", "--crash-folder", crashes, *OPTIONS)
    try:
        check("the user is warned of the log of prompts", any("warning" in line and prompts in line for line in server.log), server.log)
        check_page()
        time.sleep(1.5)
        status, own, _ = ask("/numbers")
        check("the numbers of a server at rest", status == 200 and own["state"] == "idle" and own["progress"] is None and own["tokens"]["read"] == own["tokens"]["written"] == 0 and own["context"] > 0 and own["model"], own)
        cards = smi()
        check("the cards", len(own["cards"]) == len(cards) and all(any(card["name"] == name and abs(card["total"] / 2**20 - float(total)) < 300 for card in own["cards"]) for name, total, _, _ in cards), (own["cards"], cards))
        check("their load, heat and power", all(0 <= card["load"] <= 100 and 5 < card["heat"] < 110 and 1 < card["power"] < 500 and card["power_limit"] > 50 and card["used"] > 0 for card in own["cards"]), own["cards"])

        # One answer, and a second that waits behind a long first one.
        status, one, _ = chat("Say exactly this: Rhine, Elbe, Danube. The word of today is PLUMBAGO.")
        use = one["usage"]; read = use["prompt_tokens"] - use["prompt_tokens_details"]["cached_tokens"]
        until(lambda: ask("/numbers")[1]["requests"]["answered"] == 1)
        own = ask("/numbers")[1]
        check("the tokens are counted", status == 200 and own["tokens"]["read"] == read and abs(own["tokens"]["written"] - use["completion_tokens"]) <= 1, (own["tokens"], use))
        states, first = set(), []
        long = " ".join(f"Item {k} weighs {k * 7 % 90} grams." for k in range(700))
        def begin(): first.append(chat(long + " Tell a long story about item 7.", most=400, ignore_eos=True))
        thread = threading.Thread(target=begin); thread.start()
        until(lambda: ask("/numbers")[1]["state"] != "idle")
        second = []; other = threading.Thread(target=lambda: second.append(chat("Say hello.", most=5))); other.start()
        waited, shown = 0, []
        while thread.is_alive():
            own = ask("/numbers")[1]; states.add(own["state"]); waited = max(waited, own["requests"]["waiting"]); shown.append(own["progress"]); time.sleep(0.1)
        thread.join(); other.join()
        done = [own["done"] for own in shown if own and own["prompt"] > 2000]
        check("reading and writing are told, with how far it is", {"reading", "writing"} <= states and done and max(done) > 0 and any(own and own["written"] > 100 for own in shown), (states, done[-3:]))
        check("a request that waits is told", waited == 1 and second[0][0] == 200, (waited, second))
        own = ask("/numbers")[1]; asked = own["requests"]
        check("how long it waited", asked["waited"] == 3 and asked["wait_highest"] > 1 and abs(asked["waited_long"] - 1 / 3) < 0.01 and asked["wait_mean"] > 0.3, asked)
        history = own["history"]
        check("the speeds of the last minutes", max(history["read"]) > 50 and max(history["written"]) > 1 and len(history["read"]) == len(history["written"]) <= 300 and abs(sum(history["written"]) - own["tokens"]["written"]) < 0.25 * own["tokens"]["written"] + 60, (own["now"], own["tokens"]))
        check("memory and chats", own["memory"]["ram"] > 2**28 and own["memory"]["ram_highest"] >= own["memory"]["ram"] and own["memory"]["swap"] >= 0 and own["chats"]["ram"] >= 0, (own["memory"], own["chats"]))
        text = raw("GET", "/metrics")[2]
        buckets = metric(text, "rattlenode_wait_seconds_bucket")
        check("the waiting times in /metrics", len(buckets) == 6 and buckets == sorted(buckets) and buckets[-1] == 3 and metric(text, "rattlenode_wait_seconds_count") == [3], buckets)
        check("the cards in /metrics", all(len(metric(text, f"rattlenode_card_{name}")) == len(cards) for name in ("load_ratio", "heat_celsius", "power_watts", "power_limit_watts")), text[-1500:])

        # The experts.
        status, told, _ = ask("/experts"); blocks = told["blocks"]; counted = [block for block in blocks if block["uses"]]
        check(f"{len(blocks)} blocks with experts, {len(counted)} of them counted", status == 200 and all(0 <= block["slots"] <= block["experts"] and (block["hits"] is None or 0 <= block["hits"] <= 1) for block in blocks) and all(block["hits"] == 1 for block in blocks if block["slots"] == block["experts"] and not block["uses"]), blocks)
        if counted:
            mean = sum(block["uses"] * block["hits"] for block in counted) / sum(block["uses"] for block in counted)
            check(f"together they hit as often as /numbers tells: {mean:.4f}", abs(mean - own["experts"]["hits"]) < 0.002, own["experts"])

        # Too many connections.
        idle = [socket.create_connection(("127.0.0.1", PORT), timeout=10) for _ in range(40)]; time.sleep(0.5)
        answers = [line.recv(4096).decode() for line in idle[-4:]]
        times = [re.search(r"\r\nRetry-After: (\d+)\r\n", text) for text in answers]
        check("one too many is told when to come back", all(" 503 " in text for text in answers) and all(own and 1 <= int(own[1]) <= 600 for own in times), answers)
        for line in idle: line.close()
        time.sleep(0.5)

        # The log of prompts, also of a stream that its client leaves, and of a text with the key.
        chat(f"Repeat this: {KEY}", most=20)
        body = json.dumps(dict(prompt="One, two, three,", max_tokens=2000, ignore_eos=True, stream=True))
        line = socket.create_connection(("127.0.0.1", PORT), timeout=60)
        line.sendall(f"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n{body}".encode())
        got = b""
        while got.count(b"data: ") < 5: got += line.recv(4096)
        line.close()
        until(lambda: open(prompts).read().count("\n") >= 5)
        text = open(prompts).read(); lines = [json.loads(line) for line in text.splitlines()]
        check("one line for each request", len(lines) == 5 and mode(prompts) == 0o600, (len(lines), text[-600:]))
        check("with what was asked and answered", "PLUMBAGO" in lines[0]["prompt"] and one["choices"][0]["message"]["content"].strip() in lines[0]["answer"] and lines[0]["id"] == one["id"] and lines[0]["form"] == "chat"
              and lines[0]["prompt_tokens"] == use["prompt_tokens"] and abs(lines[0]["answer_tokens"] - use["completion_tokens"]) <= 1 and lines[0]["end"] == one["choices"][0]["finish_reason"], lines[0])
        check("the time of each", all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", own["time"]) for own in lines), lines[0]["time"])
        check("one that its client left", lines[-1]["end"] == "left" and lines[-1]["form"] == "completion" and 0 < lines[-1]["answer_tokens"] < 2000, str(lines[-1])[:400])
        check("no key is in it", KEY not in text and any("(key)" in own["prompt"] for own in lines), text[-900:])
        timed = all(abs(own["came"] - time.time()) < 3600 and all(own[name] >= 0 for name in ("waited_ms", "reading_ms", "writing_ms")) for own in lines)
        check("when it came, and how long it waited, read and wrote", timed and lines[0]["reading_ms"] > 0 and lines[0]["writing_ms"] > 0 and lines[2]["waited_ms"] > 1000 and lines[-1]["writing_ms"] > 0,
              [{name: own[name] for name in ("came", "waited_ms", "reading_ms", "writing_ms")} for own in lines])
        sent = [own["request"] for own in lines]
        check("what is needed to send it again", sent[0]["path"] == "/v1/chat/completions" and "PLUMBAGO" in sent[0]["body"]["messages"][0]["content"] and sent[0]["body"]["temperature"] == 0 and sent[0]["body"]["max_tokens"] == 60
              and sent[-1]["path"] == "/v1/completions" and sent[-1]["body"] == json.loads(body), sent[0])
        # A request with more than a MiB of blanks in it takes the file past its size.
        padded = json.dumps(dict(prompt="Four,", max_tokens=1, temperature=0))[:-1] + " " * (1 << 20) + "}"
        wide = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600); wide.request("POST", "/v1/completions", padded, {"Content-Type": "application/json", **LOCKED}); wide.getresponse().read()
        until(lambda: os.path.exists(prompts + ".1") and open(prompts).read().endswith("\n"))
        check("past its size the file becomes FILE.1", os.path.exists(prompts + ".1") and open(prompts + ".1").read() == text and open(prompts).read().count("\n") == 1 and mode(prompts) == mode(prompts + ".1") == 0o600)
        numbers = raw("GET", "/numbers")[2] + raw("GET", "/experts")[2] + raw("GET", "/metrics")[2]
        check("the numbers have no text of a request", "PLUMBAGO" not in numbers and "Danube" not in numbers)

        # The log.
        own = open(log).read()
        check("the log's file", mode(log) == 0o600 and all(re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z (error|warn |info |debug) ", line) for line in own.splitlines()) and " debug request " in own and "listening on http://" in own, own[:600])
        check("it has no key, prompt or answer", KEY not in own and "PLUMBAGO" not in own and "Danube" not in own)
        check("standard error has the same lines without the time", all(line[31:] in "".join(server.log) for line in own.splitlines()[-10:]), own[-500:])
        check_report(crashes, server, [os.path.basename(MODEL), *(card[0] for card in cards), *(card[3] for card in cards[:1])], ["PLUMBAGO", "Danube", "One, two, three"])
    finally: server.end()


begun = time.time()
ran = subprocess.run([sys.executable, f"{ROOT}/tools/check_openapi.py"], capture_output=True, text=True); check("tools/check_openapi.py", ran.returncode == 0, ran.stderr)
with tempfile.TemporaryDirectory() as home:
    without_model(home)
    if MODEL: with_model(home)
print(f"{time.time() - begun:.0f} s in all"); print("all ok" if not bad else f"{bad} FAILED"); sys.exit(bad > 0)
