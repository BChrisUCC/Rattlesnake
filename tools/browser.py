"""tools/browser.py: a headless Chromium for the checks of the page, spoken to over the DevTools protocol with nothing but Python's own library."""
import base64, json, os, shutil, socket, struct, subprocess, tempfile, time


class Wire:
    """The client's side of a websocket: whole texts, masked as RFC 6455 wants it."""
    def __init__(self, port, path):
        self.socket = socket.create_connection(("127.0.0.1", port), timeout=30); self.rest = b""
        self.socket.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {base64.b64encode(os.urandom(16)).decode()}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        while b"\r\n\r\n" not in self.rest: self.rest += self.socket.recv(65536)
        head, self.rest = self.rest.split(b"\r\n\r\n", 1)
        assert b" 101 " in head, head

    def take(self, count):
        while len(self.rest) < count:
            new = self.socket.recv(1 << 20)
            if not new: raise ConnectionError("the browser ended")
            self.rest += new
        data, self.rest = self.rest[:count], self.rest[count:]
        return data

    def send(self, text, kind=1):
        data, mask = text.encode() if isinstance(text, str) else text, os.urandom(4)
        size = bytes([0x80 | len(data)]) if len(data) < 126 else b"\xfe" + struct.pack(">H", len(data)) if len(data) < 65536 else b"\xff" + struct.pack(">Q", len(data))
        masked = (int.from_bytes(data, "big") ^ int.from_bytes((mask * (len(data) // 4 + 1))[:len(data)], "big")).to_bytes(len(data), "big")
        self.socket.sendall(bytes([0x80 | kind]) + size + mask + masked)

    def read(self):
        whole = b""
        while True:
            first, size = self.take(2)
            if size == 126: size = struct.unpack(">H", self.take(2))[0]
            elif size == 127: size = struct.unpack(">Q", self.take(8))[0]
            data = self.take(size)
            if first & 15 == 9: self.send(data, 10); continue
            if first & 15 == 8: raise ConnectionError("the browser ended")
            whole += data
            if first & 0x80: return whole.decode()


class Browser:
    """One browser with a new profile, which is gone afterwards. It finds no address but this computer's."""
    def __init__(self):
        program = shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("chromium-browser")
        if not program: raise SystemExit("this check needs Chromium")
        self.folder = tempfile.mkdtemp(prefix="check-page-")
        self.process = subprocess.Popen([program, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={self.folder}", "--no-first-run", "--no-default-browser-check", "--disable-background-networking", "--disable-component-update", "--disable-sync", "--disable-extensions", "--disable-gpu", "--hide-scrollbars",
            "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(200):
            try: port, path = open(f"{self.folder}/DevToolsActivePort").read().split("\n")[:2]; break
            except (OSError, ValueError): time.sleep(0.05)
        else: self.close(); raise SystemExit("Chromium did not start")
        self.wire, self.number, self.tabs = Wire(int(port), path), 0, {}

    def call(self, method, session=None, **params):
        self.number += 1; number = self.number
        self.wire.send(json.dumps(dict(id=number, method=method, params=params, **({"sessionId": session} if session else {}))))
        while True:
            own = json.loads(self.wire.read())
            if own.get("id") == number:
                if "error" in own: raise RuntimeError(f"{method}: {own['error']}")
                return own["result"]
            tab = self.tabs.get(own.get("sessionId"))
            if tab and "method" in own: tab.hear(own["method"], own["params"])

    def tab(self, address, wide=1280, high=800, dark=False): return Tab(self, address, wide, high, dark)

    def close(self):
        self.process.terminate()
        try: self.process.wait(10)
        except subprocess.TimeoutExpired: self.process.kill(); self.process.wait()
        shutil.rmtree(self.folder, ignore_errors=True)


class Tab:
    """One page. `wrong` collects what its console and its rules complain about, and `asked` every address that it wanted."""
    def __init__(self, browser, address, wide, high, dark):
        self.browser, self.wrong, self.asked, self.dialogs = browser, [], [], []
        self.target = browser.call("Target.createTarget", url="about:blank")["targetId"]
        self.session = browser.call("Target.attachToTarget", targetId=self.target, flatten=True)["sessionId"]; browser.tabs[self.session] = self
        for name in ("Page", "Runtime", "Log", "Network"): self.call(f"{name}.enable")
        self.size(wide, high); self.look(dark); self.call("Page.navigate", url=address); self.until("document.readyState === 'complete'")

    def call(self, method, **params): return self.browser.call(method, self.session, **params)

    def hear(self, method, own):
        if method == "Runtime.exceptionThrown": self.wrong.append("thrown: " + str(own["exceptionDetails"].get("exception", {}).get("description", own["exceptionDetails"]["text"])))
        if method == "Runtime.consoleAPICalled" and own["type"] in ("error", "warning", "assert"): self.wrong.append("console: " + str([one.get("value", one.get("description")) for one in own["args"]]))
        if method == "Log.entryAdded" and own["entry"]["level"] in ("error", "warning"): self.wrong.append(f"log: {own['entry']['text']} {own['entry'].get('url', '')}")
        if method == "Network.requestWillBeSent": self.asked.append(own["request"]["url"])
        if method == "Page.javascriptDialogOpening": self.dialogs.append(own["message"])

    def size(self, wide, high=800): self.call("Emulation.setDeviceMetricsOverride", width=wide, height=high, deviceScaleFactor=1, mobile=wide < 700)
    def look(self, dark, still=False): self.call("Emulation.setEmulatedMedia", features=[dict(name="prefers-color-scheme", value="dark" if dark else "light"), dict(name="prefers-reduced-motion", value="reduce" if still else "no-preference")])

    def do(self, code):
        """What an expression gives, once its promise is done."""
        own = self.call("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True, userGesture=True)
        if "exceptionDetails" in own: raise RuntimeError(f"{code}: {own['exceptionDetails'].get('exception', {}).get('description', own['exceptionDetails']['text'])}")
        return own["result"].get("value")

    def until(self, code, seconds=10):
        end = time.time() + seconds
        while time.time() < end:
            own = self.do(code)
            # An element comes as an empty dict.
            if own or own == {}: return own
            time.sleep(0.03)
        raise AssertionError(f"this never came true: {code}\n  the page says: {self.do('document.body.innerText')[-900:]}\n  complaints: {self.wrong}")

    def reload(self): self.do("window.isOld = true"); self.call("Page.reload"); self.until("!window.isOld && document.readyState === 'complete'")

    KEYS = {"Enter": ("Enter", 13, "\r"), "Escape": ("Escape", 27, ""), "Tab": ("Tab", 9, ""), "ArrowDown": ("ArrowDown", 40, ""), "/": ("Slash", 191, "/"), " ": ("Space", 32, " "), "k": ("KeyK", 75, ""), "O": ("KeyO", 79, "")}
    def key(self, name, ctrl=False, shift=False):
        code, number, text = self.KEYS[name]; own = dict(key=name, code=code, windowsVirtualKeyCode=number, modifiers=2 * ctrl + 8 * shift)
        self.call("Input.dispatchKeyEvent", type="keyDown", **own, **({"text": text} if text and not ctrl else {})); self.call("Input.dispatchKeyEvent", type="keyUp", **own)

    def type(self, text): self.call("Input.insertText", text=text)

    def click(self, code):
        """A real click into the middle of the element that the code gives, which has to be there and not covered."""
        place = self.until(f"(() => {{ const own = {code}; if (!own) return null; own.scrollIntoView({{ block: 'nearest', behavior: 'instant' }}); const edge = own.getBoundingClientRect(), x = edge.x + edge.width / 2, y = edge.y + edge.height / 2, there = document.elementFromPoint(x, y); return edge.width && there && (own.contains(there) || there.contains(own)) ? [x, y] : null; }})()")
        for kind in ("mousePressed", "mouseReleased"): self.call("Input.dispatchMouseEvent", type=kind, x=place[0], y=place[1], button="left", clickCount=1)

    def press(self, word, inside="document"): self.click(f"[...{inside}.querySelectorAll('button')].filter(own => own.offsetParent && own.textContent.trim() === {json.dumps(word)}).at(-1)")

    def shoot(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as file: file.write(base64.b64decode(self.call("Page.captureScreenshot", format="png")["data"]))

    def files(self, code, paths):
        node = self.call("Runtime.evaluate", expression=code)["result"]["objectId"]; self.call("DOM.setFileInputFiles", files=paths, objectId=node)

    def close(self): self.browser.call("Target.closeTarget", targetId=self.target); self.browser.tabs.pop(self.session, None)
