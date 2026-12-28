"""tools/fake_settings.py: the settings of tools/fake_server.py, in the shapes of app/src/control.rt and with the same table. Their checks are only a few."""
import json, os, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE = json.load(open(f"{ROOT}/app/src/settings.json"))
ROWS = {row["key"]: row for group in TABLE["groups"] for row in group["settings"]}
CODE = "0123456789abcdef" * 2


class Settings:
    """`kind` is named, flags or several. `saved` has what the file says, and `typed` what stood in the command."""
    def __init__(self, state, kind="named"):
        self.state, self.kind, self.code, self.started = state, kind, CODE, 1
        self.saved, self.typed, self.failed, self.key_set = {"temp": "0.5", "threads": "6"}, {"log-level": "info"}, None, bool(state.key)
        self.running, self.asked, self.new_key, self.restarts = dict(self.saved), [], None, 0

    def values(self):
        automatic = {**{key: row["auto"] for key, row in ROWS.items()}, "ctx-size": "most:262144", "draft": "model", "cache-gib": "8", "batch-size": "1024"}; by = {}
        use = self.saved.get("use")
        if use == "small": automatic |= {"ctx-size": "most:32768", "draft": "none", "cache-gib": "1"}; by = dict.fromkeys(("ctx-size", "draft", "cache-gib"), "use")
        out = {}
        for key in ROWS:
            source = "flag" if key in self.typed else "file" if key in self.saved and self.kind == "named" else "other" if key in by else "automatic"
            out[key] = dict(value=self.typed.get(key) or (self.saved.get(key) if source == "file" else None) or automatic[key], automatic=automatic[key], source=source, by=by.get(key, ""), locked=f"--{key} stands in the command that started the server. It counts more than the settings file." if key in self.typed and self.kind == "named" else None)
            out[key]["for"] = "all" if key in ("threads", "port", "host", "api-key-file", "models-folder") else "model"
        return out

    def text(self, saved): return "\n".join(f"{key} = {value}" for key, value in saved.items()) + "\n"

    def show(self):
        reason = {"named": None, "flags": "This server was started with a model file and flags, so its settings are in that command. Start it with `serve` and the model's name to change them here.", "several": "This server has several models."}[self.kind]
        models = [dict(name=name, values=self.values()) for name in ("one", "two")] if self.kind == "several" else []
        return dict(started=str(self.started), model="Qwen4-35B-A3B", can_save=reason is None, reason=reason, has_key=self.key_set, waiting=self.saved != self.running, failed=self.failed, file="/home/someone/.config/rattlesnake/settings.ini" if reason is None else None,
            text=self.text(self.saved) if reason is None else None, cards=[["0", "NVIDIA GeForce RTX 3060 Ti"], ["1", "Tesla P100-PCIE-12GB"]], models=models, values=self.values(), table=TABLE)

    def change(self, body):
        """The status and the answer."""
        self.asked.append(body); new = dict(self.saved); time.sleep(0.05)
        for key, value in body["changes"].items():
            if key == "api-key": continue
            if key not in ROWS or ROWS[key].get("locked") or key in self.typed: return 409, f"`{key}` can't be changed here"
            if value is None: new.pop(key, None)
            else: new[key] = str(value)
        if new.get("ctx-size") == "1048576": return 400, "the model doesn't fit: there is too little RAM. At least 9.5 GiB more would be needed <b>here</b>"
        if not body.get("dry"):
            self.saved = new
            if "api-key" in body["changes"]: self.new_key = body["changes"]["api-key"] or ""
        return 200, dict(saved=not body.get("dry"), waiting=self.saved != self.running, notes=[], plan="Qwen4-35B-A3B, at most 262144 tokens in a text\nblocks 0 to 17: card 0", text=self.text(new))

    def restart(self):
        before, self.restarts = str(self.started), self.restarts + 1
        def work():
            time.sleep(0.3); self.state.down = True; time.sleep(1.2)
            if self.saved.get("port") == "9": self.failed, self.saved = dict(message="port 9 is taken <img src=x onerror=window.hurt=1>", file="/home/someone/.config/rattlesnake/settings.ini.failed"), dict(self.running)
            else: self.failed, self.running = None, dict(self.saved)
            if self.new_key is not None: self.state.key, self.key_set, self.new_key = self.new_key or None, bool(self.new_key), None
            self.started += 1; self.state.down = False
        threading.Thread(target=work).start(); return dict(restarting=True, started=before, address=f"http://127.0.0.1:{self.saved.get('port', self.port)}")
