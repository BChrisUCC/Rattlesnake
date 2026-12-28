#!/usr/bin/env python3
"""check_page.py [--shots]: opens the page of the server in a headless Chromium and uses it as a person would, against tools/fake_server.py, so
without a model or a card. Needs `tools/build.sh //tests/watch:parts //tests/tally:sums` and Chromium. With --shots it puts pictures of the pages into logs/page/."""
import json, os, re, struct, subprocess, sys, tempfile, time, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from browser import Browser
from fake_server import ROOT, State, lines_of_answers, page, serve

bad = 0
def check(name, ok, seen=""):
    global bad; bad += not ok; print(f"{'ok    ' if ok else 'FAILED'} {name}" + ("" if ok else f": {str(seen)[:1500]}"), flush=True)

def part(name, work):
    """One part of the check. A step that never comes ends only this part."""
    try: work()
    except (AssertionError, RuntimeError) as error: check(name, False, error)

def png(wide, high, color):
    def piece(kind, data): return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + piece(b"IHDR", struct.pack(">IIBBBBB", wide, high, 8, 2, 0, 0, 0)) + piece(b"IDAT", zlib.compress((b"\0" + bytes(color) * wide) * high)) + piece(b"IEND", b"")

IS_OVER = "!!document.querySelector('.answer:last-child .stat')"
LAST = "document.querySelector('#msgs .answer:last-child')"
STORED = "new Promise(done => { const own = indexedDB.open('rattlesnake', 1); own.onsuccess = () => { const all = own.result.transaction('chats').objectStore('chats').getAll(); all.onsuccess = () => { own.result.close(); done(JSON.stringify(all.result)); }; }; })"

def ask(tab, text, wait=True):
    tab.until("!!document.getElementById('ask')"); tab.do("document.getElementById('ask').focus()"); tab.type(text); tab.key("Enter")
    tab.until(f"[...document.querySelectorAll('.me .t')].some(own => own.textContent === {json.dumps(text)})")
    if wait: tab.until(IS_OVER + " && document.getElementById('send').textContent === 'Send'")

def is_narrow(tab): return tab.do("document.documentElement.scrollWidth <= innerWidth && document.body.scrollWidth <= innerWidth")
def is_quiet(name, tab, root, but=()):
    left = [own for own in tab.wrong if not any(word in own for word in but)]
    check(f"{name}: no complaint in the console", not left, left)
    away = [own for own in tab.asked if not own.startswith((root, "blob:", "about:"))]; check(f"{name}: nothing is asked of another address", not away, away)


def policy():
    heads, body = page(); heads = dict(heads); csp = heads["Content-Security-Policy"]; nonce = re.search(r"script-src 'nonce-(\w{32})'", csp)[1]
    check("the policy lets in this page's own program and nothing else", csp == f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; connect-src 'self'; img-src blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'" and body.count(f'nonce="{nonce}"') == 2, csp)
    check("no number is given twice", dict(page()[0])["Content-Security-Policy"] != csp)
    # Text of a model could only become a part of the page through one of these.
    forbidden = [word for word in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "DOMParser", "eval(", "new Function", "setHTML", "localStorage", "createContextualFragment", ".href =", "window.open") if word in body]
    check("the program has no way from text to a page or to another address", not forbidden, forbidden)


def talk(browser, folder):
    state = State(); server, root = serve(state); tab = browser.tab(root)
    tab.until("document.getElementById('chip').textContent.includes('Qwen4-35B-A3B')"); check("an empty chat asks what it can help with", "What can I help you with?" in tab.do("document.body.innerText"))
    ask(tab, "rich please")
    text = tab.do(LAST + ".innerText"); body = state.asked[-1][1]
    check("the answer is there with its parts", all(word in text for word in ("one step too far", "What to do", "same mistake", "total_size", "It stops at the last item")) and tab.do(f"['pre','h3,h2,h4','ol','ul','table','strong,b','em,i','code'].every(own => {LAST}.querySelector(own))"), text)
    check("code is coloured", tab.do(f"{LAST}.querySelectorAll('pre .kw').length > 0 && {LAST}.querySelectorAll('pre .cm').length > 0 && {LAST}.querySelectorAll('pre .st').length > 0"), tab.do(LAST + ".querySelector('pre').outerHTML"))
    check("the code is whole", 'puts("a \\"text\\"");' in tab.do(LAST + ".querySelector('pre').textContent") and "/* adds up\n   all sizes */" in tab.do(LAST + ".querySelector('pre').textContent"))
    check("only what was changed is sent", set(body) == {"model", "input", "stream", "background"}, body)
    tab.until(LAST + ".querySelector('.stat').textContent.includes('tokens/s')"); tab.click(LAST + ".querySelector('.stat')"); facts = tab.until(LAST + ".querySelector('.facts')?.innerText")
    check("its numbers are the server's", all(word in facts for word in ("82.4", "2,212", "0.2 s", "40 tokens", "71%")), facts)
    check("the server need not keep it", tab.until("true") and _until(lambda: state.deleted), state.kept.keys())
    tab.do("Object.defineProperty(navigator, 'clipboard', { value: { writeText: text => { window.copied = text; return Promise.resolve(); } } })")
    tab.press("Copy", LAST + ".querySelector('.code')"); check("Copy gives the code", tab.until("window.copied").startswith("/* adds up"), tab.do("window.copied"))

    # Thinking and values for this chat.
    levels = tab.do("[...document.getElementById('effort').options].map(own => own.value)"); check("the levels are those of the model", levels == ["", "off", "low", "high", "max"], levels)
    tab.do("{ const own = document.getElementById('effort'); own.value = 'low'; own.dispatchEvent(new Event('change')); }"); tab.press("Chat options")
    tab.until("!!document.getElementById('warm')"); tab.do("{ const own = document.getElementById('warm'); own.value = 1.2; own.dispatchEvent(new Event('input')); const system = document.getElementById('system'); system.value = 'Be brief.'; system.dispatchEvent(new Event('input')); }"); tab.press("Close")
    ask(tab, "second question"); body = state.asked[-1][1]
    check("changed values go along", body.get("temperature") == 1.2 and body.get("instructions") == "Be brief." and body.get("reasoning") == {"effort": "low"} and "top_p" not in body, body)
    kinds = [own.get("type") or own["role"] for own in body["input"]]; check("the earlier answer and its thoughts go along", kinds == ["user", "reasoning", "message", "user"], kinds)

    # Edit, try again, branch.
    count = "document.querySelectorAll('.me').length"
    tab.press("Edit and ask again", "document.querySelectorAll('.me')[1]"); tab.until("!!document.querySelector('.again')"); check("nothing is lost while a question is edited", tab.do(count) == 2)
    tab.do("document.getElementById('ask').select()"); ask(tab, "third question"); check("an edited question replaces the old one", tab.do("[...document.querySelectorAll('.me .t')].map(own => own.textContent)") == ["rich please", "third question"])
    before = len(state.asked); tab.press("Try again"); _until(lambda: len(state.asked) > before); tab.until(IS_OVER + " && document.getElementById('send').textContent === 'Send'")
    asked = [own for path, own in state.asked[before:] if path == "/v1/responses"]; check("Try again asks the same", len(asked) == 1 and tab.do(count) == 2 and tab.do("document.querySelectorAll('.answer').length") == 2, asked)
    tab.press("Branch from here", "document.querySelectorAll('.answer')[0]"); tab.until(count + " === 1"); check("a branch is a chat of its own", tab.do("document.querySelectorAll('#found .c').length") == 2 and "(branch)" in tab.do("document.querySelector('#found .on').textContent"))
    ask(tab, "only in the branch"); tab.click("[...document.querySelectorAll('#found .t')].find(own => !own.textContent.includes('branch'))"); tab.until(count + " === 2"); check("the first chat is as it was", "only in the branch" not in tab.do("document.getElementById('msgs').innerText"))

    # The list.
    tab.do("{ const own = document.getElementById('find'); own.value = 'ONLY branch'; own.dispatchEvent(new Event('input')); }"); check("the search finds words in the texts", tab.do("document.querySelectorAll('#found .c').length") == 1); tab.do("{ const own = document.getElementById('find'); own.value = ''; own.dispatchEvent(new Event('input')); }")
    tab.click("document.querySelector('#found .on .m')"); tab.press("Rename"); tab.until("!!document.querySelector('dialog[open] input')"); tab.do("document.querySelector('dialog[open] input').select()"); tab.type("A better <b>name</b>"); tab.key("Enter")
    tab.until("document.querySelector('#found .on')?.textContent.includes('A better <b>name</b>')"); check("a chat can be renamed", tab.do("!document.querySelector('#found b')"))
    tab.click("document.querySelector('#found .on .m')"); tab.press("Delete"); tab.until("document.querySelectorAll('#found .c').length === 1"); tab.press("Undo", "document.getElementById('toast')"); tab.until("document.querySelectorAll('#found .c').length === 2"); check("a deleted chat comes back with Undo", True)

    # Files and a picture.
    open(f"{folder}/loop.c", "w").write("int main(void) {\n  return 0; // ```\n}\n"); open(f"{folder}/red.png", "wb").write(png(40, 30, (200, 30, 30))); open(f"{folder}/bad.bin", "wb").write(b"\0\xff\xfe\x80")
    tab.press("New chat"); tab.until("!!document.querySelector('.hello')"); tab.files("document.getElementById('files')", [f"{folder}/loop.c", f"{folder}/red.png", f"{folder}/bad.bin"]); tab.until("document.querySelectorAll('#adds .file').length === 2 && document.getElementById('toast').textContent.includes('bad.bin')")
    ask(tab, "What is this?"); content = state.asked[-1][1]["input"][0]["content"]
    check("a picture goes along as it is", content[0]["type"] == "input_image" and content[0]["image_url"].startswith("data:image/png;base64,iVBOR"), str(content)[:300])
    check("a file goes along between marks that it doesn't have", content[1]["text"] == "loop.c:\n````c\nint main(void) {\n  return 0; // ```\n}\n````\n\nWhat is this?", content[1])
    tab.until("[...document.querySelectorAll('.me img')].some(own => own.naturalWidth === 40)"); check("the picture is shown", True)
    tab.reload(); tab.until("[...document.querySelectorAll('.me img')].some(own => own.naturalWidth === 40)"); check("the chat and its picture are there after a reload", tab.do("document.querySelector('.me .t').textContent") == "What is this?")

    # Temporary chats.
    tab.press("Temporary"); ask(tab, "a secret question"); check("a temporary chat is asked without being kept", state.asked[-1][0] == "/v1/chat/completions" and "secret" not in tab.do(STORED), state.asked[-1])
    check("its numbers come with it", "82 tokens/s" in tab.do(LAST + ".querySelector('.stat').textContent"), tab.do(LAST + ".innerText")); tab.reload(); check("it is gone after a reload", "a secret question" not in tab.do("document.body.innerText"))

    # Delete all.
    tab.press("Delete all"); tab.until("!!document.querySelector('dialog[open]')"); tab.key("Escape"); tab.until("!document.querySelector('dialog[open]')"); check("Escape deletes nothing", len(json.loads(tab.do(STORED))) == 3, len(json.loads(tab.do(STORED))))
    tab.press("Delete all"); tab.press("Delete all chats", "document.querySelector('dialog[open]')"); tab.until("document.querySelectorAll('#found .c').length === 0"); check("all chats are deleted for good", _until(lambda: json.loads(tab.do(STORED)) == []), tab.do(STORED)[:300])
    tab.reload(); check("and stay so", tab.do("document.querySelectorAll('#found .c').length") == 0); is_quiet("chat", tab, root); tab.close(); server.shutdown()


def _until(work, seconds=5):
    end = time.time() + seconds
    while time.time() < end:
        if work(): return True
        time.sleep(0.03)
    return False


WORDS = " ".join(f"word{number}" for number in range(60))
def broken(browser):
    """Answers that are stopped, cut off, refused, or read on after a reload."""
    state = State(); server, root = serve(state); tab = browser.tab(root); tab.until("document.getElementById('chip').textContent.includes('Qwen4')")
    ask(tab, "slow answer", wait=False); tab.until(LAST + ".textContent.includes('word8')"); tab.reload()
    tab.until("document.querySelector('#msgs').textContent.includes('word12')"); check("after a reload the answer goes on", tab.do("document.getElementById('send').textContent") == "Stop"); tab.until(IS_OVER, 20)
    text = tab.do(LAST + ".querySelector('.paper').innerText").strip(); check("and is whole, with nothing twice", text == WORDS, text); check("the model was only asked once", sum(path == "/v1/responses" for path, _ in state.asked) == 1)
    ask(tab, "break it", wait=False); tab.until(IS_OVER, 20); text = tab.do(LAST + ".querySelector('.paper').innerText").strip(); check("a broken connection loses nothing", text == " ".join(f"piece{number}" for number in range(40)), text)
    ask(tab, "slow again", wait=False); tab.until(LAST + ".textContent.includes('word5')"); tab.press("Stop"); tab.until(IS_OVER); check("Stop reaches the server", _until(lambda: state.cancelled and not state.running), state.running)
    text = tab.do(LAST + ".innerText"); check("what was written stays", "word5" in text and "stopped" in text and "word50" not in text, text)
    tab.press("Continue"); tab.until(IS_OVER + " && " + LAST + ".textContent.includes('left to say')"); check("a stopped answer can go on", "word5" in tab.do(LAST + ".innerText") and state.asked[-1][1]["input"][-1].get("role") == "assistant")
    ask(tab, "slow third", wait=False); tab.do("document.getElementById('ask').blur()"); tab.until(LAST + ".textContent.includes('word3')"); tab.key("Escape"); check("Escape stops too", _until(lambda: len(state.cancelled) == 2), state.cancelled)
    for word, told in (("toolong", "too long for the model: it has 300,000 tokens"), ("busy", "too many connections"), ("fail", "a card's memory is used up")):
        ask(tab, f"{word} now", wait=False); tab.until(f"{LAST}?.querySelector('.wrong')?.textContent.includes({json.dumps(told)})"); check(f"a refusal is told in words: {told}", tab.do("document.getElementById('send').textContent") == "Send")
    # Another chat meanwhile.
    ask(tab, "slow in the background", wait=False); tab.press("New chat"); tab.until("!!document.querySelector('.hello')"); ask(tab, "wait for the other", wait=False); tab.until("document.getElementById('msgs').textContent.includes('Waiting for another answer')", 6); check("a question that waits says so", True); tab.until(IS_OVER, 20); check("and both are answered", _until(lambda: not state.running))
    # The server ends in the middle of an answer and forgets it.
    ask(tab, "slow and lost", wait=False); tab.until(LAST + ".textContent.includes('word6')"); state.down = True; tab.until("!document.getElementById('note').hidden || document.getElementById('msgs').textContent.includes('connection broke')", 15); check("a server that is gone is told of", True)
    _until(lambda: not state.running); state.kept.clear(); state.down = False; tab.until(LAST + ".querySelector('.wrong')", 20); text = tab.do(LAST + ".innerText"); check("an answer that is lost keeps what was read", "word5" in text and "no longer has this answer" in text, text)
    is_quiet("trouble", tab, root, but=("Failed to load resource",)); tab.close(); server.shutdown()
    state = State(keeps=False); server, root = serve(state); tab = browser.tab(root); ask(tab, "hello there"); check("a server that keeps no answers is asked in the other way", state.asked[-1][0] == "/v1/chat/completions" and "Hello." in tab.do(LAST + ".innerText")); tab.close(); server.shutdown()


def hostile(browser):
    state = State(); server, root = serve(state); tab = browser.tab(root); ask(tab, "hostile now"); tab.click(LAST + ".querySelector('.think')"); time.sleep(0.3)
    inside = tab.do(f"[...new Set([...{LAST}.querySelectorAll('*')].map(own => own.tagName.toLowerCase()))].sort()"); text = tab.do(LAST + ".textContent")
    check("hostile text runs nothing", tab.do("window.hurt ?? null") is None and not tab.dialogs, tab.do("window.hurt ?? null"))
    check("and makes no part of a page", not {"script", "img", "iframe", "form", "input", "object", "embed", "link", "style", "u"} & set(inside) and not tab.do(f"[...{LAST}.querySelectorAll('*')].some(own => [...own.attributes].some(one => /^on|src|srcset/.test(one.name)))"), inside)
    links = tab.do(f"[...{LAST}.querySelectorAll('a')].map(own => [own.getAttribute('href'), own.textContent, own.rel, own.target])"); check("only a web address can be clicked, and it is all to be seen", links and all(own[0] == own[1] and re.match("https?://", own[0]) and "@" not in own[0] and "noopener noreferrer" in own[2] and own[3] == "_blank" for own in links), links)
    check("it is shown as it was written", all(word in text for word in ('<img src=x onerror="window.hurt=1">', "<script>window.hurt = 2</script>", "&lt;i&gt;", "<svg onload=window.hurt=5>", "</code></pre><img src=x onerror=window.hurt=8>")), text)
    check("a link says where it goes", "https://evil.example/steal?q=1" in text and "javascript:window.hurt=3" in text, text)
    check("control characters and turned text are signs", "\u241b[31m" in text and "\u2407" in text and "U+202E" in text and not re.search("[\x00-\x08\x0b-\x1f\u202a-\u202e]", text), text)
    is_quiet("hostile text", tab, root)
    grown(tab)
    ask(tab, "long answer"); check("the page follows a long answer to its end", tab.do("(() => { const own = document.getElementById('msgs'); return own.scrollHeight - own.scrollTop - own.clientHeight < 60; })()")); tab.close(); server.shutdown()


def grown(tab):
    """Odd texts that come piece by piece have to end as they do in one piece, and none may take long. The page's own functions run here."""
    from fake_server import HOSTILE, RICH
    code = "".join(open(f"{ROOT}/engine/watch/src/page/{name}.js").read() for name in ("base", "words"))
    odd = ["```", "~~~ js", "    indented", "| a | b |", "|---|---|", "- one", "  - two", "1. x", "7) y", "> quote", ">> deep", "# head", "---", "***", "**bold *both***", "`a", "[a](https://b.example/c_(d))", "", "", "\ttab", "* ", "-", "|", "<!--", "&amp;", "a  ", "\u202e", "\\*no\\*"]
    result = tab.do("(async () => {" + code + f"""
      const lines = [...{json.dumps(HOSTILE + RICH)}.split('\\n'), ...{json.dumps(odd)}]; let seed = 7; const any = most => (seed = seed * 48271 % 2147483647) % most;
      for (let round = 0; round < 600; round++) {{
        const text = Array.from({{ length: 1 + any(14) }}, () => lines[any(lines.length)]).join('\\n'), slow = paper(), whole = paper(); whole.grow(text);
        for (let at = 0; at < text.length; at += 1 + any(9)) slow.grow(text.slice(0, at)); slow.grow(text);
        if (slow.node.innerHTML !== whole.node.innerHTML) return {{ text, slow: slow.node.innerHTML, whole: whole.node.innerHTML }};
      }}
      let worst = [0]; for (const part of ['*', '[', '`', '>', '_a', '![', '**a ', '[a](', '- ', '|', 'https://', '(', '\\\\', '# ', '/*', '"', '\\n>', '\\n- ', '\\n|', '```a\\n']) {{ const text = part.repeat(200000 / part.length), begun = performance.now(); paper().grow(text); const time = performance.now() - begun; if (time > worst[0]) worst = [time, part]; }}
      return {{ worst }};
    }})()""")
    check("a text that grows ends as it does at once, 600 odd ones", "worst" in result, result); check("200,000 odd characters take less than 2 s", result.get("worst", [1e9])[0] < 2000, result.get("worst")); print("      the slowest:", result.get("worst"))


def several(browser):
    state = State(several=True); server, root = serve(state); tab = browser.tab(root); tab.until("document.body.innerText.includes('Choose a model to begin')"); check("without a model the page asks for one", True)
    tab.do("location.hash = '#status'"); tab.press("Status"); tab.until("document.body.innerText.includes('No model is loaded')"); check("the status says that none is loaded", True); tab.press("Chat")
    tab.click("document.getElementById('chip')"); names = tab.until("(() => { const own = [...document.querySelectorAll('.pop .one b')].map(one => one.textContent); return own.length ? own : null; })()"); check("the models are listed, without second names", names == ["Qwen4-35B-A3B", "NemoChonk-95B", "reviewer"], names)
    tab.press("Load", "document.querySelectorAll('.pop .one')[1]"); tab.until("document.getElementById('chip').textContent.includes('Loading')"); tab.until("document.getElementById('chip').textContent.includes('NemoChonk-95B') && document.getElementById('effort').options.length === 4"); check("another model has its own levels", tab.do("[...document.getElementById('effort').options].map(own => own.value)") == ["", "low", "high", "max"])
    ask(tab, "who are you"); check("the chosen model is asked", state.asked[-1][1]["model"] == "NemoChonk-95B", state.asked[-1])
    tab.click("document.getElementById('chip')"); tab.press("Load", "[...document.querySelectorAll('.pop .one')].at(-1)"); ask(tab, "review this", wait=False); tab.until(IS_OVER, 15); check("a set of settings is asked by its name", state.asked[-1][1]["model"] == "reviewer" and state.loaded == "Qwen4-35B-A3B", state.asked[-1])
    is_quiet("several models", tab, root, but=("503",)); tab.close(); server.shutdown()


def locked(browser):
    state = State(key="the-right-key"); server, root = serve(state); tab = browser.tab(root); tab.until("!!document.querySelector('dialog[open] #key')"); check("a server with a key asks for it", True)
    tab.do("document.getElementById('key').focus()"); tab.type("wrong"); tab.key("Enter"); tab.until("document.querySelector('dialog[open]').textContent.includes('not the key')"); tab.type("the-right-key"); tab.key("Enter"); tab.until("!document.querySelector('dialog[open]')")
    ask(tab, "hello again"); kept = tab.do("JSON.stringify([{ ...sessionStorage }, { ...localStorage }, document.cookie, location.href])") + tab.do(STORED); check("the right key opens it, and is stored nowhere", "the-right-key" not in kept, kept)
    tab.press("Connect"); text = tab.until("document.getElementById('steps') && document.body.innerText"); check("the page for apps says that a key is needed, not which", "RATTLENODE_API_KEY" in text and "the-right-key" not in tab.do("document.documentElement.outerHTML"), text)
    tab.reload(); tab.until("!!document.querySelector('dialog[open] #key')"); check("a reload asks again", True); is_quiet("key", tab, root, but=("401",)); tab.close(); server.shutdown()


def pages(browser):
    state = State(); server, root = serve(state); tab = browser.tab(root); ask(tab, "hello server"); tab.press("Status"); tab.until("document.body.innerText.includes('Ready for a question') && document.querySelectorAll('.heat > div').length === 48"); text = tab.do("document.body.innerText")
    check("the status has all that the server tells", all(word in text for word in ("Cards and RAM", "Nobody is waiting", "82.4", "RTX 3060 Ti", "7.4 GiB of 8.0 GiB", "142 of 200 W", "61 °C", "– load", "21.0 GiB, highest 23.0 GiB", "812 copied", "84.1%", "running for 3 h 12 min", "chats up to 262,144 tokens", "b47", "4.2 s", "71 of 100 tokens")), text)
    tab.press("Pause"); before = len(tab.asked); time.sleep(1.8); check("Pause asks no more", not any(own.endswith("/numbers") for own in tab.asked[before:])); tab.press("Go on"); _until(lambda: False, 0.3)
    tab.press("Connect"); program = f"{ROOT}/bazel-bin/app/rattlenode"; tab.until("document.getElementById('steps')")
    for app in ("claude-code", "codex", "opencode", "continue", "aider", "cline", "openai"):
        tab.click(f"document.getElementById('app-{app}')"); shown = tab.do("document.querySelector('#steps pre').textContent")
        if not os.path.exists(program): continue
        # `setup` asks the server for the length. It writes `default` for the model, where the page has its name.
        own = subprocess.run([program, "setup", app, root.removeprefix("http://")], capture_output=True, text=True, timeout=60); told = "".join(line for line in own.stdout.splitlines(True) if "$schema" not in line).replace("default", "Qwen4-35B-A3B")
        check(f"the text for {app} is that of `setup`", own.returncode == 0 and shown.strip() == told.strip(), f"{shown}\n---- setup:\n{told}{own.stderr}")
    for app, path in (("webui", "/v1/chat/completions"), ("claude-code", "/v1/messages"), ("codex", "/v1/responses")):
        tab.click(f"document.getElementById('app-{app}')"); tab.press("Test the server"); tab.until("document.querySelector('.try').textContent.includes('It works')"); check(f"the test for {app} asks at {path}", state.asked[-1][0] == path, state.asked[-1])
    # Keys only.
    tab.key("k", ctrl=True); tab.until("document.getElementById('pal').open"); tab.type("go to chat"); tab.key("Enter"); tab.until("!!document.getElementById('ask')"); check("Ctrl+K finds a page", True)
    tab.key("O", ctrl=True, shift=True); tab.until("!!document.querySelector('.hello')"); check("Ctrl+Shift+O begins a chat, ready to type", tab.do("document.activeElement.id") == "ask")
    seen = []
    for _ in range(14): tab.key("Tab"); seen.append(tab.do("(() => { const own = document.activeElement; if (own === document.body) return ['', true]; const look = getComputedStyle(own); return [own.textContent.slice(0, 20) || own.id, look.outlineStyle !== 'none' || look.boxShadow !== 'none' || own.id === 'ask']; })()"))
    check("each stop of Tab can be seen", all(own[1] for own in seen) and len({own[0] for own in seen}) > 6, seen)
    is_quiet("status and apps", tab, root); tab.close(); server.shutdown()


def stats(browser):
    """The statistics. Their sums come from the program's own code, over made-up lines."""
    state = State(); lines = lines_of_answers(); state.note(lines); answers = [own for own in lines if "written" in own]; server, root = serve(state); tab = browser.tab(root + "/#stats"); PAGE = "document.getElementById('stats')"
    text = tab.until(f"{PAGE}?.querySelector('.hero') && {PAGE}.innerText"); midnight = time.mktime((*time.localtime()[:3], 0, 0, 0, 0, 0, -1)); since = lambda days: time.mktime((*time.localtime(midnight + 43200 - days * 86400)[:3], 0, 0, 0, 0, 0, -1)); written = lambda days: sum(own["written"] for own in answers if own["at"] >= since(days - 1))
    check("the statistics begin with the last 7 days", f"{written(7):,}" in text and "tokens written in the last 7 days" in text and ("than the 7 days before" in text or "about as before" in text), text[:400])
    check("all parts are there", all(word in text for word in ("Usual speed of Qwen4-35B-A3B", "Usual wait for the first word", "Waiting saved by known text", "estimated", "Energy of the cards", "Without the processor and the RAM", "Tokens written", "Writing speed", "Did your changes help?", "Where the time went", "Why some answers started late", "Speed and length of the chat", "When you use it", "Compared", "Records", "Busiest day", "claude-cli", "Only numbers are kept")), text)
    check("a changed setting has its result", "Guess ahead" in text and "none → model" in text and re.search(r"▲ \d+% faster", text) and "RATTLE_AHEAD" in text and "not set → 1" in text and "262,144 → 65,536" in text, tab.do("document.getElementById('card-changes').innerText"))
    for key, name in (("1", "today"), ("30", "in the last 30 days"), ("all", "since ")):
        tab.click(f"document.getElementById('span-{key}')"); text = tab.until(f"{PAGE}.querySelector('.hero')?.innerText.includes({json.dumps('tokens written ' + name)}) && {PAGE}.innerText"); days = {"1": 1, "30": 30, "all": 1000}[key]
        check(f"the time can be chosen: {name}", f"{written(days):,}" in text and ("counted since" in text) == (key == "all"), text[:400])
    tab.click("document.getElementById('span-7')"); tab.until(f"{PAGE}.innerText.includes('in the last 7 days')")
    tab.do("{ const own = document.getElementById('pick-model'); own.focus(); own.value = 'NemoChonk-95B'; own.dispatchEvent(new Event('change')); }"); text = tab.until(f"{PAGE}.innerText.includes('Usual speed of NemoChonk-95B') && {PAGE}.innerText"); only = sum(own["written"] for own in answers if own["at"] >= since(6) and own["model"] == "NemoChonk-95B")
    colours = tab.do("[...new Set([...document.querySelectorAll('#card-use .col i')].map(own => own.style.background))]"); check("a model can be chosen, and keeps its colour", f"{only:,}" in text and colours == ["var(--m-nemochonk)"] and tab.do("document.activeElement.id") == "pick-model", (only, colours, text[:300]))
    tab.do("{ const own = document.getElementById('pick-model'); own.value = ''; own.dispatchEvent(new Event('change')); }"); tab.until(f"{PAGE}.innerText.includes('Usual speed of Qwen4')")
    for key in ("use", "speed", "time", "slow", "length", "first", "hours"):
        tab.click(f"document.getElementById('turn-{key}')"); rows = tab.do(f"document.querySelectorAll('#card-{key} tbody tr').length"); check(f"the chart `{key}` has a table", rows > 1, rows); tab.click(f"document.getElementById('turn-{key}')")
    # The mouse and the keys tell the same.
    tab.do("document.querySelector('#card-use .col:last-child').focus()"); tip = tab.until("!document.getElementById('tip').hidden && document.getElementById('tip').innerText"); label = tab.do("document.activeElement.getAttribute('aria-label')")
    tab.do("document.activeElement.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }))"); other = tab.do("[document.activeElement.getAttribute('aria-label'), document.getElementById('tip').innerText.split('\\n')[0], document.querySelectorAll('#card-use .col[tabindex=\"0\"]').length]")
    check("a column tells its values, and the arrows go to the next", tip.split("\n")[0] in label and other[0] != label and other[0].startswith(other[1]) and other[2] == 1, (tip, label, other))
    tab.do("{ const own = document.querySelector('.plot.line'); own.focus(); own.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true })); }"); tip = tab.do("document.getElementById('tip').innerText"); check("the curve tells its values with the arrows", "tokens/s" in tip and "Qwen4-35B-A3B" in tip and tab.do("document.getElementById('live').textContent").startswith(tip.split("\n")[0]), tip)
    for what in ("answers", "time", "energy"): tab.do(f"{{ const own = document.getElementById('pick-what'); own.value = '{what}'; own.dispatchEvent(new Event('change')); }}"); check(f"the columns count {what}", tab.do("document.querySelectorAll('#card-use .col i').length") > 3)
    tab.click("document.getElementById('by-models')"); check("models are compared too", "NemoChonk-95B" in tab.do("document.getElementById('card-compared').innerText"))
    tab.do("{ const own = document.getElementById('price'); own.value = '0,35'; own.dispatchEvent(new Event('change')); }"); check("a price gives the costs", re.search(r"kWh, costs \d+\.\d\d|Wh, costs \d+\.\d\d", tab.do(f"{PAGE}.querySelector('.tiles').innerText")), tab.do(f"{PAGE}.querySelector('.tiles').innerText"))
    tab.do("URL.createObjectURL = blob => { blob.text().then(text => { window.saved = text; }); return 'blob:none'; }; HTMLAnchorElement.prototype.click = function () { window.savedAs = this.download; }"); tab.click("document.getElementById('save-table')"); table = tab.until("window.saved && window.savedAs && window.saved")
    check("the lines can be saved as a table", tab.do("window.savedAs").endswith(".csv") and table.startswith("at,model,app,") and table.count("\n") == len(lines) + 1, (table[:300], table.count("\n"), len(lines)))
    is_quiet("statistics", tab, root)
    tab.click("document.getElementById('turn-off')"); text = tab.until("document.querySelector('dialog[open]')?.innerText"); check("it says how to turn the counting off", "config set count-answers no" in text and "can’t be undone" in text and "Delete all" in text, text); tab.press("Close"); check("closing deletes nothing", os.listdir(state.folder))
    tab.click("document.getElementById('turn-off')"); tab.press("Delete all"); text = tab.until(f"{PAGE}.innerText.includes('Nothing is counted yet') && {PAGE}.innerText"); check("all can be deleted", not os.listdir(state.folder), text)
    # Few answers, no energy, many models, and names that want to be more than names.
    names = ['<img src=x onerror="window.hurt=1">', "=1+1", "x" * 128, "\u202egnp.exe", "qwen4 a", "qwen4 b", "muse"]; own = lines_of_answers(names, 3, 4); [one.pop("joules", None) for one in own]; state.note(own); state.counting = False; tab.wrong.clear(); tab.press("Chat"); tab.press("Statistics"); text = tab.until(f"{PAGE}.querySelector('.hero') && {PAGE}.innerText")
    check("strange names stay names, and nothing is guessed", tab.do("window.hurt ?? null") is None and tab.do(f"!{PAGE}.querySelector('img')") and "⟨U+202E⟩gnp.exe" in text and "not known" in text and "doesn’t count its answers" in text and "counted since" in text and "Did your changes help?" not in text, text[:600]); check("long names need no scrolling sideways", is_narrow(tab)); tab.size(390, 844); check("and not on a phone", is_narrow(tab))
    colours = tab.do("[...document.querySelectorAll('#card-use .legend i')].map(own => own.style.background)"); check("seven models have six colours and a grey one", len(set(colours)) == 7 and colours.count("var(--soft)") == 1, colours)
    is_quiet("strange statistics", tab, root); tab.close(); state = State(); server, root = serve(state); tab = browser.tab(root + "/#stats"); tab.until(f"{PAGE}?.innerText.includes('Nothing is counted yet')"); check("without lines the page says so", True); is_quiet("no statistics", tab, root); tab.close(); server.shutdown()


def settings(browser):
    """The settings: getting in, finding, changing, saving with a restart, and what is said if the new ones don't work."""
    state = State(); own = state.settings; server, root = serve(state); tab = browser.tab(root); tab.press("Settings"); tab.until("document.body.innerText.includes('Go to the terminal')"); check("without the link, the page says how to get in", not tab.do("document.body.innerText.includes('Creativity')"))
    field = lambda key: f"document.getElementById('set-{key}')"; row = lambda key: f"document.getElementById('row-{key}')"; bar = "document.getElementById('save')"
    put = lambda key, value: (tab.do(f"{field(key)}.focus(); {field(key)}.select()"), tab.type(value) if value else tab.do(f"{field(key)}.value = ''; {field(key)}.dispatchEvent(new Event('input'))"))
    tab.do("document.getElementById('setcode').focus()"); tab.type("f" * 32); tab.key("Enter"); tab.until("document.body.innerText.includes('Go to the terminal') && document.getElementById('setcode').value === ''"); check("a wrong code opens nothing", tab.do("sessionStorage.length") == 0)
    tab.do(f"location.hash = '#settings={own.code}'"); tab.until("!!document.getElementById('row-temp')"); kept = tab.do("JSON.stringify([location.href, { ...localStorage }, document.cookie, document.documentElement.outerHTML, history.length])")
    check("the link of the terminal opens them, and the code leaves the address", own.code not in kept and tab.do("location.hash") == "#settings", kept[:300]); tab.reload(); tab.until("!!document.getElementById('row-temp')"); check("a reload of this tab stays in", True)
    other = browser.tab(root + "/#settings"); other.until("!!document.getElementById('setcode')"); check("another tab has to have the link too", True); other.close()
    names = [one["name"] for one in own.show()["table"]["groups"]]; seen = 0
    for name in names:
        tab.click(f"[...document.querySelectorAll('#groups .g')].find(own => own.firstChild.textContent === {json.dumps(name)})"); tab.until(f"document.querySelector('#rows h1').textContent === {json.dumps(name)}")
        if tab.do("!!document.getElementById('more')"): tab.click("document.getElementById('more')")
        seen += tab.do("document.querySelectorAll('.row').length"); left = tab.do("[...document.querySelectorAll('.row')].filter(own => !own.querySelector('label b').textContent || !own.querySelector('.note').textContent || !own.querySelector('.ctl').firstChild || !document.getElementById(own.querySelector('label').htmlFor)).map(own => own.id)"); check(f"{name}: each setting has a name, a text and a field", not left, left)
    check("every setting is in one of the groups", seen == len(own.values()), seen)
    tab.do("document.getElementById('setq').focus()"); tab.type("unlikely"); tab.until("document.querySelectorAll('.row').length > 0 && document.querySelectorAll('.row').length < 9"); check("search finds by the texts", tab.do("!!document.getElementById('row-top-p')"))
    tab.do("document.getElementById('setq').select()"); tab.type("log-level"); tab.until("!!document.getElementById('set-log-level')"); check("one that was typed is locked, with the reason", tab.do(field("log-level") + ".disabled") and "command" in tab.do(row("log-level") + ".innerText"))
    tab.do("document.getElementById('setq').select()"); tab.type("nonsense"); tab.until("document.body.innerText.includes('No setting is like that')")
    tab.click("document.querySelector('#groups .g')"); tab.until("!!document.querySelector('.pre')"); text = tab.do(row("temp") + ".innerText"); check("where a value comes from", "saved" in text and "automatic: 1" in text and tab.do(field("ctx-size") + ".placeholder") == "262,144, or what fits", text)

    # Changes, in one bar.
    put("temp", "3"); check("a value that can't be is told at once, and can't be saved", "From 0 to 2" in tab.do(row("temp") + ".innerText") and tab.do(f"[...{bar}.querySelectorAll('button')].filter(own => own.disabled).length") == 2 and tab.do("document.activeElement.id") == "set-temp", tab.do(bar + "?.innerText"))
    put("temp", "0.8"); put("threads", "4"); tab.click("document.querySelectorAll('.pre button')[2]"); tab.until(bar + ".textContent.includes('3 changes')"); tab.press("Review"); tab.until(bar + ".textContent.includes('blocks 0 to 17')"); text = tab.do(bar + ".innerText")
    check("Review shows the old and the new values, and what goes where", all(word in text for word in ("Creativity", "0.5 → 0.8", "6 → 4", "Long chats → Small")) and own.asked[-1] == dict(changes=dict(temp="0.8", threads="4", use="small"), dry=True), (text, own.asked[-1]))
    tab.click(row("threads") + ".querySelector('.meta button')"); tab.until(bar + ".textContent.includes('2 changes')"); check("one change can be undone", tab.do(field("threads") + ".value") == "6"); tab.press("Discard"); tab.until(f"!{bar}"); check("or all", tab.do(field("temp") + ".value") == "0.5" and own.saved == {"temp": "0.5", "threads": "6"})
    tab.press("Back to automatic", row("temp")); tab.until("!!" + bar); check("a saved one can become automatic again", tab.do(field("temp") + ".value") == "1"); tab.press("Only save"); tab.until("document.body.innerText.includes('wait for the next start')"); check("saving without a restart says so", own.saved == {"threads": "6"} and own.asked[-1] == dict(changes=dict(temp=None)) and own.restarts == 0, own.asked[-1])
    put("ctx-size", "1048576"); tab.press("Save and restart"); tab.until(bar + ".textContent.includes('fit')"); check("the server's refusal is shown as text, and nothing is lost", "<b>here</b>" in tab.do(bar + ".innerText") and tab.do(field("ctx-size") + ".value") == "1048576" and own.restarts == 0); tab.press("Discard")
    tab.press("Show as a file"); tab.until("!!document.querySelector('dialog[open] pre')"); check("the file", "threads = 6" in tab.do("document.querySelector('dialog[open] pre').textContent")); tab.key("Escape"); tab.until("!document.querySelector('dialog[open]')")

    # The restart.
    put("threads", "4"); tab.press("Save and restart"); tab.until("document.body.innerText.includes('Running answers are finished first')"); tab.until("document.body.innerText.includes('Loading Qwen4-35B-A3B with the new settings')"); check("meanwhile nothing can be changed twice", tab.do(f"!{bar}"))
    tab.until(f"!document.querySelector('.wait') && {field('threads')}.value === '4'"); check("it comes back with the new settings", own.restarts == 1 and own.running == {"threads": "4"}, own.running)
    put("port", "9"); tab.press("Save and restart"); tab.until("document.body.innerText.includes('The server has a new address')"); check("a new address comes as a link with the code", tab.do("document.querySelector('.wait a').getAttribute('href')") == f"http://127.0.0.1:9/#settings={own.code}")
    tab.until("document.body.innerText.includes('did not work')"); text = tab.do("document.getElementById('notes').innerText"); check("what went wrong is told, as text, and the change can be put right", "port 9 is taken <img" in text and tab.do(field("port") + ".value") == "9" and tab.do("window.hurt === undefined") and own.saved == {"threads": "4"}, text); tab.press("Discard")
    tab.press("Set a key"); tab.until("!!document.querySelector('dialog[open] #newkey')"); tab.press("Make one up", "document.querySelector('dialog[open]')"); made = tab.do("document.getElementById('newkey').value"); tab.press("Use this key"); tab.until("!!" + bar); tab.press("Review"); check("a new key isn't shown again", made.startswith("rs-") and made not in tab.do("document.documentElement.outerHTML") and "a new key" in tab.do(bar + ".innerText"), tab.do(bar + ".innerText"))
    tab.press("Save and restart"); tab.until(f"!document.querySelector('.wait') && {row('api-key-file')}.innerText.includes('A key is set')"); check("the page goes on with the new key", state.key == made and tab.do("!document.querySelector('dialog[open]')") and made not in tab.do("JSON.stringify([{ ...sessionStorage }, { ...localStorage }])"))

    # Keys only, and the search over everything.
    tab.key("k", ctrl=True); tab.until("document.getElementById('pal').open"); tab.type("processor threads"); tab.key("Enter"); tab.until("document.getElementById('setq').value === 'threads'"); check("Ctrl+K finds a setting", True)
    tab.do("document.activeElement.blur()"); tab.key("/"); check("/ goes to the search", tab.do("document.activeElement.id") == "setq"); tab.do("document.getElementById('setq').select()"); tab.type("close-thoughts"); tab.until("!!" + field("close-thoughts")); tab.do(field("close-thoughts") + ".focus()"); tab.key(" "); check("the space bar turns a switch, which keeps the focus", tab.until("!!" + bar) and tab.do(field("close-thoughts") + ".checked && document.activeElement.id === 'set-close-thoughts'"), tab.do("document.activeElement.outerHTML")); seen = []
    for _ in range(8): tab.key("Tab"); seen.append(tab.do("(() => { const own = document.activeElement; if (own === document.body) return ['', true]; const look = getComputedStyle(own); return [own.textContent.slice(0, 20) || own.id, look.outlineStyle !== 'none' || look.boxShadow !== 'none']; })()"))
    check("each stop of Tab can be seen, and the bar is among them", all(own[1] for own in seen) and "Save and restart" in [own[0] for own in seen], seen); tab.press("Discard")
    own.code = "f" * 32; tab.press("Chat"); tab.press("Settings"); tab.until("document.body.innerText.includes('Go to the terminal')"); check("the code of an old start is forgotten", tab.do("sessionStorage.length") == 0)
    is_quiet("settings", tab, root, but=("ERR_EMPTY_RESPONSE", "ERR_CONNECTION", "403", "400", "401")); tab.close(); server.shutdown()

    # A start with flags, and one with several models.
    state = State(); state.settings.kind = "flags"; server, root = serve(state); tab = browser.tab(f"{root}/#settings={state.settings.code}"); tab.until("!!document.getElementById('row-temp')")
    check("a start with flags is only shown, with the reason", tab.do("[...document.querySelectorAll('.row input, .row select, .row .ctl button, .pre button')].every(own => own.disabled)") and "`serve`" in tab.do("document.getElementById('notes').innerText")); tab.close(); server.shutdown()
    state = State(several=True); state.settings.kind = "several"; server, root = serve(state); tab = browser.tab(f"{root}/#settings={state.settings.code}"); tab.until("!!document.getElementById('setof')"); check("each of several models can be looked at", tab.do("[...document.getElementById('setof').options].map(own => own.textContent)") == ["one", "two"]); tab.close(); server.shutdown()


def shots(browser):
    """Pictures of each page, wide and on a phone, in both looks. None may have to be scrolled sideways."""
    state = State(); state.note(lines_of_answers()); server, root = serve(state); tab = browser.tab(root); ask(tab, "Why does this loop crash?"); ask(tab, "rich please"); ask(tab, "file please"); tab.until("document.body.innerText.includes('Slow start')"); tab.do(f"location.hash = '#settings={state.settings.code}'"); tab.until("!!document.getElementById('row-temp')"); tab.press("Chat"); check("a slow start is explained", "the file was new" not in tab.do(LAST + ".innerText"), tab.do(LAST + ".innerText"))
    for wide, high in ((1280, 800), (390, 844)):
        for dark in (False, True):
            tab.size(wide, high); tab.look(dark, still=True)
            for name in ("Chat", "Status", "Statistics", "Settings", "Connect"):
                tab.press(name); tab.until({"Settings": "!!document.getElementById('row-temp')", "Chat": "!!document.querySelector('.answer')", "Status": "document.querySelectorAll('.heat > div').length === 48", "Statistics": "!!document.querySelector('#stats .hero')", "Connect": "!!document.getElementById('steps')"}[name]); time.sleep(0.25)
                check(f"{name} at {wide} px{', dark' if dark else ''} needs no scrolling sideways", is_narrow(tab), tab.do("[...document.querySelectorAll('body *')].filter(own => own.getBoundingClientRect().right > innerWidth + 1).slice(0, 5).map(own => own.outerHTML.slice(0, 120))"))
                if "--shots" in sys.argv: tab.shoot(f"{ROOT}/logs/page/{name.lower()}-{wide}{'-dark' if dark else ''}.png")
    tab.press("Chat"); tab.press("Chats"); tab.until("document.getElementById('list').getBoundingClientRect().left >= 0"); time.sleep(0.1)
    if "--shots" in sys.argv: tab.shoot(f"{ROOT}/logs/page/list-390-dark.png")
    tab.click("document.querySelector('#found .t')"); tab.press("Chat options"); tab.until("!!document.getElementById('opts')"); check("the options fit on a phone", is_narrow(tab))
    if "--shots" in sys.argv: tab.shoot(f"{ROOT}/logs/page/options-390-dark.png")
    tab.press("Settings"); tab.until("!!document.getElementById('setq')"); check("the search fits on a phone", tab.do("document.getElementById('setq').getBoundingClientRect().right <= innerWidth && document.getElementById('chip').offsetWidth > 100"), tab.do("document.getElementById('top').innerText")); tab.press("Groups"); tab.until("document.getElementById('groups').getBoundingClientRect().left >= 0"); time.sleep(0.1)
    if "--shots" in sys.argv: tab.shoot(f"{ROOT}/logs/page/groups-390-dark.png")
    tab.click("[...document.querySelectorAll('#groups .g')][3]"); tab.until("!!document.getElementById('more')"); tab.click("document.getElementById('more')"); field = "document.getElementById('set-cache-gib')"; tab.do(f"({field}).focus()"); tab.type("5"); tab.until("!!document.getElementById('save')"); tab.press("Review"); tab.until("document.getElementById('save').textContent.includes('blocks 0')")
    for wide, high in ((390, 844), (1280, 800)):
        for dark in (True, False):
            tab.size(wide, high); tab.look(dark, still=True); time.sleep(0.2); check(f"changes at {wide} px{', dark' if dark else ''} need no scrolling sideways", is_narrow(tab))
            if "--shots" in sys.argv: tab.shoot(f"{ROOT}/logs/page/changes-{wide}{'-dark' if dark else ''}.png")
    is_quiet("pictures", tab, root); tab.close(); server.shutdown()


policy(); browser = Browser()
try:
    with tempfile.TemporaryDirectory() as folder:
        only = [own for own in sys.argv[1:] if not own.startswith("-")]
        for name, work in (("talk", lambda: talk(browser, folder)), ("broken", lambda: broken(browser)), ("hostile", lambda: hostile(browser)), ("several", lambda: several(browser)), ("locked", lambda: locked(browser)), ("pages", lambda: pages(browser)), ("stats", lambda: stats(browser)), ("settings", lambda: settings(browser)), ("shots", lambda: shots(browser))):
            if not only or name in only: part(name, work)
finally: browser.close()
print("all right" if not bad else f"{bad} FAILED"); sys.exit(bool(bad))
