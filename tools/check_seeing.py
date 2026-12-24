#!/usr/bin/env python3
"""Asks a server with a picture part about drawn pictures whose content is known, in every form of request.

Usage: tools/check_seeing.py RATTLENODE MODEL.gguf MMPROJ.gguf [--thinks] [--no-video] [MORE OPTIONS OF THE SERVER]

--thinks is for a model that always thinks (Muse Glimmer and NemoChonk), --no-video for one that sees only pictures (NemoChonk).
"""
import base64, json, struct, subprocess, sys, time, urllib.error, urllib.request, zlib

PORT = 8104
bad = 0


def say(good, text):
    global bad
    bad += not good
    print(("ok     " if good else "FAILED ") + text, flush=True)


# 5 x 7 dots of the letters that are drawn.
LETTERS = {
    "R": "11110 10001 10001 11110 10100 10010 10001", "I": "01110 00100 00100 00100 00100 00100 01110", "V": "10001 10001 10001 10001 10001 01010 00100",
    "E": "11111 10000 10000 11110 10000 10000 11111", "4": "00010 00110 01010 10010 11111 00010 00010", "7": "11111 00001 00010 00100 01000 01000 01000",
    "2": "01110 10001 00001 00010 00100 01000 11111", "9": "01110 10001 10001 01111 00001 00010 01100",
}


class Drawing:
    def __init__(self, width, height, ground=(255, 255, 255)):
        self.width, self.height = width, height
        self.rows = [bytearray(bytes(ground) * width) for _ in range(height)]

    def box(self, x, y, w, h, color):
        for row in self.rows[y:y + h]: row[3 * x:3 * (x + w)] = bytes(color) * w
        return self

    def disc(self, x, y, r, color):
        for dy in range(-r, r + 1):
            half = int((r * r - dy * dy) ** 0.5)
            self.box(x - half, y + dy, 2 * half + 1, 1, color)
        return self

    def text(self, x, y, size, text, color=(0, 0, 0)):
        for letter in text:
            for j, line in enumerate(LETTERS[letter].split()):
                for i, dot in enumerate(line):
                    if dot == "1": self.box(x + i * size, y + j * size, size, size, color)
            x += 6 * size
        return self

    def png(self):
        def chunk(kind, data): return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        head = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + bytes(row) for row in self.rows))) + chunk(b"IEND", b"")


def ask(path, body):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as answer: return answer.status, json.load(answer)
    except urllib.error.HTTPError as error: return error.code, json.loads(error.read())


RED, GREEN, BLUE, YELLOW = (220, 20, 20), (20, 160, 40), (20, 40, 220), (250, 220, 0)
SHAPES = Drawing(640, 384).disc(140, 190, 90, RED).box(400, 100, 180, 180, BLUE).png()
SWAPPED = Drawing(640, 384).disc(500, 190, 90, RED).box(60, 100, 180, 180, BLUE).png()
WORDS = Drawing(800, 320).text(60, 80, 20, "RIVER").png()
DIGITS = Drawing(640, 256).text(60, 60, 18, "4729").png()
FOUR = Drawing(512, 512).box(0, 0, 256, 256, RED).box(256, 0, 256, 256, GREEN).box(0, 256, 256, 256, BLUE).box(256, 256, 256, 256, YELLOW).png()


def url(png): return "data:image/png;base64," + base64.b64encode(png).decode()
def picture(png): return {"type": "image_url", "image_url": {"url": url(png)}}
def video(frames, **own): return {"type": "video_url", "video_url": {"url": "data:video/png;base64," + ",".join(base64.b64encode(own).decode() for own in frames), **own}}
def words(text): return {"type": "text", "text": text}


def brief(most):
    """A short answer, or a short thought if the model can't do without."""
    return {"max_tokens": 2000, "reasoning_effort": "low"} if THINKS else {"max_tokens": most, "chat_template_kwargs": {"enable_thinking": False}}


def chat(parts, **more):
    body = {"messages": [{"role": "user", "content": parts}], "temperature": 0, **brief(60), **more}
    status, answer = ask("/v1/chat/completions", body)
    if status != 200: return status, str(answer), {}
    return status, answer["choices"][0]["message"]["content"], answer


THINKS, NO_VIDEO = "--thinks" in sys.argv, "--no-video" in sys.argv
program, model, eyes, *more = [own for own in sys.argv[1:] if own not in ("--thinks", "--no-video")]


def main():
    server = subprocess.Popen([program, "-m", model, "--mmproj", eyes, "--serve", "--port", str(PORT), *more], stdout=subprocess.DEVNULL, stderr=open("logs/seeing.log", "w"))
    try:
        for _ in range(600):
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except OSError: time.sleep(0.2)
            if server.poll() is not None: sys.exit("the server ended: " + open("logs/seeing.log").read()[-500:])
        def told(name, parts, *wanted, **own):
            start = time.time()
            status, text, answer = chat(parts, **own)
            low = text.lower()
            say(status == 200 and all(word in low for word in wanted), f"{name}: {text!r}, {time.time() - start:.1f} s, {answer.get('usage', {}).get('prompt_tokens')} tokens")
            return text, answer
        side = "Which shape is on the left, and which on the right? Name the color and shape of each in one short sentence, left first."
        text, _ = told("left and right", [picture(SHAPES), words(side)], "red", "blue")
        say(text.lower().find("red") < text.lower().find("blue"), "the red circle is on the left")
        text, _ = told("the other way round", [picture(SWAPPED), words(side)], "red", "blue")
        say(text.lower().find("blue") < text.lower().find("red"), "the blue square is on the left, so known texts of another picture weren't used")
        told("a word", [picture(WORDS), words("What word is written here? Answer with the word only.")], "river")
        told("digits", [words("Read the number in this picture."), picture(DIGITS)], "4729")
        told("four corners", [picture(FOUR), words("Name the colors: top left, top right, bottom left, bottom right. Only the four words.")], "red", "green", "blue", "yellow")
        told("two pictures", [words("First:"), picture(WORDS), words("Second:"), picture(DIGITS), words("What is written in the first, and what in the second?")], "river", "4729")
        _, answer = told("again", [picture(FOUR), words("Name the colors: top left, top right, bottom left, bottom right. Only the four words.")], "red", "green", "blue", "yellow")
        known = answer["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
        say(known > 200, f"the picture was known: {known} tokens")
        talk = [{"role": "user", "content": [picture(FOUR), words("Which color is top left? One word.")]}, {"role": "assistant", "content": "Red."}, {"role": "user", "content": "And bottom right? One word."}]
        status, answer = ask("/v1/chat/completions", {"messages": talk, "temperature": 0, **brief(20)})
        say(status == 200 and "yellow" in answer["choices"][0]["message"]["content"].lower(), "a later question about the picture")

        coded = base64.b64encode(WORDS).decode()
        question = "What word is written here? Answer with the word only."
        status, answer = ask("/v1/messages", {"max_tokens": 2000, "temperature": 0, **({} if THINKS else {"thinking": {"type": "disabled"}}), "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": coded}}, words(question)]}]})
        say(status == 200 and "river" in json.dumps(answer["content"]).lower(), "Anthropic's form")
        status, answer = ask("/v1/responses", {"temperature": 0, "max_output_tokens": 2000, "input": [{"role": "user", "content": [{"type": "input_image", "image_url": url(WORDS)}, {"type": "input_text", "text": question}]}]})
        say(status == 200 and "river" in json.dumps(answer["output"]).lower(), "the Responses form")
        status, answer = ask("/api/chat", {"stream": False, **({} if THINKS else {"think": False}), "options": {"temperature": 0}, "messages": [{"role": "user", "content": question, "images": [coded]}]})
        say(status == 200 and "river" in answer["message"]["content"].lower(), "Ollama's form")

        moves = [Drawing(384, 256).disc(50 + 40 * i, 128, 36, RED).png() for i in range(8)]
        way = "In which direction does the circle move, to the left or to the right? Answer with one word."
        if NO_VIDEO: say(chat([video(moves), words(way)])[0] == 400, "a video is refused")
        else: told("a video to the right", [video(moves), words(way)], "right")
        if not NO_VIDEO: told("a video to the left", [video(moves[::-1]), words(way)], "left")
        for name, parts in {
            "a video's address": [{"type": "video_url", "video_url": {"url": "http://127.0.0.1:1/x.mp4"}}],
            "a web address": [{"type": "image_url", "image_url": {"url": "http://127.0.0.1:1/x.png"}}], "a file": [{"type": "image_url", "image_url": {"url": "file:///etc/hostname"}}],
            "no picture": [picture(b"hello")], "half a picture": [picture(WORDS[:len(WORDS) // 2])], "bad base64": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@"}}],
            **({} if THINKS or NO_VIDEO else {"a strip": [picture(Drawing(3000, 4).png())]}),
        }.items():
            status, text, _ = chat(parts + [words("What is it?")])
            say(status == 400, f"{name} is refused: {text[:150]}")
        count = lambda text: chat([words(text)], max_tokens=1)[2]["usage"]["prompt_tokens"]
        say(count("a <|image_pad|> b") > count("a b") + 3, "a typed mark for pictures stays plain text")
        status, text, _ = chat([words("Say hello.")])
        say(status == 200 and "hello" in text.lower(), "a text without pictures")
    finally:
        server.terminate()
        server.wait(60)
    print("all ok" if not bad else f"{bad} FAILED")
    sys.exit(bad > 0)


if __name__ == "__main__": main()
