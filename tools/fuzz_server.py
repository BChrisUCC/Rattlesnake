#!/usr/bin/env python3
"""Sends damaged requests to a running server. It has to answer each with a status or close, and work as before afterwards.
Usage: fuzz_server.py PROGRAM MODEL COUNT [more options for the program]"""
import json, random, socket, subprocess, sys, time
PORT = 18081; random.seed(1); seen = {}; bad = 0
COUNT = int(sys.argv[3])
server = subprocess.Popen([sys.argv[1], '-m', sys.argv[2], '--serve', '--port', str(PORT), *sys.argv[4:]], stderr=subprocess.PIPE, text=True)
for line in server.stderr:
    if 'listening' in line: break
else: sys.exit('the server ended')
import threading; threading.Thread(target=server.stderr.read, daemon=True).start()
question = {'messages': [{'role': 'user', 'content': 'Say hi. \u00e4\U0001f600'}], 'max_tokens': 2, 'temperature': 0.5, 'top_p': 0.9, 'stop': ['a', 'b'], 'stream': True, 'seed': 3}
def whole(path, body, extra=b''):
    return b'POST %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n%sContent-Length: %d\r\n\r\n' % (path, PORT, extra, len(body)) + body
def ask(data):
    s = socket.create_connection(('127.0.0.1', PORT)); s.settimeout(60); out = b''
    try:
        # Closing this side means to leave, so it only happens where the server waits for more of a damaged request.
        s.sendall(data); s.settimeout(2)
        try: out = s.recv(65536)
        except TimeoutError: s.shutdown(socket.SHUT_WR)
        s.settimeout(60)
        while part := s.recv(65536): out += part
    except (ConnectionResetError, BrokenPipeError): pass
    finally: s.close()
    return out
BODIES = {b'/v1/chat/completions': dict(question, n=2, logprobs=True, top_logprobs=2, logit_bias={'5': -3}, presence_penalty=1, thinking_token_budget=1), b'/v1/messages': question,
          b'/v1/completions': {'prompt': ['One, two,', [5, 6]], 'max_tokens': 2, 'logprobs': 1}, b'/v1/messages/count_tokens': question, b'/tokenize': {'content': 'a \u00e4'}, b'/detokenize': {'tokens': [5, 600]},
          b'/v1/responses': {'instructions': 'x', 'input': [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'Hi'}]}, {'type': 'reasoning', 'content': [{'type': 'reasoning_text', 'text': 'b'}]}, {'type': 'function_call', 'call_id': 'c', 'name': 'f', 'arguments': '{"a": 1}'},
                                     {'type': 'function_call_output', 'call_id': 'c', 'output': 'd'}], 'tools': [{'type': 'function', 'name': 'f', 'parameters': {}}], 'max_output_tokens': 2, 'stream': True}}
def damage(data):
    data = bytearray(data)
    for _ in range(random.choice((1, 1, 3, 10))):
        at = random.randrange(len(data) + 1); kind = random.randrange(4)
        if kind == 0 and at < len(data): data[at] = random.randrange(256)
        elif kind == 1: del data[at:at + random.randrange(1, 30)]
        elif kind == 2: data[at:at] = random.choice((b'\r\n', b'\0', b'{', b'[' * 100, b'"', b'\\u', b'\\ud800', b'-', b'1e999', b'99999999999999999999', b'\xff', b': ', b'null'))
        else: data[at:at] = data[at:at + random.randrange(1, 50)]
    return bytes(data)
before = ask(b'GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n')
begun = time.time()
for i in range(COUNT):
    path = random.choice(list(BODIES)); body = json.dumps(BODIES[path]).encode()
    # Half of them have a whole head, so that the damage gets to the JSON and the fields.
    data = whole(path, damage(body)) if i % 2 else damage(whole(path, body))
    out = ask(data); status = out[9:12].decode(errors='replace') if out.startswith(b'HTTP/1.1 ') else 'closed' if not out else 'other'
    seen[status] = seen.get(status, 0) + 1
    if status == 'other' or server.poll() is not None: bad += 1; print('FAILED', i, data[:300], out[:100])
    if server.poll() is not None: break
ok = server.poll() is None and b'"status":"ok"' in ask(b'GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n') and b' 200 ' in ask(whole(b'/v1/messages', json.dumps(question).encode()))[:20]
print(seen, f'{time.time() - begun:.0f} s'); server.terminate(); server.wait()
print('the server still answers' if ok and not bad else 'FAILED'); sys.exit(not ok or bool(bad))
