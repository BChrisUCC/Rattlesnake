#!/usr/bin/env python3
"""Talks to a running server through Unsloth Studio's own client code, the way a connection of the type llama.cpp or Custom does.
Run it with Unsloth's Python, from its `backend` folder in the environment: check_unsloth.py [ADDRESS]"""
import asyncio, json, os, sys, tempfile, time
os.environ['UNSLOTH_STUDIO_HOME'] = tempfile.mkdtemp()  # so that nothing of the real one is touched
sys.path.insert(0, os.environ.get('UNSLOTH_BACKEND') or os.path.expanduser('~/.unsloth/studio/unsloth_studio/lib/python3.13/site-packages/studio/backend'))
from core.inference.external_provider import ExternalProviderClient
from core.inference.providers import validate_provider_base_url
address = validate_provider_base_url(sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8080/v1'); bad = 0
def check(name, ok, seen=''):
    global bad; bad += not ok; print('ok    ' if ok else 'FAILED', name, '' if ok else str(seen)[:400], flush=True)
async def ask(client, model, messages, **more):
    text = thoughts = ''; usage = error = end = None; tool_calls = []; start = time.time(); first = None
    async for line in client.stream_chat_completion(messages=messages, model=model, **more):
        if not line.startswith('data:') or line[5:].strip() == '[DONE]': continue
        data = json.loads(line[5:]); error = data.get('error') or error; usage = data.get('usage') or usage
        for choice in data.get('choices') or []:
            delta = choice.get('delta') or {}; text += delta.get('content') or ''; thoughts += delta.get('reasoning_content') or ''; end = choice.get('finish_reason') or end
            if delta.get('tool_calls'): tool_calls.extend(delta['tool_calls'])
            if first is None and (delta.get('content') or delta.get('reasoning_content') or delta.get('tool_calls')): first = time.time() - start
    return dict(text=text, thoughts=thoughts, tool_calls=tool_calls, usage=usage, error=error, end=end, first=first, all=time.time() - start)
async def main():
    for kind in ('llama_cpp', 'custom'):
        client = ExternalProviderClient(provider_type=kind, base_url=address, api_key='')
        models = await client.list_models(); check(f'{kind}: lists one model, by one name or two: {[m.get("id") for m in models]}', len(models) in (1, 2), models); model = models[0]['id']; nemo = 'Nemo' in model
        window = await client.served_context_window(model); check(f'{kind}: sees the longest chat: {window}', bool(window), window)
        chat = [{'role': 'system', 'content': 'You are brief.'}, {'role': 'user', 'content': 'What is the capital of Italy? One word.'}]
        usual = dict(temperature=0.6, top_p=0.95, max_tokens=2048, top_k=20, min_p=0.0, repetition_penalty=1.0)
        a = await ask(client, model, chat, enable_thinking=True, **usual); check(f'{kind}: answers with thoughts, first words after {a["first"] or 0:.2f} s', 'Rome' in a['text'] and a['thoughts'] and a['end'] == 'stop' and not a['error'], a)
        check(f'{kind}: gets the counts of tokens', bool(a['usage']) and a['usage']['completion_tokens'] > 0, a)
        a = await ask(client, model, chat, enable_thinking=False, **usual); off = kind == 'llama_cpp' and not nemo
        check(f'{kind}: thinking switched off ' + ('works' if off or not a['thoughts'] else 'has no effect, as in older versions of Unsloth'), 'Rome' in a['text'] and not (off and a['thoughts']) and not a['error'], a)
        for effort in ('low', 'high'):
            a = await ask(client, model, chat, enable_thinking=True, reasoning_effort=effort, **usual); check(f'{kind}: effort {effort}', 'Rome' in a['text'] and not a['error'], a)
        chat += [{'role': 'assistant', 'content': 'Rome'}, {'role': 'user', 'content': [{'type': 'text', 'text': 'And of France? One word.'}]}]
        a = await ask(client, model, chat, **usual); check(f'{kind}: a second turn', 'Paris' in a['text'] and not a['error'], a)
        tool = [{'type': 'function', 'function': {'name': 'web_search', 'description': 'Searches the web', 'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'}}, 'required': ['query']}}}]
        a = await ask(client, model, chat + [{'role': 'user', 'content': 'Use the web_search tool to search for Rattle language.'}], tools=tool, **usual)
        check(f'{kind}: tools accepted ({len(a["tool_calls"])} call(s))', not a['error'] and (bool(a['tool_calls']) or bool(a['text'])), a)
        await client.close()
asyncio.run(main()); print('FAILED' if bad else 'all checks pass'); sys.exit(bool(bad))
