#!/usr/bin/env python3
"""tools/check_openapi.py: does engine/watch/src/openapi.json describe every path and every field of a request that the code has? It reads the code,
runs nothing, and fails with a list of what is missing, or what is described and gone."""
import json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
wrong = []


def code(path): return re.sub(r"(?m)^\s*//.*$", "", open(f"{ROOT}/{path}").read())


def found(what, names, least):
    """What was found in the code. Few names mean that the code changed so that this script doesn't see them."""
    names = set(names)
    if len(names) < least: wrong.append(f"only {len(names)} {what} were found in the code, so this script has to follow a change there")
    return names


def alternatives(text): return re.findall(r'"([a-z_]+)"', text)


doc = json.load(open(f"{ROOT}/engine/watch/src/openapi.json"))
doc["paths"] |= json.load(open(f"{ROOT}/engine/watch/src/openapi_settings.json"))
schemas = doc["components"]["schemas"]


def fields(schema):
    if "$ref" in schema: schema = schemas[schema["$ref"].rsplit("/", 1)[1]]
    return set(schema.get("properties", {})).union(*(fields(own) for own in schema.get("allOf", [])))


def body(path): return fields(doc["paths"].get(path, {}).get("post", {}).get("requestBody", {"content": {"application/json": {"schema": {}}}})["content"]["application/json"]["schema"])


# The paths.
serve, router, settings = code("engine/serve/src/server.rt"), code("engine/router/src/server.rt"), code("engine/watch/src/settings.rt") + code("app/src/control.rt")
paths = {own for own in re.findall(r'"(/[a-z0-9_/.-]*)"', serve + router + settings) if not own.startswith(("/proc", "/dev/")) and (own == "/" or not own.endswith("/"))}
ollama = found("words behind /api/", (word for line in re.findall(r'\("(?:GET|POST)", ("[a-z" |]+)\) =>', serve) for word in alternatives(line)), 6)
paths |= {f"/api/{word}" for word in ollama}
kept = re.search(r'matches!\(what, ([^)]*)\)', serve)
if not kept: wrong.append("the words behind /v1/responses/{id}/ weren't found in the code")
paths |= {"/v1/responses/{id}"} | {f"/v1/responses/{{id}}/{word}" for word in alternatives(kept[1] if kept else "")}
if 'strip_prefix("/chats/")' in serve: paths.add("/chats/{name}")
found("paths", paths, 30)
for path in sorted(paths - set(doc["paths"])): wrong.append(f"{path} is in the code and not in the description")
for path in sorted(set(doc["paths"]) - paths): wrong.append(f"{path} is in the description and not in the code")

# The fields.
wishes, api, responses, turned, embed = (code(f"engine/serve/src/{name}.rt") for name in ("wishes", "api", "responses", "ollama", "embed"))
lists = {}
for name in ("ASKED", "READ", "OPENAI", "OLDER", "HARMLESS"):
    own = re.search(rf'const {name}: &str = "(.*?)";', wishes, re.S)
    lists[name] = found(f"names in {name}", own[1].replace("\\\n", " ").split() if own else [], 3)
every = lists["READ"] | lists["HARMLESS"]
wanted = {
    "/v1/chat/completions": every | lists["ASKED"] | lists["OPENAI"],
    "/v1/completions": every | lists["OLDER"] | lists["OPENAI"],
    "/v1/messages": every | lists["ASKED"] | set(re.findall(r'form == Form::Messages && name == "([a-z_]+)"', wishes)),
}
as_chat = responses[responses.index("fn as_chat"):]
wanted["/v1/responses"] = every | found("fields of Responses", re.findall(r'\bb"([a-z_]+)"(?=[^\n]*=>)', as_chat[:as_chat.index("\n}\n")]), 10) - {"prompt"}
turn = turned[turned.index("fn turn"):]
wanted["/api/chat"] = found("fields of Ollama", (name for line in re.findall(r'(?m)^            ("[a-z_" |]+)(?: if [^\n]*)? =>', turn) for name in alternatives(line)), 12)
wanted["/api/generate"] = wanted["/api/chat"]
wanted["/slots/0"] = found("fields of /slots/0", alternatives(re.search(r"let known: &\[&str\] = match action (\{.*\});", api)[1]), 8) - {"save", "restore"}
aside = api[api.index("pub fn aside("):]; aside = aside[:aside.index("\n}\n")]
split, join = aside[aside.index("Aside::Split =>"):aside.index("Aside::Prompt =>")], aside[aside.index("Aside::Join =>"):]
wanted["/tokenize"] = found("fields of /tokenize", re.findall(r'field\(body, "([a-z_]+)"', split) + alternatives(re.search(r"for name in \[(.*?)\]", split)[1]), 4)
wanted["/detokenize"] = found("fields of /detokenize", re.findall(r'field\(body, "([a-z_]+)"', join), 1)
control = serve[serve.index("fn control("):]
wanted["/v1/chat/completions/control"] = found("fields of control", re.findall(r'word\("([a-z_]+)"\)', control[:control.index("\n}\n")]), 2)
wanted["/settings"] = found("fields of /settings", re.findall(r'body\.get\(b"([a-z_]+)"\)', settings), 2)
for name, own in (("embeddings", ["/v1/embeddings"]), ("ollama_embed", ["/api/embed"]), ("rerank", ["/v1/rerank", "/v2/rerank", "/rerank"])):
    names = re.search(rf"pub fn {name}\(.*?known\(body, &\[(.*?)\]\)", embed, re.S)
    for path in own: wanted[path] = found(f"fields of {path}", alternatives(names[1] if names else ""), 5)
for path, names in wanted.items():
    own = body(path)
    for name in sorted(names - own): wrong.append(f"{path}: the field {name} is in the code and not in the description")
options = turned[turned.index("fn options"):]; options = options[:options.index("\n}\n")]
names = found("options of Ollama", (name for line in re.findall(r'(?m)^            (?:\| )?("[a-z_" |]+)', options) for name in alternatives(line)), 14)
for name in sorted(names - set(schemas["OllamaRequest"]["properties"]["options"]["properties"])): wrong.append(f"/api/chat: the option {name} is in the code and not in the description")
# Fields that the code reads from a body anywhere are described somewhere, and what is described is known to the code.
described = set().union(*(body(path) for path in doc["paths"]))
read = found("fields that are read", re.findall(r'(?:field|float|whole|truth|strings|few|reach|tokens)\(&?body, "([a-z_0-9]+)"', wishes + api + responses + turned + embed), 60)
for name in sorted(read - described): wrong.append(f"the field {name} is read by the code and not in the description")
source = wishes + api + responses + turned + embed + serve + router + settings
for name in sorted(name for name in described if not re.search(rf"\b{name}\b", source)): wrong.append(f"the field {name} is in the description and not in the code")

# The description itself.
ids = [own["operationId"] for path in doc["paths"].values() for own in path.values()]
if len(ids) != len(set(ids)): wrong.append("two operations have the same operationId")
for name in re.findall(r'"\$ref": "([^"]*)"', json.dumps(doc)):
    if name not in {f"#/components/{kind}/{own}" for kind in ("schemas", "responses") for own in doc["components"][kind]}: wrong.append(f"{name} leads nowhere")

if wrong: raise SystemExit("\n".join(wrong))
print(f"OK: {len(paths)} paths and {len(described)} fields of requests are described")
