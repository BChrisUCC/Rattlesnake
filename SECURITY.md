# Security

**Status: v1.0 + post-v1.0 (2026-12-24).** `tools/check_server.py` checks the rules for the network on the running server,
`tools/check_tools.py` checks OpenAI/Anthropic tool-calling validation and refusals,
`tools/check_features.py` checks the API key, that a client that leaves doesn't keep the model busy, and that unsupported fields are refused,
`tools/check_chats.py`, `check_answers.py`, `check_shapes.py` and `check_router.py` check saved chats, kept answers, fixed shapes and the server for several models,
`tools/fuzz_server.py` sends it damaged requests, and `tools/check_bad_models.py` gives the program damaged model files.

- **Research preview.** Rattle and AnTT are unaudited, and may have soundness holes. Don't expose this engine to a
  network or to untrusted users on the strength of its proofs. See `TRUST.md`.
- **Network:** the server only binds to this computer, and refuses any other address. It refuses a `Host` or `Origin` that
  isn't local (against DNS rebinding and web pages), save for an `Origin` that `--allow-origin` names, heads over 16 KiB, bodies over 64 MiB, JSON nested deeper than 64,
  and more than 32 connections. It never fetches a URL. Without `--api-key-file` any local user can connect. With it, each path but
  `/health` and the live page (`/`, `/page`), which has no numbers in it, needs one of the keys, which are compared in a time that doesn't tell where they differ. The connection is not encrypted. The key can also come from the environment variable `RATTLENODE_API_KEY`,
  so that it isn't seen in the list of programs.
- **Allowed origins (`--allow-origin NAME`, none by default):** a request with exactly this `Origin` passes as one of this computer's own pages does, and
  its answer gets the CORS headers that let the page read it, also with `--models`. The text is compared byte by byte: there are no wildcards, `null` is refused, and a name
  that no browser could send is refused at the start. The check of `Host` and the binding to this computer stay, so other computers are still locked out, and a
  website still can't have its own name point here. With `--api-key-file` such a page needs the key too; only the question that a browser asks first (`OPTIONS`) is answered without it, and
  that answer has nothing but headers. Cookies are never allowed. An allowed page may do all that a program on this computer may: ask, read `/numbers`, list and delete saved chats. So a name of a
  website trusts all of that site, and `tauri://localhost` isn't Jan's alone: every app that is built with Tauri sends it on Linux and macOS. Together with a key, only the one that knows it gets in.
- **Files for `--steer` and `--lora` are untrusted input** too. They go through the same parser, and names, shapes and numbers that don't fit the model, or aren't finite, are refused. They are only named at the start,
  never by a request. A client can change how much they count, for itself (`steer` and `lora` in a request) or for all (`POST /steer`, `POST /lora-adapters`), with the same key as for answers.
  The same goes for `when_refused` in a request and `POST /when-refused`. With it, a request can take up to four times the work of a normal one, with `auto` the normal answer and at most three more tries, and with `auto careful` the normal answer, and at most twice three beginnings of 48 tokens with their thoughts, each with a short question to the model. `auto careful` asks the model about at most four more sentences behind the beginning that turn out to be no refusal. `auto` asks it nothing: a small network in the program reads the sentence, the one before and the user's last message, on this computer, and keeps none of them. A question about an answer has the user's last message and the end of the answer in it, and nothing of it is kept. A text whose last message was read under other settings than the chat before it is marked as such, so that no other request goes on from it. `auto` reads 64 short prompts of the program once for a model, for whoever is refused first, and writes two files into the user's cache folder. Nothing of a chat is in it. `--refusal-list` and `--refusal-signal` are only named at the start, and a list may stand for 20,000 openings at most.
- **Model files are untrusted input.** The parser refuses truncated, overlapping, out-of-range or oversized headers
  before it allocates, and names any unsupported quant type. Parsers get proofs and fuzzing.
- **Chat input and tool payloads are untrusted text.** They must never turn into control tokens. Qwen4's official encoder and
  NemoChonk's Tekken encoder separate control tokens from data, and Muse Glimmer's format breaks up `<|` in them as its template does; the names of declared tools and in `tool_choice` are restricted to `[A-Za-z0-9_.-]{1,128}` and
  duplicates are rejected (names in earlier assistant calls are checked with the same rule too); tool declarations, tool arguments, and tool results are parsed through the AnTT-proven
  `engine/json` parser (nesting cap 64) and serialized as data text rather than control tokens.
  Schemas, patterns, GBNF grammars and structural tags are compiled through the AnTT-proven `engine/grammar` crate with hard caps
  (depth 96, 32,768 nodes, stack 256, 512 cursors, 512 branches; patterns nest at most 32 deep and repeat at most 2,000 times; a grammar
  nests at most 32 deep and has at most 2,048 rules). References stay inside the schema, so nothing is fetched.
  A schema with a limit that the grammar can't hold the model to, such as `multipleOf`, is refused.
  The server does not execute tools locally — it only parses and returns structured tool-call requests to the client.
  With `--chat-template`, the proved `engine/template` renders the template, with limits on steps, depth and output, and only marks that the template
  itself wrote become control tokens. Text from messages, tools and `chat_template_kwargs` can't. A request can't set `messages`, `tools`,
  `add_generation_prompt`, `enable_thinking`, `reasoning_effort` or `preserve_thinking` through `chat_template_kwargs`, nor a name that ends in `_token`,
  whose text would count as the template's. The template file and the model's own template are chosen on the command line only.
  The exception is on purpose: `/v1/completions` takes a prompt of token numbers, which can be control tokens.
- **Chats on the disk (`--cache-disk`, off by default)** are not encrypted: a file has the tokens of a chat, which anybody who can read it can
  turn back into text, and what the model remembers of it. The folder is made with mode 0700 and the files with 0600. A folder that others can
  look into is refused. Deleted files aren't overwritten. When they are read, they are untrusted input: all lengths are compared with the file's size and with
  what the model expects before memory is taken, the tokens are compared one by one, and a damaged file is ignored. The checksum finds damage and
  not forgery, so somebody who can write to the folder can change what the model remembers. Only files with our names and our first 8 bytes are deleted.
- **Saved chats (`--save-chats`, `--prompt-cache`, off by default)** are not encrypted either, and have the same kind of files: mode 0600, a folder
  that others can look into is refused, written beside and then renamed, with a checksum, and checked as above when read. A name has 1 to 128 of
  `A-Z a-z 0-9 . _ -` and doesn't start with a dot, so it can't leave the folder. A file that isn't ours is never written over. `--prompt-cache` takes
  any path, given on the command line only.
- **`cache_salt`** (1 to 1,024 bytes) parts clients: what was read with a salt is only used for, listed to, loaded by and deleted by requests with
  the same one, in RAM, on the disk and in saved chats. Only its SHA-256 hash is kept. It is no access control: all clients use the same keys.
  `erase` (and `/reset_prefix_cache`) empties what is known for everybody.
- **`--starts FILE`** (off by default) keeps the system prompts and tools of the last 3 kinds of chats, without encryption, in a file that only you can read.
- **Kept answers of the Responses form** are only in RAM (`--keep-answers`). They are not parted by salt or key: anybody who may use the server and
  knows an id can read, go on from or delete an answer. The ids end with 64 random bits, so they can't be guessed.
  `store: false` keeps nothing.
- **Embeddings and reranking:** they are there only with `--embeddings` and `--rerank`, with the same rules for `Host`, `Origin`, keys and bodies. A request has at most 2,048 texts or
  documents, each no longer than the model reads. The model gets 32 at a time, one request after the other, and stops between them once the client has left. Unknown token numbers
  are refused, and what the model gives is checked for its count and for numbers that aren't finite. `--log-prompts` doesn't have these texts.
- **Several models (`--models`):** the router starts its own program once for each loaded model, listening on 127.0.0.1 on a port that Linux
  chooses, with a fresh random key of 128 bits that goes in its environment. A client's keys are not passed on. The router checks `Host`, `Origin`
  and keys as the server does, with the same limits on bodies and connections. A program that doesn't end in time is killed with its group. The
  C code that starts it passes on no open files but its input and errors. The settings file (at most 1 MiB) is trusted: it says which files and
  flags are used.
- **Pictures:** they are read only with `--mmproj`, by the proved `engine/pictures`. They have to be in the request (base64): the server opens no address and no file for a client. At most 50 million pixels each,
  and 64 pictures or pairs of video frames in a request. A picture's tokens come from the SHA-256 of its pixels, so remembered text is never used for another picture.
- **Servers on this computer (`status`, `stop`, `logs`):** each server leaves a file in `~/.local/state/rattlenode/servers` (folder 0700, files 0600) with its number, address and model, and no key.
  `stop` only signals a program that still has the number and the time of its beginning from that file, through a handle (`pidfd`), so a number that was given again hits nobody else.
  `serve NAME` keeps its log beside it, without prompts, answers or keys.
- **The page's settings:** `/settings` and `/restart` need the code of this start (128 random bits, header `X-Settings-Code`) besides the API key, and refuse apps let in with `--allow-origin`. The code is in the link that `serve` prints
  in the terminal, and in `~/.local/state/rattlenode/settings-link-PORT` (0600). The page keeps it in the tab's `sessionStorage`. Keys are never sent to the page. A new key gets a file of its own (0600).
- **Statistics:** `serve` keeps numbers and the names of the model and the app for each answer in `~/.local/state/rattlenode/stats` (folder 0700, files 0600, at most 64 MiB), never text, paths or keys. `config set count-answers no` stops it, and
  `stats clear` deletes them. Pages let in with `--allow-origin` can read them, but not delete them.
- **Downloads (`pull`):** nothing is loaded without that command or a yes. The program starts `curl` directly, not through a shell, with `-q` (no settings of the user's), only over HTTPS also after
  redirects, and with a limit on the size. `HF_ENDPOINT` can name another HTTPS address, or a plain one on this computer. No token is sent, so projects that need a login are refused.
  The three known models have their version, sizes and SHA-256 checksums in the program. For other projects they come from Hugging Face, so they only show a broken download, not a harmful file.
  Paths and checksums from there may only have plain letters, and no part that begins with a dot. A file gets its place after `sha256sum` agreed.
- **`connect claude-code`** changes one file of another program, `~/.claude/settings.json`, only when it is typed and after four tries with the server. It keeps a copy, writes the file as a whole, and `--undo` gives the same bytes back.
  A file that isn't plain JSON stays as it is. If `RATTLENODE_API_KEY` is set, the key is written into that file, since Claude Code can't take it from elsewhere there. A new file is only readable for its user.
- **The settings file** (`~/.config/rattlesnake/settings.ini`) is the user's own, like a shell's: whoever can write it chooses how the program starts. Keys belong in a file of their own (`api-key-file`).
- **The page** is one text in the program and names no other address. Its `Content-Security-Policy` allows only its own script and style, by a new random
  number each time, and requests only to this server, and pictures only from the browser's own memory (`blob:`), for those that the user added. It writes all it gets as text, never as HTML, and keeps the key only in its own memory.
  Chats are stored unencrypted in the browser (IndexedDB). Another program that later uses the same address and port could read them. Temporary chats are never stored. `/numbers` and `/experts` have no text of a request.
- **Logs:** `--log-file` has no prompts, answers or keys. `--log-prompts` (off by default, with a warning at the start) has all prompts and answers as plain text. The server's own keys are
  replaced in it (including JSON-escaped `\/` forms), but other secrets that somebody writes into a prompt aren't. Both files get mode 0600.
- **The report of a crash** (mode 0600) has the flags without the texts among them, the names of the model files, the cards, the memory and the last 50 lines of the log. The message of a panic is cut before a
  value that it would print. Nothing sends it anywhere.
- **Foreign code:** CUDA and the C shim can break every guarantee. All lengths, alignments and budgets are checked in
  Rattle before a call.
- **Unproved builds** (`--unproved`, `proved = False`) don't check bounds or overflow at all. Use them for speed tests
  and never on untrusted input.
- **No `seccomp`:** Rattle's model refuses that call, so sandboxing has to come from outside, such as systemd.

The repository is public, but there is no contact for reports yet.
