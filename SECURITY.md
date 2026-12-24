# Security

**Status: v1.0 + post-v1.0 (2026-12-23).** `tools/check_server.py` checks the rules for the network on the running server,
`tools/check_tools.py` checks OpenAI/Anthropic tool-calling validation and refusals,
`tools/check_features.py` checks the API key, that a client that leaves doesn't keep the model busy, and that unsupported fields are refused,
`tools/fuzz_server.py` sends it damaged requests, and `tools/check_bad_models.py` gives the program damaged model files.

- **Research preview.** Rattle and AnTT are unaudited, and may have soundness holes. Don't expose this engine to a
  network or to untrusted users on the strength of its proofs. See `TRUST.md`.
- **Network:** the server only binds to this computer, and refuses any other address. It refuses a `Host` or `Origin` that
  isn't local (against DNS rebinding and web pages), heads over 16 KiB, bodies over 16 MiB, JSON nested deeper than 64,
  and more than 32 connections. It never fetches a URL. Without `--api-key-file` any local user can connect. With it, each path but
  `/health` and the live page (`/`, `/page`), which has no numbers in it, needs one of the keys, which are compared in a time that doesn't tell where they differ. The connection is not encrypted.
- **Model files are untrusted input.** The parser refuses truncated, overlapping, out-of-range or oversized headers
  before it allocates, and names any unsupported quant type. Parsers get proofs and fuzzing.
- **Chat input and tool payloads are untrusted text.** They must never turn into control tokens. Qwen4's official encoder and
  NemoChonk's Tekken encoder separate control tokens from data, and Muse Glimmer's format breaks up `<|` in them as its template does; the names of declared tools and in `tool_choice` are restricted to `[A-Za-z0-9_.-]{1,128}` and
  duplicates are rejected (names in earlier calls aren't checked, and are written as data); tool declarations, tool arguments, and tool results are parsed through the AnTT-proven
  `engine/json` parser (nesting cap 64) and serialized as data text rather than control tokens.
  `strict: true` tool schemas are compiled through the AnTT-proven `engine/grammar` crate with hard caps (depth 32,
  nodes 4096, stack 64, cursors 64, branches 32; local `#/$defs/`/`#/definitions/` refs only, no remote `$ref`).
  A schema with a limit that the grammar can't hold the model to, such as `maxLength`, is refused.
  The server does not execute tools locally — it only parses and returns structured tool-call requests to the client.
  The exception is on purpose: `/v1/completions` takes a prompt of token numbers, which can be control tokens.
- **Chats on the disk (`--cache-disk`, off by default)** are not encrypted: a file has the tokens of a chat, which anybody who can read it can
  turn back into text, and what the model remembers of it. The folder is made with mode 0700 and the files with 0600. A folder that others can
  look into is refused. Deleted files aren't overwritten. When they are read, they are untrusted input: all lengths are compared with the file's size and with
  what the model expects before memory is taken, the tokens are compared one by one, and a damaged file is ignored. The checksum finds damage and
  not forgery, so somebody who can write to the folder can change what the model remembers. Only files with our names and our first 8 bytes are deleted.
- **The live page** is one text in the program and names no other address. Its `Content-Security-Policy` allows only its own script and style, by a new random
  number each time, and requests only to this server. It writes all it gets as text, never as HTML, and keeps the key only in its own memory. `/numbers` and `/experts` have no text of a request.
- **Logs:** `--log-file` has no prompts, answers or keys. `--log-prompts` (off by default, with a warning at the start) has all prompts and answers as plain text. The server's own keys are
  replaced in it, but other secrets that somebody writes into a prompt aren't. Both files get mode 0600.
- **The report of a crash** (mode 0600) has the flags without the texts among them, the names of the model files, the cards, the memory and the last 50 lines of the log. The message of a panic is cut before a
  value that it would print. Nothing sends it anywhere.
- **Foreign code:** CUDA and the C shim can break every guarantee. All lengths, alignments and budgets are checked in
  Rattle before a call.
- **Unproved builds** (`--unproved`, `proved = False`) don't check bounds or overflow at all. Use them for speed tests
  and never on untrusted input.
- **No `seccomp`:** Rattle's model refuses that call, so sandboxing has to come from outside, such as systemd.

The repository is public, but there is no contact for reports yet.
