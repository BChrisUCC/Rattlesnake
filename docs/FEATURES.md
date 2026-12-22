# Basic features

What programs expect from an inference engine, and where Rattlesnake stands. As of 2026-12-22, from reading the code beside the documentation of llama.cpp's server, vLLM and OpenAI's API. The rule: a field works and has a check, or it is refused with a clear message. None is ignored silently.

## Works
Command line and server, OpenAI's chat and completion forms and Anthropic's messages (whole or streamed), thoughts, tool calls with schemas, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `seed`, stop texts, token counts in answers, `/health`, `/metrics`, `/v1/models`, remembered chats in RAM, drafting by text lookup (`--draft ngram`).

Step 1, done on 2026-12-22 and checked by `tools/check_features.py`:
- The model stops when a client leaves, also while it waits, while its prompt is read, and in an unstreamed answer. The chat's last mark stays good.
- A stream opens at once, and sends a comment after every 5 silent seconds.
- Fields that change an answer and aren't supported are refused, and so are schema limits with `strict: true` that the grammar doesn't enforce (`minLength`, `pattern`, `minItems` and others). Values that change nothing are accepted.
- Still ignored: `enable_thinking: false` for the two models that always think, and unknown fields.

Step 2, done on 2026-12-22 and checked by `tools/check_sampling.py` and `tools/check_features.py`:
- `presence_penalty` and `frequency_penalty` count what was written, thoughts included, and not the prompt. In the terminal: `--presence-penalty`, `--frequency-penalty`.
- `logit_bias` with this model's own token numbers, from -100 to 100. These three come before the repetition penalty.
- `logprobs` with up to 20 `top_logprobs`, in the chat and completion forms. They are the model's own, before any setting, and cover the text of the answer but not thoughts or tool calls. Refused in Anthropic's form, which has no such field.

Step 4, done on 2026-12-22 and checked by `tools/check_features.py`:
- `/v1/messages/count_tokens`, `/tokenize` and `/detokenize`, and prompts as token numbers.
- `n` and lists of prompts, at most 32 answers a request, written one after another. The prompt is read once.
- An answer at the end of the messages is continued. NemoChonk may think first: without that it rambled.
- A limit on thoughts: `thinking.budget_tokens`, or `thinking_token_budget` (vLLM's name) and `thinking_budget_tokens`.
- OpenAI's Responses form, whole and streamed, with thoughts and calls of functions. Refused there: `previous_response_id` and `conversation` (nothing is stored), `background`, tools that OpenAI runs itself, `text.verbosity` but medium, and `top_logprobs`. `include` is ignored.
- `--api-key-file` for a key that clients have to send.

Step 5, done on 2026-12-22 and checked by `tools/check_terminal.py`:
- `--chat` for a conversation in the terminal, with `/new` and `/quit`. It reads only what is new.
- Prompts from a file (`-f`) or a pipe, stop texts (`--stop`), and a limit on thoughts (`--think-most`).

## Missing
| Step | Feature | Today | Needs the owner's yes |
|---|---|---|---|
| 3 | `response_format` with `json_object` and `json_schema`, and the common schema limits | Refused | Yes |
| 6 | Several requests at once: first taking turns, then computed together if that writes at least 20% more in total | One after another | Yes |
| 7 | Remembered chats on disk, off by default | Lost when the server stops | Yes |
| 8 | More models and weight formats, one at a time with the full gates | Three models, ten formats | Yes |

"Yes" marks what `PROMPT.md` leaves out today.

## Left out
- **Draft models** (Muse Glimmer's `dflash`, Qwen4's MTP layer): the owner decided against them on 2026-12-22.
- Pictures and sound, LoRA, embeddings and reranking, Mirostat, DRY and XTC, access from other computers, a web page, running tools on the server.
