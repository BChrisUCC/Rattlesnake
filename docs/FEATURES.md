# Basic features

What programs expect from an inference engine, and where Rattlesnake stands. As of 2026-12-22, from reading the code beside the documentation of llama.cpp's server, vLLM and OpenAI's API. The rule: a field works and has a check, or it is refused with a clear message. None is ignored silently.

## Works
Command line and server, OpenAI's chat and completion forms and Anthropic's messages (whole or streamed), thoughts, tool calls with schemas, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `seed`, stop texts, token counts in answers, `/health`, `/metrics`, `/v1/models`, remembered chats in RAM, drafting by text lookup (`--draft ngram`).

Step 1, done on 2026-12-22 and checked by `tools/check_features.py`:
- The model stops when a client leaves, also while it waits, while its prompt is read, and in an unstreamed answer. The chat's last mark stays good.
- A stream opens at once, and sends a comment after every 5 silent seconds.
- Fields that change an answer and aren't supported are refused, and so are schema limits with `strict: true` that the grammar doesn't enforce (`minLength`, `pattern`, `minItems` and others). Values that change nothing are accepted.
- Still ignored: `budget_tokens` (step 4), since Anthropic's clients always send it with thinking, `enable_thinking: false` for the two models that always think, and unknown fields.

## Missing
| Step | Feature | Today | Needs the owner's yes |
|---|---|---|---|
| 2 | `presence_penalty`, `frequency_penalty`, `logit_bias`, `logprobs`, `top_logprobs` | Refused | No |
| 3 | `response_format` with `json_object` and `json_schema`, and the common schema limits | Refused | Yes |
| 4 | Counting tokens, `n`, lists of prompts, prompts as tokens, continued answers, a limit on thinking, OpenAI's Responses form, an optional API key | Missing | No |
| 5 | A chat in the terminal, prompts from a file or a pipe, stop texts there | One prompt for each start | No |
| 6 | Several requests at once: first taking turns, then computed together if that writes at least 20% more in total | One after another | Yes |
| 7 | Remembered chats on disk, off by default | Lost when the server stops | Yes |
| 8 | More models and weight formats, one at a time with the full gates | Three models, ten formats | Yes |

"Yes" marks what `PROMPT.md` leaves out today.

## Left out
- **Draft models** (Muse Glimmer's `dflash`, Qwen4's MTP layer): the owner decided against them on 2026-12-22.
- Pictures and sound, LoRA, embeddings and reranking, Mirostat, DRY and XTC, access from other computers, a web page, running tools on the server.
