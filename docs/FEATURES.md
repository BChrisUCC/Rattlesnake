# Basic features

What programs expect from an inference engine, and where Rattlesnake stands. As of 2026-12-22, from reading the code at `74bbf17` beside the documentation of llama.cpp's server, vLLM and OpenAI's API. The rule: a field works and has a check, or it is refused with a clear message. None is ignored silently.

## Works
Command line and server, OpenAI's chat and completion forms and Anthropic's messages (whole or streamed), thoughts, tool calls with schemas, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `seed`, stop texts, token counts in answers, `/health`, `/metrics`, `/v1/models`, remembered chats in RAM, drafting by text lookup (`--draft ngram`).

## Missing
| Step | Feature | Today | Needs the owner's yes |
|---|---|---|---|
| 1 | Stop when the client leaves while it waits, while its prompt is read, or in an unstreamed answer | Runs to the end | No |
| 1 | Open the stream at once, with a sign of life while a long prompt is read | Nothing is sent before the first token | No |
| 1 | Schema limits (`minLength`, `pattern`, `minItems` and others), `grammar`, `json_schema`, `echo`, `best_of`, `budget_tokens` | Ignored | No |
| 2 | `presence_penalty`, `frequency_penalty`, `logit_bias`, `logprobs`, `top_logprobs` | Refused (`top_logprobs` alone is ignored) | No |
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
