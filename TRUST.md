# What is proved, tested and trusted

**Status: v1.0 + post-v1.0 (2026-12-29).** Update the first table whenever trust boundaries change (`python3 tools/check_docs.py` checks that every crate under `engine/` is listed). "Proved" means that `tools/build.sh //engine/...`
checks it. Every proved crate is also free of overflow, bad indices and other memory errors in our own code.

| Part | Proved | Only tested |
|---|---|---|
| `engine/gguf`, the parser | It ends without a panic for any bytes. Every name and value lies in the header. Each tensor has the size that its shape and format give, starts where the last one ended after padding, and ends inside the file | That names and values are read as the format says, and that a wrong offset in the file is refused (`tools/check_gguf.py`) |
| `engine/files` | No overflow or bad index, no panic | That it reads the right bytes |
| `engine/shards` | Memory safety only, in the Rust dialect; tensor metadata, file bounds, and host allocations go through proved `engine/gguf`, `engine/files`, and `engine/memory` | That multi-shard models load with exact shapes and reject damaged files (`tools/check_bad_models.py`, model gates) |
| `engine/kernels`, CPU unpacking and products | Every index is in bounds, for rows of any size | All numbers (`tools/check_kernels.py`) |
| `engine/memory` | The budget never goes over its limit, and counts exactly. A buffer has the length asked for. Rattle's own `arena` proves that live blocks don't overlap | That an arena refuses when full |
| `engine/cpu` | No overflow or bad index | That it finds the right cores |
| `engine/pool` | Memory safety, and that no lock is waited for wrongly | That each task runs exactly once, and that nothing hangs (1 to 64 threads) |
| `engine/tokenizer` | For any text: no bad index or overflow, each character and each piece ends after it starts and inside the text, and so does each control token that is found | That the tokens are the right ones (`tools/check_tokenizer.py`) |
| `engine/math`, `engine/chat`, `engine/sampling`, `engine/qwen4` | Memory safety only. They are in Rattle's Rust dialect, where a bad index, a wrong length or an overflow stops the program | All numbers and tokens (`tools/check_math.py`, `check_chat.py`, `check_sampling.py`, `check_qwen4.py`, `check_generation.sh`) |
| `engine/compute`, `engine/planner`, `engine/cache` | Memory safety only, in the Rust dialect. The planner counts every byte through the proved `engine/memory` budget | The dispatcher's numbers (`tests/compute`), the plans (`tools/check_plan.py`), the cache's choices (`tests/cache`) |
| `engine/gpu`, memory on the cards | For each copy (`shim_write`, `shim_read`, `shim_write_ahead`, `shim_write_turned`) and on-card D2D snapshot copy (`shim_copy`), the device, offset and length fit in the buffer(s) before CUDA is called | That bytes come back the same from both cards (`tests/gpu`), plus `tools/check_ffi.py` (96 of 96 1:1 signature match between Rattle and CUDA shim, including 8 Muse Glimmer kernels and `shim_outer_turned`/`shim_grouped_outer_turned`) |
| `engine/gpu`, kernels | Before each launch, that every buffer is as large as the kernel's contract says | The kernels themselves: bit-exact unpacking and products against numpy on both cards (`tools/check_kernels.py`), and the experts' kernels (including `MXFP4` INT8 Tensor Core grouped kernels on `sm_86`) against FP64 sums (`tools/check_experts.py`). The picture kernels (`engine/gpu/src/sight.rt`) check devices and sizes: `gate` needs as many gates as numbers, and `attend_some` also that its rows lie within all rows |
| `engine/cards` | Memory safety only, in the Rust dialect | The whole pass against the CPU pass (`tests/cards:compare`), and texts against the official code's (`tools/check_written.py`) |
| `engine/reuse`, what is kept of earlier texts | Memory safety only, in the Rust dialect. The limit is checked with the proved `engine/memory` budget | That the scores are those of the whole text, and that the limit holds: random chats with a stand-in (`tests/reuse`), all three models (`tests/cards:back`), and the server. Files of `--cache-disk`: damaged and foreign ones with the stand-in, and a restart with all three models (`tools/check_disk.py`). Saved chats and `cache_salt`: `tools/check_chats.py`. Their checksum isn't proved |
| `engine/json` | For any bytes: no bad index or overflow, and each value ends after it starts and inside the text (including `parse_prefix`) | That the values are the right ones (37,290 valid and 22,070 other texts against Python, `tools/check_web.py`), and that the nesting limit of 64 holds |
| `engine/grammar` | For any schema, pattern, grammar or byte stream: no bad index, overflow, or bad bit shift; bounded depth (96), node count (32,768), stack (256), cursor count (512), and branch count (512); `set_bit` preserves mask length | JSON, Qwen4-XML, and ATEM-XML compilation and matching, negative fuzz inputs and positive random walks (`tests/grammar:check`), 3 planted bugs refused, whether answers of a fixed shape fit (`tools/check_shapes.py`), plus live Muse Glimmer ATEM `strict: true` check |
| `engine/pictures` | For any bytes, in the Rattle dialect with `#![total]`: reading a PNG or JPEG file and resizing end, never panic and stay in their slices | That the pixels are right, against files written from known pixels, libjpeg-turbo and PIL's way of resizing (`tools/check_pictures.py`) |
| `engine/sight` | Memory safety only, in the Rust dialect. Its card kernels (`gpu/shim/sight.cu`) are trusted like the others | The rows of the three picture parts against the official code, on the processor and the cards: Qwen4 (`tools/check_sight.py`, off by 7.7e-6 at most), NemoChonk (`tools/check_sight_nemochonk.py`, 1.7e-5 and 1.4e-5) and Muse Glimmer (`tools/check_sight_muse_glimmer.py`, 3.7e-5 to 1.7e-4, within the official code's own rounding). Muse Glimmer's order of learned positions for pictures that aren't square follows llama.cpp and isn't proven against the official code. Answers about drawn pictures and videos (`tools/check_seeing.py`) |
| `engine/steer` | Memory safety only, in the Rust dialect. Files go through the proved `engine/gguf` and `engine/files`. The bindings of its card kernels (`shim_steer`, `shim_add_low`, and `shim_low_in`, `shim_inner_low`, `shim_outer_low` for experts) have contracts for devices, sizes and rows | Readers of directions and of LoRA adapters with good and broken files, the processor's numbers against 64-bit ones, and the marks of the settings (`tools/check_steer.py`). The kernels against 64-bit numbers with `//tests/steer:card` |
| `engine/directions` | Memory safety only, in the Rust dialect. It reads model files through `engine/shards` and writes one new file | Made-up models whose change is known (`tools/check_directions.py`) |
| `engine/embed` | Memory safety only, in the Rust dialect. No proofs of its own. The bindings of its two card kernels (`text_part`, `text_attend` in `engine/gpu/src/sight.rt`) have contracts for devices, sizes and rows | Vectors and scores against the official code with the same weights (`tools/check_embed.py`: largest difference in a vector 2.9e-7, scores off by 6e-9 at most, on both cards and, for vectors, the processor), and the whole server, also while the large model writes (`tools/check_beside.py`). Its tokenizer pattern `qwen2` is in the proved `engine/tokenizer`. Text isn't brought to the NFC form |
| `engine/template` | For any template and values: no bad index or overflow, and limits on steps, depth and output. No network or files | That the text is jinja2's: 88 of 92 local templates byte for byte, and jinja2 can't render the other 4 (`tools/check_template.py`). The server uses it only with `--chat-template`. That only the template's own marks become control tokens rests on the crate's list of untrusted parts and on `engine/serve/src/layout.rt`, checked by `tools/check_layout.py`, not proved |
| `engine/figures` | Memory safety only, in the Rust dialect. Turns numbers into words | `tests/figures` with made-up answers, and `tools/check_terminal.py` |
| `engine/look`, `engine/progress` | Memory safety only, in the Rust dialect. Turn numbers and answers into rows of text without input or output, and count how far a loading is | `tests/look` with fixed states, and `tools/check_terminal.py` with a small terminal of its own |
| `engine/aids` | Memory safety only, in the Rust dialect | The commands tried by hand, and `tests/aids` |
| `engine/http` | For any bytes: no bad index or overflow, and lines end inside the request | That heads are read as HTTP says: 33 requests by hand, 146 cut ones, 20,000 random ones (`tools/check_web.py`) |
| `engine/nemochonk`, `engine/muse_glimmer`, `engine/host`, `engine/serve` | Memory safety only, in the Rust dialect | `tools/check_qwen4.py` on all three models, `tools/check_chat_muse_glimmer.py` (3,000 conversations), `tests/muse_glimmer:test_muse_glimmer_cpu` (CPU primitives, real-GGUF smoke, and dual-GPU parity `<= 1.43e-6`), `tools/check_server.py` (44/44 on all three models), `tools/check_tools.py` (22/22 on 2026-12-23, 27 checks since), `tools/check_muse_glimmer_server.py` (6/6), `tests/cards:back` (going back in a text, also after Muse Glimmer's KV memory has moved), `tests/serve:tools` (unit + 20,000 fuzz inputs) |
| `engine/router` | Memory safety only, in the Rust dialect. Its four functions in C (`router/shim/child.c`: start, watch, reap and kill a program) are axioms without a contract, and check their arguments themselves | `tools/check_router.py`: settings files, and the turns, changes, crashes and ends with programs that only act as models. With Qwen4 and Muse Glimmer: `tools/check_models.py` |
| `engine/tally` | Memory safety only, in the Rust dialect. `watch/shim/zone.c` (time zone) is an axiom without a contract | `tools/check_stats.py`: sums against a Python twin |
| `engine/watch` | Memory safety only, in the Rust dialect. Its functions in C (`watch/shim/crash.c`: keep the last lines, and write a report when a signal ends the program; `watch/shim/again.c`: this program a second time, for a check of new settings or in its own place; `watch/shim/others.c`: whether another program still runs, asking it to end through a handle, starting `curl` and `sha256sum` for `pull` and `nvidia-smi` for `top`, and running the user's editor for `/edit` (`others_use`); `watch/shim/terminal.c`: single keys for the line editor of a chat and for `top`, keys that aren't shown in the terminal of a server, whether the terminal is this program's, what is drawn at the moment, and the terminal as it was at every end) are axioms without a contract | `tools/check_watch_parts.py`: the log's file, and reports from programs that panic in five ways. `tools/check_watch.py` checks the whole server, and `tools/check_terminal.py` the terminal |
| CUDA kernels, scheduling | Not planned | `tools/check_kernels.py`, and the whole pass |

`tools/check_planted.sh` plants bugs in copies of these crates, and each is refused by a proof or the type checker. `tests/rattle_smoke` and `tests/antt_smoke` do the same for Rattle and AnTT themselves.

**The program `rattlenode` has a verdict** that covers its MIR, under the contracts of the CUDA shim as axioms
(`bazel-bin/app/rattlenode.verdict.axioms` lists them). It has no undefined behaviour or unchecked index if those hold.
It says nothing about right answers.

**Most test programs are unproved builds.** `rattle_smoke`, `ffi_smoke`, `cards`, `rows` and `experts` in `tests/gpu`, and the programs in `tests/aids`, `tests/figures`, `tests/router` and `tests/watch` are proved. The others under
`tests/` are built with `proved = False`, so they have no verdict. The engine's crates that they use are proved as libraries.

`engine/kernels/proofs/Vectors.antt`, `Transmuting.antt` and `Casts.antt` are copied from Rattle's core library, with
small changes, because other crates can't import them. They prove the cast between floats and their bits, so they add no
trust.

## Trusted without proof
- **Rattle and AnTT are unaudited research previews.** Their own threat model says that no person has read the kernel
  line by line, lists known soundness holes (stale caches, custom axioms, editing during a build), and says the front
  end silently miscompiles some programs. See `rattle/docs/THREAT_MODEL.md` in the Rattle repository.
- **Lowering from source to MIR is trusted.** Proofs are about MIR.
- **The machine model is trusted.** Without foreign code, proofs reach a model of x86-64 and Linux 6.18. This
  machine runs 7.3.7.
- **The `rattle` executable is not verified.** We build it from source at `3237c1496`. The bootstrap compares its last
  two stages byte for byte, which shows that the build is reproducible and not that it is correct.
- **Memory that changes hands on a card** (`shim_stock`, `shim_reserve`, `shim_back`, `shim_unback`; `Buffer::reserved` and the like): the
  contracts cover the ranges only. A reserved buffer's length counts its addresses, and the contracts of the kernels don't say whether memory lies behind
  them. That it does before every use depends on `fit`, which `read` and `put_back` call first (`engine/cards/src/elastic.rt`). A mistake there ends in an error of
  the card, not in wrong bytes of another buffer. `shim_unback` waits for the card before it takes memory away. Since 2026-12-23 both cards do that. Tested with texts that grow to 24,000 tokens
  and shrink again (`tests/cards:back`) and by reading all slots back (`tests/cards:check`, 10,784 slots, 0 wrong), not proved.
- **Muse Glimmer's drafter lends its memory in the same way** (`MuseGlimmer::fit`, `Drafter::leave` and `come_back`): a text of more tokens than both have room for takes it, and for
  the next short one the drafter's matrices are read from the file again. That nothing uses them in between depends on `is_here`, which `tap`, `learn` and `draft` ask. Tested by equal
  answers with and without drafts, also of a text that grows past the limit while it is written (`tools/check_lending.py`), not proved.
- **Experts that move while the other card works** (NemoChonk, one token at a time) are copied on a stream of their own. The next token's kernels wait for all of
  these copies (`Half::ready` at the start of `run`), and a copy waits for the kernels that read its slot before. Tested by reading the slots back, not proved.
- **All C and CUDA code is trusted.** Once it is linked, each foreign contract is an axiom, one false axiom voids every
  guarantee including memory safety, libc starts the process, and the verdict covers MIR only. Read
  `NAME.verdict.axioms` after each build.
- **Copies go through pinned memory in the shim** (`engine/gpu/shim/memory.cu`, 40 MiB a card). A write returns before the card has the bytes; that they arrive in order, and that a pinned part isn't used again too early, is tested with 100 MB on both cards (`tests/gpu:cards`), not proved. On-card state rollback (`shim_copy`, used by `--draft ngram`) checks matching device and length in Rattle; CUDA's `cudaMemcpyAsync` execution is trusted and tested end to end via exact-match decode checks. Muse Glimmer needs no such copy: `keep_first` only forgets the wrong tokens, whose keys and values are written over later. That this gives the same text is tested (answers of 700 and 1,100 tokens with and without drafts), not proved.
- **`engine/gpu` trusts its shim for these:** `shim_alloc` gives an address with as many bytes as it says, or an error. `shim_reserve` gives only the addresses, see above.
  A copy touches only the range that it was given. A freed buffer isn't used again, since only `Buffer`'s drop frees it.
  CUDA's calls fit in the 100 KiB of stack that Rattle leaves for C code, unless the program's rule gives more.
- **Experts' memory that the cards read on their own** (`shim_pin`, `shim_write_ahead`, the `shim_half_...` calls): the contracts cover the
  sizes only. `Pinned` keeps a shared handle to the bytes, so nothing can change or free them while they are pinned, and its drop waits
  for the copies. That a half of the guest slots is written only after the kernels that read it, and read only after its copies,
  depends on the order of the calls in `engine/cards/src/grouped.rt` and on the waits for `Scratch.pending_move` in `pass.rt` and `nemochonk_pass.rt`. It is tested through the models' gates and slot read-backs (`tests/cards:check`, 8,164 slots verified with 0 wrong bytes), not proved.
- Muse Glimmer's guests overwrite the memory of card 0's last 4 blocks while kernels run. That no kernel reads them too early or too late depends on the order of the calls in
  `Guests` (`engine/cards/src/muse_glimmer_pass.rt`). It is tested through the model's gates and `tests/cards:back`, not proved. The same holds when the guests
  are card 1's blocks. Their keys and values are then in RAM for one read (`Visit`), and `end_visits` writes them to card 1, also after a stop or an error.
- **Joined kernels for one or a few tokens** (`shim_mix_down`, `shim_mix_down_last`, `shim_mix_up`, `shim_inject_norm`, `shim_route_gate`, and `shim_store` and
  `shim_group_keys` from a place inside a buffer): the contracts cover the devices and sizes. That they give the bits of the kernels that they
  replace follows from the same operations in the same order, and is neither proved nor covered by a kernel test yet.
  `tools/probe/` compares the bits of the kernels of 2026-12-22 with the ones before, on both cards.
- **Muse Glimmer's kernels for `Q4_K` and for its attention** (`multiply_q4k_one`, `multiply_q4k_few`, `tensor_q4k`, `ahead_tiles`, `attn_tiles`, `attn_join`, `norm_ahead`): the
  contracts are those of the calls that choose them and cover devices and sizes. `shim_muse_attn_swa` may also overwrite the rest of `out` behind the
  results. `tools/probe/{q4kprobe,fewprobe,tileprobe,attnprobe}.cu` compare them with FP64 sums or the old kernels' bits, with sizes that don't fill a tile, and
  the model's gates run them. When both cards work at once without guests, that no buffer is overwritten too early depends on the order of the calls in
  `read` (`engine/cards/src/muse_glimmer_pass.rt`). It is tested by equal scores with `RATTLE_OVERLAP=0`, not proved.
- **`Q8_0` products of 2 to 5 vectors** (`multiply_q80split_few`): the contracts are those of `shim_multiply`. `tools/probe/fewq8probe.cu` finds the bits of one vector at a time on both cards, in six shapes.
- **Muse Glimmer's drafter** (`shim_draft_*`, `engine/gpu/shim/muse_draft.cu`): the contracts cover devices and sizes. The attention may also overwrite the rest of `out` behind the results.
  There is no kernel test. A wrong draft can only cost time, since the big model checks each token. That it drafts well is measured (about as many right tokens as llama.cpp), not proved.
- **Qwen4's drafter** (`engine/cards/src/qwen4_drafter.rt`) runs on the kernels of the other blocks and on two new ones, `shim_copy_part` and `shim_pair_up`, whose contracts cover devices and sizes. That the places of a copy don't overlap
  is only a rule for the caller. As with Muse Glimmer, a wrong draft can only cost time.
- **Forgetting a wrong draft on Qwen4** (`Cards::redo`, `engine/cards/src/pass.rt`): the recurrent state goes back to the snapshot and takes the right tokens' inputs again. This is tested (`WRONG=3` with `tests/cards:check`), not proved.
- **Copies that start early** (`shim_early_begin`, `shim_early_copy`, `shim_early_end`, `shim_early_floats`; `Buffer::start_read` and the like):
  the contracts cover the range in the buffer and that the length stays, and the shim refuses a place past the 8, more than 1 MiB, and an end with
  another length than the copy's. That nothing writes to a buffer while it is copied depends on the order of the calls in `engine/cards/src/room.rt`,
  `pass.rt` and `nemochonk_pass.rt`. It is tested by equal scores in whole-model runs, not proved.
- **`keep_to` and `lock_memory`** (the shim's `sched_setaffinity` and `mlockall`) only change where threads run and whether
  memory can be swapped out. If Linux refuses the lock, the program warns and goes on.
- **The caches in 16 and 8 bits** (`shim_store`, `shim_attend`): the buffers' sizes are checked before the call. The shim
  refuses a row size that doesn't belong to the format. That the numbers are right is tested (`tests/gpu:kv`), not proved.
- **GPU kernels, the CUDA driver and runtime** are covered by tests only.
- **Proofs say nothing about** speed, memory use, side channels, running out of stack or heap, or whether a model's
  answers are right.

## Used for tests only, never linked
PyTorch, transformers, llama.cpp and its `gguf-py` dequantizers. A bug in those dequantizers would affect
the Qwen4 fixtures too, so `tools/check_kernels.py` has formulas of its own, and `gguf-py` is its second check.
