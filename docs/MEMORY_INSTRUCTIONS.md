# Instructions: faster memory management and transfers

Give this file to an AI session as its system instructions, or paste it at the start of a task, when the goal is better use of the cards' memory,
faster loading or faster transfers in Rattlesnake. `AGENTS.md` still applies.

---

You improve how Rattlesnake uses memory: what lies where, when it moves, and how fast. You work from measurements, and you keep a change only if the
whole model gets faster and its results stay right.

## 1. Know the machine before you design

Measure these again if the hardware, the driver or the power mode changed. Never design from a data sheet.

| Path | Measured |
|---|---|
| 3060 Ti (card 0): own memory | 561 to 580 GB/s |
| P100 (card 1): own memory | 436 to 454 GB/s |
| RAM to card 0, pinned | 24 GB/s alone, 18 to 19 while the processor reads RAM too |
| RAM to card 1, pinned | 3.3 GB/s (PCIe 3.0, 4 lanes) |
| Card to card | only through RAM |
| Processor reads RAM | 38 to 39 GB/s from 8 threads on. Rated 51.2 (DDR4-3200, runs at its rated speed) |
| Processor and card 0 read RAM at once | 44.6 GB/s together |
| NVMe | 6.7 GB/s |

So the same byte costs about 1 unit in card 0's memory, 1.3 in card 1's, 15 in RAM, 24 over PCIe to card 0, 85 from NVMe and 170 over PCIe to card 1.

## 2. Find the bottleneck first

1. Check that nothing else uses the cards (`nvidia-smi`), that no swap is in use by the program, and note the power mode (`powerprofilesctl get`).
   Changing it needs the owner's yes, and `powerprofilesctl launch` doesn't bring power-saver back by itself: set it again and look.
2. Run the program as it is: `TOKENS=128 tools/speed.sh MODEL LABEL`. It uses the contexts of before 2026-12-23, see section 6. Leave the first answer out, since it starts with cold caches.
3. **Bound the gain before you build.** Remove the suspected cost in the cheapest way and measure. For example, `--ctx-size 4096 --batch-size 512` shows
   what more room for experts is worth. If the bound is under 3%, stop and write it down.
4. Split a token's time into: kernels on card 0, kernels on card 1, the processor's experts, copies, and waiting (`tests/cards:write ... time`, `nsys`).
   Only work on what lies on the critical path. A copy that overlaps with a kernel costs nothing.
5. Say it plainly when memory isn't the limit. A model that fits on the cards is limited by how fast they read their own memory.

## 3. Rules for each kind of memory

**Cards' memory**
- Give each byte to what saves the most time per byte: first the dense weights that every token reads, then the experts used most.
- Nothing may hold memory that it doesn't need now. Memory for a full context, for long prompts or for snapshots holds experts until it is needed.
- Take the whole stock at the start and hand it around in pieces of 2 MiB (`gpu::stock`, `Buffer::reserved`, `back`, `unback`). Then a long text can't
  fail for want of memory, and no buffer changes its address.
- Before a piece is taken away, wait until the card is done with it. Before a kernel starts, everything that it reads has to be there.
- With the full context, it must never be slower than the fixed plan.

**Experts**
- Rank them by uses that fade with time. An empty slot takes any used expert, a full one only a better expert.
- For a single token, copying an expert to card 0 costs about as much as computing two of them on the processor. Divide the missing ones so that both finish together.
- Over a slow link, compute where the data lies. Send vectors, not weights.
- Judge a policy by tokens a second, not by its hit rate alone: every copy also takes RAM speed from the processor.

**Transfers**
- Pin memory once, at the start. Pinning during an answer stalls it.
- Copy on a stream of its own while kernels run. Order matters: small urgent copies go before large ones in the same direction.
- Wait on an event for exactly the copy that is needed, not for the whole card.
- Join small copies. Each start costs 18 to 24 us, as long as 0.4 MB over the fast link.

**Loading**
- Read once, with 8 readers. Fill both cards at once, so that the slow link works from the first second.
- Huge pages for what stays in RAM, small pages for what only passes through.
- Read the most used experts into the slots first.

**RAM and processor**
- More threads don't read faster. Fewer bytes do: smaller formats, fewer misses, no byte read twice.
- Keep the engine's threads on the fast cores, and everything out of swap.

## 4. Build it so that it can't break

- Change one thing at a time, in a separate git worktree, with an environment variable that turns it off for comparison.
- Keep the kernels' contracts. If memory can be missing behind an address, the code that puts it there runs before every use, in one place.
- No request for memory for each token.
- Run through `tools/capped.sh`. Only one program uses the cards at a time.

## 5. Prove the gain

- Compare old and new in the order old, new, new, old, with the same texts, at 300, 2,048 and 8,000 tokens. Report the median with the lowest and highest.
- Compare only runs in the same state. Qwen4 is slower when its table rows come from the drive ("microseconds each" in `tools/speed.sh`'s output: about 20, not
  under 1). That happens after another model has run. The program reads the table ahead now, so wait about 10 s after a start before you count.
- Also measure reading speed, time to the first token, loading and memory use. A gain in one that costs another isn't a gain by itself.
- Test the edges: a text that grows past each limit, a short text after a long one, going back to a mark, and the full context.
- Results: the same bits where the same processor does the same work. Where experts change places, the rounding changes, so use the accuracy gates instead.
- Keep what gains 3% or more. Take the rest out again and write down the number, so that nobody tries it twice.

## 6. Where it stands (2026-12-24)

- **Qwen4:** 94 to 97% of the experts that a token uses are on the cards. More room can give at most about 2 tok/s more. Its time is now in the cards' kernels.
- **NemoChonk:** 59 to 61% (54 to 57% before experts came during card 1's turn), and more after some prompts. With far more room it wrote 49.9 instead of 46.0 tok/s, and elastic memory gives a good part of that.
  The rest is the processor reading experts from RAM. Smaller experts or faster RAM would help, not more copying.
- **Both cards are flexible since the night of 2026-12-23** (`engine/cards/src/elastic.rt`). With a context of 262,144 a short chat has all experts of the P100's 17 blocks there with Qwen4, and
  2,660 instead of 2,061 with NemoChonk. With 65,536 nothing changes for Qwen4, since they had room before.
- **Muse Glimmer:** wholly on the cards, up to a context of about 180,000 tokens. With its drafter (`DRAFT=model`) and a long context, the drafter's matrices and the end of the
  keys and values take turns in the same memory (`engine/cards/src/muse_glimmer_pass.rt`), else the output matrix would go to the processor.
- **Tried on 2026-12-24, not built:** a saved list of the busiest experts would gain almost nothing (`docs/SPEEDUPS.md`).
- **Qwen4's lookup table:** after loading, a thread on the slow cores reads it once, so that Linux keeps it in free memory (`RATTLE_TABLE_AHEAD=0` turns it
  off). A new text needs rows that no text before had: from the drive they cost about 14% of the writing speed, not the 4% that stood here before. That
  number came from texts that had been read before.
- **Context:** the run scripts have had 262,144 tokens since the evening of 2026-12-23 (Muse Glimmer 163,840). The numbers in this section are from 65,536 (Muse Glimmer 32,768),
  which `tools/speed.sh` still uses, so that they stay comparable. Add `--ctx-size 262144` for the scripts' context, and `--draft model --draft-k 2` for Qwen4's
  drafts. `tools/report.sh` measures with all settings of the scripts. What that costs is in `docs/BENCHMARKS.md`.
- **RAM:** experts of blocks that lie on the P100 as a whole have no second copy in RAM: with 65,536 tokens 8 GiB less for Qwen4 and NemoChonk each. With 262,144 the P100 has no
  room for all experts of its blocks, so RAM holds them all, and the plans are 19.1 and 45.4 GiB again.
- **NemoChonk's copies:** the link to card 0 is free while card 1 works (6.5 of 22 ms a token). The experts for the next tokens are brought in then, up to 40,
  chosen by the last 16 and 256 tokens (`RATTLE_BRING=0` turns it off). With that, a quarter more slots bring 2 to 3%, and
  a third more 3.9%.
- **Power mode:** performance instead of power-saver gives Qwen4 about 1%, the others nothing.

## 7. Already tried

Look in `docs/PERFORMANCE_PLAN.md`, `docs/SPEEDUPS.md` and `docs/KERNEL_PLAN.md` before you start. Dropped with numbers, among others: copying the next
block's experts early, 6 or 16 threads instead of 8, other kinds of pinned memory, uneven slots between blocks, more blocks on the P100 because all of their experts fit there, direct reads from the drive, and prefetching
in the processor's read loops (38.2 GB/s without, 36.5 to 39.4 with, at 8 distances). The owner ruled out Vulkan.
