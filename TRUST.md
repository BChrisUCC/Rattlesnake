# What is proved, tested and trusted

**Status, Milestone 0: nothing in this engine is proved yet, because there is no engine code yet.** Update the first
table at each milestone.

| Part | Plan | Now |
|---|---|---|
| GGUF, HTTP and JSON parsers, allocator and budgeter, checks before FFI, tokenizer input | AnTT proof, plus fuzzing | Not written |
| CPU and CUDA kernels, forward pass, sampling, scheduling | Tests only | Not written |
| `tests/rattle_smoke` | Shows that Rattle proves and runs our own program and refuses two planted bugs | Passes, `tools/check_rattle.sh` |
| `tests/antt_smoke` | Shows that the proof checker accepts a proof and refuses a planted bug | Passes |

## Trusted without proof
- **Rattle and AnTT are unaudited research previews.** Their own threat model says that no person has read the kernel
  line by line, lists known soundness holes (stale caches, custom axioms, editing during a build), and says the front
  end silently miscompiles some programs. See `rattle/docs/THREAT_MODEL.md` in the Rattle repository.
- **Lowering from source to MIR is trusted.** Proofs are about MIR.
- **The machine model is trusted.** Without foreign code, proofs reach a model of x86-64 and Linux 6.18. This
  machine runs 7.3.7.
- **The `rattle` executable is not verified.** We build it from source at `3237c1496`. The bootstrap compares its last
  two stages byte for byte, which shows that the build is reproducible and not that it is correct.
- **All C and CUDA code is trusted.** Once it is linked, each foreign contract is an axiom, one false axiom voids every
  guarantee including memory safety, libc starts the process, and the verdict covers MIR only. Read
  `NAME.verdict.axioms` after each build.
- **GPU kernels, the CUDA driver and runtime** are covered by tests only.
- **Proofs say nothing about** speed, memory use, side channels, running out of stack or heap, or whether a model's
  answers are right.

## Used for tests only, never linked
PyTorch, transformers, llama.cpp and its `gguf-py` dequantizers. A bug in those dequantizers would affect
the Qwen4 fixtures too, so Milestone 1's bit-exact dequantization tests need an independent formula.
