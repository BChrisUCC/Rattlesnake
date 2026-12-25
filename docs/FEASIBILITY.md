# Feasibility, Milestone 0

**What came of it (2026-12-23):** the engine writes 78 to 82 tok/s without drafts with Qwen4 and 47 to 54 with NemoChonk with a context of 262,144 tokens (since the night to 2026-12-24), and 79 to 83 and 48 to 54 with 65,536 (`docs/BENCHMARKS.md`). NemoChonk is above the bound of 36 below, since the
bound assumes that experts are used evenly, and the cache holds the busy ones. The text below is the estimate of 2026-12-18, unchanged. Muse Glimmer came later and isn't in it.

Made by `tools/probe/feasibility.py` from the two GGUF inventories. **These are upper bounds, not predictions.**
Each weight byte that a token touches is charged to the memory that holds it, and compute, synchronisation and
attention over the KV cache are free. RAM, disk, VRAM and PCIe speeds and free VRAM were measured (`HOST_PROBE.md`).
Two inputs are assumptions: 512 MiB of VRAM kept free on each card, and 50 us to hand a layer's misses to the CPU and back
(the bare hop measures 18 to 27 us).

| | Qwen4 | NemoChonk |
|---|---|---|
| Loaded (without MTP) | 32.2 GiB | 49.7 GiB |
| Routed experts / dense / token embedding / table, GiB | 18.8 / 2.4 / 0.3 / 10.7 | 44.6 / 4.3 / 0.8 / none |
| Expert bytes a token reads | 600 MiB | 892 MiB |
| Experts that fit in VRAM at 32K context | 15.2 GiB, 81% | 13.6 GiB, 31% |
| RAM needed at 32K, of a cap of about 47 GiB | 14.7 GiB | 31.8 GiB |
| **Fits under VRAM + RAM** | **yes** | **yes** |

| Decode, at most | Qwen4 | NemoChonk |
|---|---|---|
| 32K context, experts used evenly | 89 tok/s | 36 tok/s |
| The same, if the cache hits 90% | 101 | 68 |
| 262K context, experts used evenly | 68 | 35 |
| All experts on the CPU, dense on the GPUs | 43 | 29 |
| CPU only | 12 | 7 |

What bounds each one:
- **RAM** is the main limit for NemoChonk (17 of 28 ms), and a large one for Qwen4. At 39 GB/s, more threads do not help.
- **VRAM** holds most of Qwen4's experts at 32K, but only 31% of NemoChonk's. How far a cache beats that depends on how
  skewed the routing is, which Milestone 3 measures.
- **PCIe** rules out uploading missed experts: a token with no hits would take 26 ms (Qwen4) or 39 ms (NemoChonk) on
  the 3060 Ti's link and 191 or 284 ms on the P100's x4 link. So misses are computed on the CPU.
- **Disk** is not needed for experts. Qwen4's table needs 16 random reads a token, about 0.26 ms from SATA and 0.14 ms
  from NVMe, so it can stay on disk at little cost. It also fits in RAM.

For scale: older notes on this machine have Strata at about 55 tok/s and llama.cpp at about 16 tok/s on Qwen4 **Q8_0**,
whose experts are about twice as large. A real engine usually reaches a half or less of such a bound, so I would plan
for 35 to 50 tok/s on Qwen4 and 12 to 20 on NemoChonk. That range is a judgement and not a measurement.
