# Feasibility, Milestone 0

Made by `tools/probe/feasibility.py` from the two GGUF inventories. **These are upper bounds, not predictions.**
Each weight byte that a token touches is charged to the memory that holds it, and compute, synchronisation and
attention over the KV cache are free. RAM and disk speeds were measured. The GPU figures are vendor bandwidths
(608 and 549 GB/s), free VRAM is assumed to be 18 of 20 GiB, and a GPU-CPU-GPU hop is assumed to cost 50 us, because
the driver does not work until a reboot.

| | Qwen4 | NemoChonk |
|---|---|---|
| Loaded (without MTP) | 32.2 GiB | 49.7 GiB |
| Routed experts / dense / token embedding / table, GiB | 18.8 / 2.4 / 0.3 / 10.7 | 44.6 / 4.3 / 0.8 / none |
| Expert bytes a token reads | 600 MiB | 892 MiB |
| Experts that fit in VRAM at 32K context | 15.0 GiB, 80% | 13.5 GiB, 30% |
| RAM needed at 32K, of a cap of about 47 GiB | 14.8 GiB | 32.0 GiB |
| **Fits under VRAM + RAM** | **yes** | **yes** |

| Decode, at most | Qwen4 | NemoChonk |
|---|---|---|
| 32K context, experts used evenly | 92 tok/s | 35 tok/s |
| The same, if the cache hits 90% | 108 | 74 |
| 262K context, experts used evenly | 68 | 34 |
| All experts on the CPU, dense on the GPUs | 42 | 28 |
| CPU only | 11 | 6 |

What bounds each one:
- **RAM** is the main limit for NemoChonk (18 of 28 ms), and a large one for Qwen4. At 35.8 GB/s, more threads do not help.
- **VRAM** holds most of Qwen4's experts at 32K, but only 30% of NemoChonk's. How far a cache beats that depends on how
  skewed the routing is, which Milestone 3 measures.
- **PCIe** rules out uploading missed experts: a token with no hits would take 26 ms (Qwen4) or 39 ms (NemoChonk) on
  the 3060 Ti's link and 191 or 284 ms on the P100's x4 link, using speeds from older notes. So misses are computed on the CPU.
- **Disk** is not needed for experts. Qwen4's table needs 16 random reads a token, about 0.26 ms from SATA and 0.14 ms
  from NVMe, so it can stay on disk at little cost. It also fits in RAM.

For scale: older notes on this machine have Strata at about 55 tok/s and llama.cpp at about 16 tok/s on Qwen4 **Q8_0**,
whose experts are about twice as large. A real engine usually reaches a half or less of such a bound, so I would plan
for 35 to 50 tok/s on Qwen4 and 12 to 20 on NemoChonk. That range is a judgement and not a measurement.
