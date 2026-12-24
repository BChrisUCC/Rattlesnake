# Host probe, 2026-12-18

**Since then (note of 2026-12-23):** the models are on the NVMe drive, `/mnt/Models/hub`, since 2026-12-20. More threads can help after all: Muse Glimmer's blocks on the
processor took 224 ms with 16 threads and 254 with 8 (`PROGRESS.md`). Newer speeds of RAM, cards and drive are in `docs/MEMORY_INSTRUCTIONS.md`.

## Machine
| Item | Value | Source |
|---|---|---|
| CPU | i7-13700K, CPUs 0-15 are 8 P cores with 2 threads each, 16-23 are 8 E cores | `lscpu -e` |
| SIMD | AVX2, FMA, F16C, AVX-VNNI. No AVX-512 | `/proc/cpuinfo` flags |
| Kernel | 7.3.7-2-cachyos-13700k | `uname -r` |
| RAM | 62 GiB, about 51 GiB available before any work | `free -g` |
| Swap | 62.5 GiB zram plus 32 GiB on NVMe. 8.5 GiB was in use at the start | `swapon --show` |
| Locked memory | unlimited | `ulimit -l` |
| Compilers | GCC 16.2.1, gcc-14 14.3.1, clang 23.1.7 | `--version` |
| CUDA | 12.9.86 in `/usr/local/cuda-12.9`, first on PATH. 13.5 in `/opt/cuda` | `nvcc --version` |
| 3060 Ti | PCI 01:00.0, at most 16 GT/s x16 | sysfs `max_link_*` |
| P100 | PCI 06:00.0, runs at 8 GT/s **x4**, though the card has x16 | sysfs `current_link_*` |

Swap being in use at the start means that telemetry has to report the *change* in swap, as PROMPT.md says.

## GPUs (`tools/probe/gpuprobe.cu`, after the reboot, driver 580.196.11, nothing else running)
| | 3060 Ti (cc 8.6) | P100 (cc 6.0) |
|---|---|---|
| Free VRAM with a CUDA context | 7,699 MiB | 11,929 MiB |
| Pinned host to device / device to host | 24.3 / 26.3 GB/s | **3.3 / 3.3 GB/s** |
| The same, both cards at once, to device | 23.5 GB/s | 3.3 GB/s |
| VRAM read | 580 GB/s | 454 GB/s |
| Kernel, 8 KiB out, 8 KiB in, kernel: p50 / p99 | 18 / 22 us | 24 / 33 us |

`cudaDeviceCanAccessPeer` is 0 in both directions, so traffic between the cards goes through host RAM, as PROMPT.md
assumes. All VRAM is free because the desktop runs on the Intel GPU. If that changes, the 3060 Ti has less.

## Disk (`tools/probe/diskbench.c`, O_DIRECT, read only)
MB/s, and the median latency of one read. `fio` is not installed.

| Read | SATA, the models' drive | NVMe, `/mnt/Models` |
|---|---|---|
| sequential, 8 MiB, 4 threads | 567 | 6667 |
| 4 KiB random, 1 / 8 / 32 threads | 38.7 / 254 / 392 (99 / 123 / 334 us) | 59 / 474 / 1578 (65 / 66 / 75 us) |
| 16 KiB random, 1 / 8 / 32 | 131 / 477 / 510 | 135 / 956 / 2573 |
| 64 KiB random, 1 / 8 / 32 | 297 / 548 / 546 | 466 / 2818 / 4958 |

## RAM (`tools/probe/membench.c`, AVX2 streaming read)
31.8 GB/s with 1 thread, 39.3 with 8 P cores, 39.0 with all 16 P threads, 39.5 with all 24, after the reboot. Before it,
with more programs open: 28.5, 35.8, 35.5 and 38.3.
One thread already gets 80% of the 8-thread figure, so RAM limits the CPU experts and more threads do not help.
