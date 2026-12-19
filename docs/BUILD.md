# Exact build commands

Everything below was run on 2026-12-18 unless it says otherwise.

## Probes
```sh
gcc -O2 -pthread -o /tmp/diskbench tools/probe/diskbench.c
gcc -O3 -mavx2 -pthread -o /tmp/membench tools/probe/membench.c
python3 tools/probe/gguf_inventory.py --json /tmp/qwen4.json SHARD1 SHARD2
python3 tools/probe/feasibility.py /tmp/qwen4.json qwen4
```

## Rattle
Source: `https://github.com/anthropics/rattle` at `3237c1496`, cloned to `/mnt/Stuff/rattle`.
There is no prebuilt compiler: the GitHub releases list was empty on 2026-12-18.
```sh
(cd /mnt/Stuff/rattle/antt && rustup target add x86_64-unknown-linux-musl)
systemd-run --user --unit=rattle-bootstrap -p MemoryMax=46G -p Nice=10 \
  -p Environment="PATH=$HOME/.cargo/bin:/usr/bin:/bin JOBS=12" \
  -p StandardOutput=append:/mnt/Stuff/Engine/logs/rattle-bootstrap.log \
  -p StandardError=append:/mnt/Stuff/Engine/logs/rattle-bootstrap.log \
  /mnt/Stuff/rattle/rattle/bootstrap.sh
```
It took 1 h 35 min here (17:17 to 18:51). Stages 4 and 5 were equal, and the SHA-256 is
`f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0`. Its README says four to six hours on 12 cores. The result is `/mnt/Stuff/rattle/rattle/build/rattle`.

Bazel is needed for proofs. Bazelisk v1.31.0 is in `ref/bin/bazel` (SHA-256 checked against GitHub's digest). It
fetched Bazel 9.3.1, the version in Rattle's `.bazelversion`.

Bazel downloads a Rust toolchain. That was slow here, so its six archives are in `ref/distdir`, each checked against the
SHA-256 in Rattle's `MODULE.bazel`. Checked proofs are cached in `~/.cache/rattle-disk`.
```sh
tools/check_rattle.sh     # proves and runs tests/rattle_smoke, and checks that two planted bugs are refused
# Rattle's own sample, from /mnt/Stuff/rattle/rattle. The first run checks the standard library, which took 2 minutes.
echo hello | /mnt/Stuff/Engine/ref/bin/bazel run --distdir=/mnt/Stuff/Engine/ref/distdir \
  --disk_cache=$HOME/.cache/rattle-disk //tests/programs/cat
```

## The engine and its tests (Milestone 1)
```sh
tools/build.sh //engine/... //tests/...          # proves the crates and builds the test programs, exit 0 is the verdict
tools/dev.sh //engine/kernels:kernels            # a quick proof trial of one crate, with no verdict
tools/check_planted.sh                           # ten planted bugs have to be refused
PY=ref/.venv/bin/python
$PY tools/check_gguf.py bazel-bin/tests/gguf/dump bazel-bin/tests/gguf/fuzz 300000 QWEN4_SHARDS -- NEMOCHONK_SHARDS
$PY tools/check_kernels.py bazel-bin/tests/kernels/rows [--speed] SHARDS
bazel-bin/tests/threads/threads check            # pool, CPU list, budget, arena, clock and a localhost socket
bazel-bin/tests/threads/threads speed 8 0.25 1 12 13 14 23 8 39   # threads, GB, seconds, ggml type numbers
```
The speed run heats the CPU to 100 degrees within seconds, see `PROGRESS.md`.

## AnTT proof check
```sh
tools/check_antt.sh     # about a second, uses the antt that stage 0 of the bootstrap built
```

## Reference environment (test only, in `ref/`, not in git)
Python 3.12, torch 2.16.0+cpu, transformers at `6368664fd8ed7853c222ca878bb3210842a905a2`.
```sh
ref/.venv/bin/python tools/reference/qwen4_layerwise.py SHARD1 SHARD2 ref/qwen4-config.json ref/qwen4-tokenizer.json OUT.npz "PROMPT"
```

## CUDA
CUDA 12.9 refuses GCC 16. With `-ccbin gcc-14` the C++ library isn't linked, so use `g++-14`.
```sh
nvcc -O3 -Wno-deprecated-gpu-targets -ccbin g++-14 -gencode arch=compute_60,code=sm_60 -gencode arch=compute_86,code=sm_86 \
  -o /tmp/gpuprobe tools/probe/gpuprobe.cu
CUDA_DEVICE_ORDER=PCI_BUS_ID /tmp/gpuprobe
```
