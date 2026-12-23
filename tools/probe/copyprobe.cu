// Times copies of one expert of NemoChonk (1,671,168 bytes) from the computer to a card, from several kinds of pinned memory.
// nvcc with the flags in engine/gpu/BUILD.bazel. Run: copyprobe CARD
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <vector>
#include <cuda_runtime.h>
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    T(cudaSetDevice(argc > 1 ? atoi(argv[1]) : 0));
    const size_t one = 1671168, many = 600, all = one * many;
    uint8_t *to; T(cudaMalloc(&to, one * 8));
    cudaStream_t a, b; T(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking)); T(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
    for (int kind = 0; kind < 5; kind++) {
        const char *names[] = {"registered, 4 KiB pages", "registered, 2 MiB pages", "cudaHostAlloc", "cudaHostAlloc, write-combined", "registered 2 MiB, read-only flag"};
        uint8_t *from;
        if (kind == 2 || kind == 3) { T(cudaHostAlloc((void **)&from, all, kind == 3 ? cudaHostAllocWriteCombined : cudaHostAllocDefault)); }
        else {
            from = (uint8_t *)mmap(nullptr, all + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            from = (uint8_t *)(((uintptr_t)from + (2 << 20) - 1) & ~(uintptr_t)((2 << 20) - 1));
            madvise(from, all, kind == 0 ? MADV_NOHUGEPAGE : MADV_HUGEPAGE);
        }
        memset(from, 7, all);
        if (kind == 0 || kind == 1) T(cudaHostRegister(from, all, cudaHostRegisterPortable));
        if (kind == 4 && cudaHostRegister(from, all, cudaHostRegisterPortable | cudaHostRegisterReadOnly)) { printf("%-34s not supported\n", names[kind]); continue; }
        auto time = [&](const char *way, int pieces, bool two) {
            std::vector<double> times;
            for (int k = 0; k < 9; k++) {
                double t = now();
                for (size_t i = 0; i < 100; i++) for (int p = 0; p < pieces; p++)
                    T(cudaMemcpyAsync(to + i % 8 * one + p * (one / pieces), from + (i * 37 + k * 11) % many * one + p * (one / pieces), one / pieces, cudaMemcpyHostToDevice, two && (i * pieces + p) % 2 ? b : a));
                T(cudaStreamSynchronize(a)); T(cudaStreamSynchronize(b));
                if (k) times.push_back((now() - t) / 100 * 1e6);
            }
            std::sort(times.begin(), times.end());
            printf("%-34s %-22s %6.1f us (%.1f to %.1f), %5.1f GB/s\n", names[kind], way, times[4], times[0], times[7], one / times[4] / 1e3);
        };
        time("one stream", 1, false); time("two streams", 1, true); time("halves, two streams", 2, true);
    }
}
