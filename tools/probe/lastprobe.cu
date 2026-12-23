// Times the small kernels of the experts and of NemoChonk's streams at their real sizes against new ones, and compares the bits.
// nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: lastprobe CARD
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "experts.cu"
#include "nemochonk.cu"
bool has_tensor(int device) { return device == 0; }
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// F32 with two loads of 16 bytes for eight of 4. In the engine it took only 2 to 6% less time, so it was left out.
struct F32Fours {
    static constexpr int len = 8, size = 32;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int, int g, float *out) {
        float4 a = ((const float4 *)row)[2 * g], b = ((const float4 *)row)[2 * g + 1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w; out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    }
};
template <typename Format, int AT_ONCE, bool WIDE>
__global__ void multiply_now(const uint8_t *weights, int blocks, int rows, const float *x, float *y, int count) {
    __shared__ float share[8];
    int warp = threadIdx.x / 32, row = blockIdx.x, columns = blocks * Format::len;
    if (row >= rows) return;
    const uint8_t *own = weights + (size_t)row * blocks * Format::size;
    float sum = 0;
    for (int g = threadIdx.x; g < columns / 8; g += 256) {
        float w[8];
        Format::unpack(own, blocks, g, w);
        const float4 *in = (const float4 *)x + 2 * g;
        sum = eight(w, in[0], in[1], sum);
    }
    for (int far = 16; far; far >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, far);
    if (threadIdx.x % 32 == 0) share[warp] = sum;
    __syncthreads();
    if (threadIdx.x) return;
    for (int w = 1; w < 8; w++) sum += share[w];
    y[row] = sum;
}
int main(int argc, char **argv) {
    int card = argc > 1 ? atoi(argv[1]) : 0;
    T(cudaSetDevice(card));
    // Weights that rotate, so that no call finds its own in the cache.
    const size_t room = (size_t)256 << 20; const int most = 32;
    std::vector<uint8_t> bytes(room); uint64_t seed = 88172645463325252ull;
    auto next = [&] { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; };
    for (size_t i = 0; i < room; i += 8) { uint64_t v = next(); memcpy(&bytes[i], &v, 8); }
    for (size_t i = 0; i + 34 <= room; i += 34) bytes[i + 1] = (bytes[i + 1] & 0x83) | 0x1c;
    std::vector<float> x(65536 * 8); for (size_t i = 0; i < x.size(); i++) x[i] = sinf(i * 0.7f) * (i % 5 ? 1 : 3);
    std::vector<uint32_t> map(1024); for (int i = 0; i < 1024; i++) map[i] = i % 3 ? i * 7 : NOWHERE;
    uint8_t *w; float *in, *out, *by, *floats; uint32_t *where, *slots, *chosen;
    T(cudaMalloc(&w, room)); T(cudaMalloc(&in, 4 * x.size())); T(cudaMalloc(&out, 4 << 20)); T(cudaMalloc(&by, 4096)); T(cudaMalloc(&where, 4096)); T(cudaMalloc(&slots, 4096)); T(cudaMalloc(&chosen, 4096)); T(cudaMalloc(&floats, room));
    T(cudaMemcpy(w, bytes.data(), room, cudaMemcpyHostToDevice)); T(cudaMemcpy(in, x.data(), 4 * x.size(), cudaMemcpyHostToDevice)); T(cudaMemcpy(where, map.data(), 4096, cudaMemcpyHostToDevice));
    { std::vector<float> f(room / 4); for (float &v : f) v = (float)(int32_t)next() / 2147483648.0f; T(cudaMemcpy(floats, f.data(), room, cudaMemcpyHostToDevice)); }
    float some[16]; for (int i = 0; i < 16; i++) some[i] = 0.3f + 0.05f * i;
    T(cudaMemcpy(by, some, 64, cudaMemcpyHostToDevice));
    std::vector<uint32_t> zeros(1024); for (int i = 0; i < 1024; i++) zeros[i] = i; T(cudaMemcpy(slots, zeros.data(), 4096, cudaMemcpyHostToDevice));
    std::vector<uint8_t> want, got; double before = 0;
    auto time = [&](const char *way, bool keep, std::vector<std::pair<void *, size_t>> results, auto run) {
        std::vector<double> times; size_t other = 0, total = 0;
        for (int k = 0; k < 10; k++) { T(cudaDeviceSynchronize()); double t = now(); for (int r = 0; r < 200; r++) run(r % most); T(cudaDeviceSynchronize()); if (k) times.push_back((now() - t) / 200 * 1e6); }
        std::sort(times.begin(), times.end());
        got.clear();
        for (int s = 0; s < most; s++) {
            for (auto &r : results) T(cudaMemset(r.first, 0, r.second));
            run(s); T(cudaGetLastError());
            for (auto &r : results) { size_t at = got.size(); got.resize(at + r.second); T(cudaMemcpy(got.data() + at, r.first, r.second, cudaMemcpyDeviceToHost)); }
        }
        if (keep) { want = got; before = times[4]; }
        for (size_t i = 0; i < got.size(); i += 4) { other += memcmp(&got[i], &want[i], 4) != 0; total++; }
        printf("card %d %-28s %5.1f us (%.1f to %.1f), %+5.1f%%, %zu of %zu other bits\n", card, way, times[4], times[0], times[8], 100 * (times[4] / before - 1), other, total);
    };
    // The router's product.
    for (int rows : {257, 512}) {
        int columns = rows == 257 ? 2048 : 3072; size_t one = (size_t)rows * columns * 4;
        auto at = [&](int s) { return (const uint8_t *)floats + s % (room / one) * one; };
        printf("%d x %d floats\n", rows, columns);
        time("floats now", true, {{out, 4 * (size_t)rows}}, [&](int s) { multiply_now<F32, 1, true><<<rows, 256>>>(at(s), columns / 8, rows, in, out, 1); });
        time("floats, 16 bytes a load", false, {{out, 4 * (size_t)rows}}, [&](int s) { multiply_now<F32Fours, 1, true><<<rows, 256>>>(at(s), columns / 8, rows, in, out, 1); });
    }
    // The shared expert, 512 inner values of 2,048, and an odd number of rows.
    for (int rows : {512, 509}) {
        size_t one = (size_t)rows * 64 * 34; one = (one + 255) / 256 * 256;
        auto up = [&](int s) { return w + s * 34 * 128 * 512; };
        std::vector<std::pair<void *, size_t>> r = {{out, 4 * (size_t)rows}};
        time("shared inner now", true, r, [&](int s) { inner<Q80><<<dim3((rows + 7) / 8, 1), 256>>>(up(s), up(s) + one, slots, in + s * 16, out, 64, rows, 1, 1); });
#define IN(ROWS, AHEAD, WARPS) time("inner " #ROWS " rows, " #AHEAD " ahead, " #WARPS "w", false, r, [&](int s) { inner_q80<ROWS, AHEAD><<<dim3((rows + ROWS * WARPS - 1) / (ROWS * WARPS), 1), WARPS * 32>>>(up(s), up(s) + one, slots, in + s * 16, out, 64, rows, 1, 1); });
        IN(1, 2, 2)
        int wide = rows == 512 ? 2048 : 2045;
        r = {{out, 4 * (size_t)wide}};
        time("shared outer now", true, r, [&](int s) { outer<Q80><<<dim3(wide, 1), 32>>>(up(s), slots, by, in + s * 16, out, 16, wide, 1, 1, 1); });
#define OUT(ROWS, AHEAD, WARPS) time("outer " #ROWS " rows, " #AHEAD " ahead, " #WARPS "w", false, r, [&](int s) { outer_q80<ROWS, AHEAD><<<dim3((wide + ROWS * WARPS - 1) / (ROWS * WARPS), 1), WARPS * 32>>>(up(s), slots, by, in + s * 16, out, 16, wide, 1, 1); });
        OUT(2, 1, 4)
    }
    // The choice of experts: lists with ties, infinities and values that aren't numbers too.
    {
        std::vector<float> f(most * 1024); for (float &v : f) v = (float)(int32_t)next() / 1e9f;
        for (int s = 0; s < most; s++) for (int i = 0; i < 1024; i++) {
            float &v = f[s * 1024 + i];
            if (s % 4 == 1) v = roundf(v);
            if (s % 4 == 2 && i % 7 == 0) v = NAN;
            if (s % 4 == 3) v = i % 5 == 0 ? INFINITY : i % 5 == 1 ? -INFINITY : v;
            if (s == 5) v = NAN;
            if (s == 9) v = -INFINITY;
            if (s == 13) v = 1;
        }
        float *lists; T(cudaMalloc(&lists, 4 * f.size())); T(cudaMemcpy(lists, f.data(), 4 * f.size(), cudaMemcpyHostToDevice));
        std::vector<std::pair<void *, size_t>> r = {{chosen, 32}, {out, 32}, {out + 64, 32}, {out + 128, 4}};
        for (int experts : {256, 250}) {
            time("route now", true, r, [&](int s) { route<<<1, 256>>>(lists + s * 1024, where, chosen, (uint32_t *)out, out + 64, experts, 8, out + 128); });
            time("route, one warp", false, r, [&](int s) { route_warp<8><<<1, 32>>>(lists + s * 1024, where, chosen, (uint32_t *)out, out + 64, experts, 8, out + 128); });
            time("route now, 32 tokens", true, {{chosen, 1024}, {out, 1024}, {out + 1024, 1024}}, [&](int s) { route<<<32, 256>>>(lists + s * 256, where, chosen, (uint32_t *)out, out + 1024, experts, 8, nullptr); });
            time("route, one warp, 32 tokens", false, {{chosen, 1024}, {out, 1024}, {out + 1024, 1024}}, [&](int s) { route_warp<8><<<32, 32>>>(lists + s * 256, where, chosen, (uint32_t *)out, out + 1024, experts, 8, nullptr); });
        }
    }
    // What a sublayer of NemoChonk reads.
    for (int hidden : {3072, 3000}) {
        std::vector<std::pair<void *, size_t>> r = {{out, 4 * (size_t)hidden}};
        time("read_streams now", true, r, [&](int s) { read_streams<<<1, 512>>>(floats + s * 65536, by, floats + s * 65536 + 40000, out, 3, hidden, 1e-6f); });
        time("read_streams, 6 ahead", false, r, [&](int s) { read_streams_ahead<3, 6><<<1, 512>>>(floats + s * 65536, by, floats + s * 65536 + 40000, out, hidden, 1e-6f); });
    }
}
