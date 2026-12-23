// Times single experts with the readers of readers.h, which load first, against `inner_pairs` and `outer_pairs`, and compares the bits.
// Every call takes other experts. nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim.
// Run: readerprobe CARD FORMAT [PRESENT]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "experts.cu"
bool has_tensor(int device) { return device == 0; }
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// How the engine read MXFP4 before.
template <> struct Pairs<MXFP4> {
    static constexpr int PAIR = 2;
    // A weight has a sign, two bits of exponent and one of mantissa, just as a float has. In a float's place it is 2^-126 times
    // what it stands for (without an exponent too, since a float without one works alike), and the scale makes up for that.
    __device__ __forceinline__ static float tiny(uint32_t word, int at) {
        uint32_t sign = word << (28 - at), rest = at <= 22 ? word << ((22 - at) & 31) : word >> ((at - 22) & 31);
        return __uint_as_float((sign & 0x80000000u) | (rest & 0x01c00000u));
    }
    __device__ __forceinline__ static void unpack(const uint8_t *row, int start, int v, float *low, float *high) {
        const uint8_t *block = row + ((start + v) >> 2) * MXFP4::size;
        uint32_t e = *block;
        uint2 q = two_words(block + 1 + (v & 1) * 8);
        // 2^(e - 127), times 2^126 if a float can hold that. It can for all but absurdly large weights.
        bool usual = e <= 128;
        float scale = __uint_as_float(usual ? (e + 126) << 23 : (e - 1) << 23);
        #pragma unroll
        for (int w = 0; w < 2; w++) {
            uint32_t word = w ? q.y : q.x;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                low[4 * w + j] = tiny(word, 8 * j) * scale;
                high[4 * w + j] = tiny(word, 8 * j + 4) * scale;
            }
        }
        if (!usual) for (int j = 0; j < 8; j++) { low[j] = low[j] * 0x1p126f * 2.0f; high[j] = high[j] * 0x1p126f * 2.0f; }
    }
};

template <> struct Rows<MXFP4> { static constexpr int INNER = 2, OUTER = 1; };

static int card, present;
template <typename F, bool GATED> void compare(const char *name, int hidden, int inside, int used) {
    const int sets = 6, count = 64, wide = hidden / F::len, narrow = inside / F::len;
    size_t one = (size_t)inside * wide * F::size, two = (size_t)hidden * narrow * F::size;
    std::vector<uint8_t> bytes((2 * one + two) * count);
    uint64_t seed = 88172645463325252ull;
    for (size_t i = 0; i + 8 <= bytes.size(); i += 8) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; memcpy(&bytes[i], &seed, 8); }
    // Sane scales: half floats near 0.01, or powers of two near 1.
    for (size_t i = 0; i < bytes.size() / F::size; i++) {
        uint8_t *b = &bytes[i * F::size];
        if (F::size == 17) b[0] = i % 97 ? 112 + b[0] % 16 : b[0] % 129;
        else for (int at : {F::size == 210 ? 208 : 0, F::size == 144 || F::size == 176 ? 2 : F::size == 210 ? 208 : 0}) b[at + 1] = (b[at + 1] & 0x83) | 0x20;
    }
    std::vector<float> x(hidden), shares(used), want, got; std::vector<uint32_t> slots(used * sets);
    for (int i = 0; i < hidden; i++) x[i] = sinf(i * 0.7f);
    for (int u = 0; u < used; u++) shares[u] = 0.1f + 0.01f * u;
    for (int u = 0; u < used * sets; u++) slots[u] = u * 3 % used >= present ? 0xffffffffu : (u * 7 + 3) % count;
    uint8_t *w; float *in, *mid, *out, *by; uint32_t *at;
    T(cudaMalloc(&w, bytes.size())); T(cudaMalloc(&in, 4 * hidden)); T(cudaMalloc(&mid, 4 * used * inside)); T(cudaMalloc(&out, 4 * hidden)); T(cudaMalloc(&by, 4 * used)); T(cudaMalloc(&at, 4 * used * sets));
    T(cudaMemset(mid, 0, 4 * used * inside)); T(cudaMemset(out, 0, 4 * hidden));
    T(cudaMemcpy(w, bytes.data(), bytes.size(), cudaMemcpyHostToDevice)); T(cudaMemcpy(in, x.data(), 4 * hidden, cudaMemcpyHostToDevice));
    T(cudaMemcpy(by, shares.data(), 4 * used, cudaMemcpyHostToDevice)); T(cudaMemcpy(at, slots.data(), 4 * used * sets, cudaMemcpyHostToDevice));
    const uint8_t *g = w, *u = w + one * count, *down = w + 2 * one * count;
    double before = 0;
    auto time = [&](const char *way, double mb, float *result, size_t many, bool keep, auto run) {
        std::vector<double> times;
        for (int k = 0; k < 8; k++) { T(cudaDeviceSynchronize()); double t = now(); for (int r = 0; r < 200; r++) run(at + r % sets * used); T(cudaDeviceSynchronize()); if (k) times.push_back((now() - t) / 200 * 1e6); }
        std::sort(times.begin(), times.end());
        size_t other = 0, odd = 0; got.resize(many * sets);
        for (int s = 0; s < sets; s++) { run(at + s * used); T(cudaGetLastError()); T(cudaMemcpy(got.data() + s * many, result, 4 * many, cudaMemcpyDeviceToHost)); }
        if (keep) { want = got; before = times[3]; }
        for (size_t i = 0; i < got.size(); i++) { other += memcmp(&got[i], &want[i], 4) != 0; odd += !std::isfinite(got[i]); }
        printf("card %d %s %d of %d %-20s %6.1f us (%.1f to %.1f), %4.0f GB/s, %+5.1f%%, %zu of %zu other, %zu not finite\n", card, name, present, used, way, times[3], times[0], times[6], mb / times[3] * 1e3, 100 * (times[3] / before - 1), other, got.size(), odd);
    };
    double a = (GATED + 1) * one * present / 1e6, b = two * present / 1e6;
    constexpr int I = Rows<F>::INNER, O = Rows<F>::OUTER;
    auto old = [&](uint32_t *s) { inner_pairs<F, GATED, I><<<dim3((inside + 8 * I - 1) / (8 * I), used), 128>>>(g, u, s, in, mid, wide, inside, used, count); };
    time("inner before", a, mid, used * inside, true, old);
#define IN(ROWS, WARPS) time("inner " #ROWS " rows " #WARPS "w", a, mid, used * inside, false, [&](uint32_t *s) { inner_first<F, GATED, ROWS><<<dim3((inside + 2 * ROWS * WARPS - 1) / (2 * ROWS * WARPS), used), WARPS * 32>>>(g, u, s, in, mid, wide, inside, used, count); });
    IN(1, 4) IN(2, 4) IN(4, 4) IN(2, 2)
    old(at);
    time("outer before", b, out, hidden, true, [&](uint32_t *s) { outer_pairs<F, O><<<dim3((hidden + 2 * O - 1) / (2 * O), 1), 256>>>(down, s, by, mid, out, narrow, hidden, used, count, 0); });
#define OUT(ROWS) time("outer " #ROWS " rows", b, out, hidden, false, [&](uint32_t *s) { outer_first<F, ROWS><<<dim3((hidden + 2 * ROWS - 1) / (2 * ROWS), 1), used * 32>>>(down, s, by, mid, out, narrow, hidden, used, count, 0); });
    OUT(2) OUT(4)
}

int main(int argc, char **argv) {
    card = atoi(argv[1]);
    T(cudaSetDevice(card));
    std::string f = argc > 2 ? argv[2] : "";
    present = argc > 3 ? atoi(argv[3]) : f == "MXFP4" ? 10 : 8;
    if (f == "Q4_K") compare<Q45K<false>, true>("Q4_K", 2048, 512, 8);
    if (f == "Q5_K") compare<Q45K<true>, true>("Q5_K", 2048, 512, 8);
    if (f == "MXFP4") compare<MXFP4, false>("MXFP4", 768, 4096, 10);
}
