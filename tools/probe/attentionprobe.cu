// Times ways to compute attention's weights and sums for a single token on each card, and compares their bits with the engine's kernels.
// Every call takes another block's keys and values, as in the engine, so that they don't come from the L2.
// nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: attentionprobe [CARD]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "layers.cu"
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// `match` with a warp for each key. A warp loads its key and all heads' queries before it computes with them.
template <int KIND, int SHARED, int WARPS>
__global__ void match_one(const float *__restrict__ queries, const uint32_t *__restrict__ cache, const uint32_t *__restrict__ list, float *__restrict__ weights,
                          int tokens, int size, int capacity, int group, int room, int gated) {
    int j = blockIdx.x * WARPS + threadIdx.x / LANES, kv = blockIdx.y, lane = threadIdx.x % LANES;
    int at = chosen_at(list, j, tokens, group);
    if (at < 0) return;
    const uint32_t *key = cache + ((size_t)kv * capacity + at) * kv_words(KIND, size);
    float root = 1.0f / sqrtf((float)size), sums[SHARED] = {};
    for (int i = lane; i < size / 4; i += LANES) {
        float4 a = kv_four<KIND>(key, size, i), b[SHARED];
        #pragma unroll
        for (int h = 0; h < SHARED; h++) b[h] = ((const float4 *)(queries + (size_t)(kv * SHARED + h) * (1 + gated) * size))[i];
        #pragma unroll
        for (int h = 0; h < SHARED; h++) sums[h] = fmaf(a.w, b[h].w, fmaf(a.z, b[h].z, fmaf(a.y, b[h].y, fmaf(a.x, b[h].x, sums[h]))));
    }
    #pragma unroll
    for (int far = 16; far; far >>= 1)
        #pragma unroll
        for (int h = 0; h < SHARED; h++) sums[h] += __shfl_xor_sync(0xffffffffu, sums[h], far);
    if (lane == 0)
        #pragma unroll
        for (int h = 0; h < SHARED; h++) weights[(size_t)(kv * SHARED + h) * room + j] = sums[h] * root;
}

// `collect` for one token. A block has THREADS numbers of a head's values, and each thread loads AHEAD keys' values before it adds them, in the same order.
template <int KIND, int SHARED, int THREADS, int AHEAD>
__global__ void collect_one(const uint32_t *__restrict__ cache, const uint32_t *__restrict__ list, const float *__restrict__ weights, float *__restrict__ parts,
                            int tokens, int size, int capacity, int group, int room, int count) {
    __shared__ float own[SHARED][KEYS];
    __shared__ int places[KEYS];
    int kv = blockIdx.y, first = blockIdx.x * KEYS, tid = threadIdx.x, i = blockIdx.z * THREADS + tid;
    for (int at = tid; at < KEYS * SHARED; at += THREADS) own[at / KEYS][at % KEYS] = weights[(size_t)(kv * SHARED + at / KEYS) * room + first + at % KEYS];
    for (int j = tid; j < KEYS; j += THREADS) places[j] = chosen_at(list, first + j, tokens, group);
    __syncthreads();
    float sums[SHARED] = {};
    for (int j = 0; j < KEYS && places[j] >= 0; j += AHEAD) {
        float values[AHEAD];
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) {
            int at = places[j + u];
            values[u] = at >= 0 ? kv_one<KIND>(cache + ((size_t)kv * capacity + at) * kv_words(KIND, size), size, i) : 0;
        }
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (places[j + u] >= 0)
            #pragma unroll
            for (int h = 0; h < SHARED; h++) sums[h] = fmaf(own[h][j + u], values[u], sums[h]);
    }
    #pragma unroll
    for (int h = 0; h < SHARED; h++) parts[((size_t)(kv * SHARED + h) * count + blockIdx.x) * size + i] = sums[h];
}

template <int SHARED> void compare(int d, const char *name, int kvs, int gated, int group, int most, int tokens) {
    const int size = 256, capacity = 4096, copies = 12, heads = kvs * SHARED;
    int chunks = ((most + 1) * group + 63) / 64, room = chunks * KEYS, count = std::min((tokens + KEYS - 1) / KEYS, chunks), whole = tokens / group;
    size_t one = (size_t)kvs * capacity * size, all = one * copies;
    std::vector<float> data(all), q((size_t)heads * 2 * size);
    uint32_t s = 12345;
    for (auto &v : data) { s = s * 1664525u + 1013904223u; v = (float)(int)s * 4.6e-10f; }
    for (auto &v : q) { s = s * 1664525u + 1013904223u; v = (float)(int)s * 4.6e-10f; }
    std::vector<uint32_t> list(most + 1);
    list[0] = std::min(whole, most);
    for (int i = 0; i < (int)list[0]; i++) list[1 + i] = i + (whole > most && i > 7 ? whole - most : 0);
    float *keys, *queries, *weights, *parts; uint32_t *chosen;
    T(cudaMalloc(&keys, 4 * all)); T(cudaMalloc(&queries, 4 * q.size())); T(cudaMalloc(&weights, 4ul * heads * room)); T(cudaMalloc(&parts, 4ul * heads * count * size)); T(cudaMalloc(&chosen, 4 * list.size()));
    T(cudaMemcpy(keys, data.data(), 4 * all, cudaMemcpyHostToDevice)); T(cudaMemcpy(queries, q.data(), 4 * q.size(), cudaMemcpyHostToDevice)); T(cudaMemcpy(chosen, list.data(), 4 * list.size(), cudaMemcpyHostToDevice));
    printf("card %d, %s, %d tokens, %d x %d blocks, %.2f MB\n", d, name, tokens, count, kvs, 4.0 * kvs * std::min(tokens, (most + 1) * group) * size / 1e6);
    T(cudaMemset(weights, 0, 4ul * heads * room)); T(cudaMemset(parts, 0, 4ul * heads * count * size));
    std::vector<float> want, got;
    double before = 0;
    auto time = [&](const char *way, bool keep, float *result, size_t many, auto run) {
        std::vector<double> times;
        for (int k = 0; k < 9; k++) {
            T(cudaDeviceSynchronize());
            double t = now();
            for (int r = 0; r < 200; r++) run((uint32_t *)keys + (r % copies) * one);
            T(cudaDeviceSynchronize());
            if (k) times.push_back((now() - t) / 200 * 1e6);
        }
        std::sort(times.begin(), times.end());
        run((uint32_t *)keys + 5 * one);
        T(cudaGetLastError()); got.resize(many);
        T(cudaMemcpy(got.data(), result, 4 * many, cudaMemcpyDeviceToHost));
        if (keep) { want = got; before = times[4]; }
        size_t other = 0;
        for (size_t i = 0; i < many; i++) other += memcmp(&got[i], &want[i], 4) != 0;
        printf("  %-28s %6.1f us (%.1f to %.1f), %+5.1f%%, %zu other bits\n", way, times[4], times[0], times[7], 100 * (times[4] / before - 1), other);
    };
    int before_ = tokens - 1;
    dim3 grid(count, kvs, 1);
    size_t nw = (size_t)heads * room, np = (size_t)heads * count * size;
    time("match now", true, weights, nw, [&](uint32_t *k) { match<KV_F32><<<grid, 256>>>(queries, k, chosen, weights, before_, heads, SHARED, size, capacity, group, most, room, gated); });
#define MATCH_ONE(WARPS) time("match, " #WARPS " keys a block", false, weights, nw, [&](uint32_t *k) { match_one<KV_F32, SHARED, WARPS><<<dim3(count * KEYS / WARPS, kvs), WARPS * 32>>>(queries, k, chosen, weights, tokens, size, capacity, group, room, gated); });
    MATCH_ONE(2) MATCH_ONE(4) MATCH_ONE(8)
    soften<<<dim3(heads, 1), 256>>>(chosen, weights, before_, heads, group, most, room);
    time("collect now", true, parts, np, [&](uint32_t *v) { collect<KV_F32><<<grid, size>>>(v, chosen, weights, parts, before_, heads, SHARED, size, capacity, group, most, room); });
#define COLLECT_ONE(THREADS, AHEAD) time("collect, " #THREADS " threads, " #AHEAD " ahead", false, parts, np, [&](uint32_t *v) { collect_one<KV_F32, SHARED, THREADS, AHEAD><<<dim3(count, kvs, size / THREADS), THREADS>>>(v, chosen, weights, parts, tokens, size, capacity, group, room, count); });
    COLLECT_ONE(256, 8) COLLECT_ONE(256, 16) COLLECT_ONE(256, 32) COLLECT_ONE(128, 16) COLLECT_ONE(128, 32) COLLECT_ONE(64, 16) COLLECT_ONE(64, 32)
    for (void *p : {(void *)keys, (void *)queries, (void *)weights, (void *)parts, (void *)chosen}) T(cudaFree(p));
}

int main(int argc, char **argv) {
    int from = argc > 1 ? atoi(argv[1]) : 0, to = argc > 1 ? from + 1 : 2;
    for (int d = from; d < to; d++) {
        T(cudaSetDevice(d));
        for (int tokens : {397, 2203}) {
            compare<8>(d, "Qwen4", 2, 1, 4, 512, tokens);
            compare<16>(d, "NemoChonk", 1, 0, 1, 2048, tokens);
        }
    }
}
