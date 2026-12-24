// CUDA 12.9 kernels for Muse Glimmer's drafter, a DFlash2 model (sm_60 and sm_86). What they compute follows llama.cpp's `dflash.cpp` and
// `dflash2.cpp` (MIT licence, Copyright (c) 2023-2026 The ggml authors).
#include "parts.h"

// The big model's hidden states after `taps` of its blocks lie one block after another, with room for `most` tokens each. The drafter wants
// those of one token side by side.
__global__ void draft_gather(const float *__restrict__ src, float *__restrict__ dst, int taps, int most, int hidden, uint64_t count) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t run = i / hidden, token = run / taps, tap = run % taps;
        dst[i] = src[(tap * most + token) * hidden + i % hidden];
    }
}

// RMSNorm of each head, and then the turn by its place, of the numbers k and k + size / 2 together. A block has `size` threads.
__global__ void draft_turn(float *x, const float *w, int heads, int size, int start, float eps, float base) {
    __shared__ float share[16], held[256];
    const int tid = threadIdx.x, half = size / 2;
    float *own = x + ((size_t)blockIdx.y * heads + blockIdx.x) * size;
    const float v = own[tid], by = 1.0f / sqrtf(block_sum(v * v, share) / (float)size + eps);
    held[tid] = v * by * w[tid];
    __syncthreads();
    if (tid < half) {
        const double angle = (double)(start + (int)blockIdx.y) / pow((double)base, (double)tid / (double)half);
        const float c = (float)cos(angle), s = (float)sin(angle), a = held[tid], b = held[tid + half];
        own[tid] = a * c - b * s;
        own[tid + half] = a * s + b * c;
    }
}

// Rows for the tokens from `start` on go to their places in a ring of `room` rows.
__global__ void draft_ring(const float *__restrict__ src, float *__restrict__ ring, int start, int width, int room) {
    const float *from = src + (size_t)blockIdx.x * width;
    float *to = ring + (size_t)((start + (int)blockIdx.x) % room) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) to[i] = from[i];
}

// Each number becomes a mix of itself and the one of the token before, if there is one. `by` has the shares of a run of `size` numbers, for
// both sides of a layer, and `base` what is added to them.
__global__ void draft_mix(const float *__restrict__ x, const float *__restrict__ by, const float *__restrict__ base, float *__restrict__ out,
                          int groups, int size, int side, uint64_t count) {
    const int hidden = groups * size;
    for (uint64_t at = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; at < count; at += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t token = at / hidden;
        const int i = (int)(at % hidden);
        const float *own = by + (token * 4 + 2 * side) * groups + i / size, *fixed = base + (size_t)(2 * side) * hidden + i;
        float sum = (own[0] + fixed[0]) * x[at];
        if (token > 0) sum = fmaf(own[groups] + fixed[hidden], x[at - hidden], sum);
        out[at] = sum;
    }
}

// The tokens that are drafted see each other, all of them, and those of the ring from `first` on that lie in the window. A block for each head
// of each token, with a thread for each number of a head.
static constexpr int DRAFT_RUN = 1024;

__global__ void draft_attend(const float *__restrict__ q, const float *__restrict__ k, const float *__restrict__ v, const float *__restrict__ ring_k,
                             const float *__restrict__ ring_v, float *__restrict__ out, int n, int start, int first, int heads, int kv_heads, int size,
                             int window, int room) {
    __shared__ float share[16], scores[DRAFT_RUN];
    const int head = blockIdx.x, token = blockIdx.y, tid = threadIdx.x, lane = tid % 32, warp = tid / 32, warps = size / 32;
    const int width = kv_heads * size, column = head / (heads / kv_heads) * size;
    const int lo = max(first, start + token + 1 - window), end = start + n;
    const float scale = 1.0f / sqrtf((float)size), *own = q + ((size_t)token * heads + head) * size;
    auto row = [&](const float *ring, const float *fresh, int at) { return (at < start ? ring + (size_t)(at % room) * width : fresh + (size_t)(at - start) * width) + column; };
    float asks[8];
    for (int part = 0; part < warps; part++) asks[part] = own[32 * part + lane];
    float most = -1e30f, all = 0.0f, acc = 0.0f;
    for (int from = lo; from < end; from += DRAFT_RUN) {
        const int count = min(DRAFT_RUN, end - from);
        float top = -1e30f;
        for (int i = warp; i < count; i += warps) {
            const float *key = row(ring_k, k, from + i) + lane;
            float dot = 0.0f;
            for (int part = 0; part < warps; part++) dot = fmaf(asks[part], key[32 * part], dot);
            dot = warp_sum(dot) * scale;
            if (lane == 0) scores[i] = dot;
            top = fmaxf(top, dot);
        }
        __syncthreads();
        if (lane == 0) share[warp] = top;
        __syncthreads();
        float next = most;
        for (int i = 0; i < warps; i++) next = fmaxf(next, share[i]);
        __syncthreads();
        const float fade = expf(most - next);
        float sum = 0.0f;
        for (int i = tid; i < count; i += size) {
            scores[i] = expf(scores[i] - next);
            sum += scores[i];
        }
        all = fmaf(all, fade, block_sum(sum, share));
        __syncthreads();
        float part = 0.0f;
        for (int i = 0; i < count; i++) part = fmaf(scores[i], row(ring_v, v, from + i)[tid], part);
        acc = fmaf(acc, fade, part);
        most = next;
        __syncthreads();
    }
    out[((size_t)token * heads + head) * size + tid] = acc / all;
}

static uint32_t blocks_for(uint64_t count) {
    uint64_t blocks = (count + 255) / 256;
    return blocks > 65535 ? 65535 : (uint32_t)blocks;
}

extern "C" {

uint32_t shim_draft_gather(const Allocation *src, const Allocation *dst, uint32_t n, uint32_t taps, uint32_t most, uint32_t hidden) {
    if (!n || !taps || !hidden) return 0;
    REFUSE_IF(n > most);
    START(src);
    const uint64_t count = (uint64_t)n * taps * hidden;
    draft_gather<<<blocks_for(count), 256>>>(F(src), F(dst), (int)taps, (int)most, (int)hidden, count);
    return cudaGetLastError();
}

uint32_t shim_draft_turn(const Allocation *x, const Allocation *w, uint32_t w_off, uint32_t n, uint32_t heads, uint32_t size, uint32_t start, float eps, float base) {
    if (!n || !heads) return 0;
    REFUSE_IF(size == 0 || size > 256 || size % 32 != 0);
    START(x);
    draft_turn<<<dim3(heads, n), size>>>(F(x), F(w) + w_off, (int)heads, (int)size, (int)start, eps, base);
    return cudaGetLastError();
}

uint32_t shim_draft_ring(const Allocation *src, const Allocation *ring, uint32_t n, uint32_t start, uint32_t width, uint32_t room) {
    if (!n || !width) return 0;
    REFUSE_IF(n > room || start > 0x7fffffffu - n);
    START(src);
    draft_ring<<<n, 256>>>(F(src), F(ring), (int)start, (int)width, (int)room);
    return cudaGetLastError();
}

uint32_t shim_draft_mix(const Allocation *x, const Allocation *by, const Allocation *base, const Allocation *out, uint32_t n, uint32_t groups, uint32_t size, uint32_t side) {
    if (!n || !groups || !size) return 0;
    REFUSE_IF(side > 1 || x->address == out->address);
    START(x);
    const uint64_t count = (uint64_t)n * groups * size;
    draft_mix<<<blocks_for(count), 256>>>(F(x), F(by), F(base), F(out), (int)groups, (int)size, (int)side, count);
    return cudaGetLastError();
}

uint32_t shim_draft_attend(const Allocation *q, const Allocation *k, const Allocation *v, const Allocation *ring_k, const Allocation *ring_v, const Allocation *out,
                           uint32_t n, uint32_t start, uint32_t first, uint32_t heads, uint32_t kv_heads, uint32_t size, uint32_t window, uint32_t room) {
    if (!n || !heads) return 0;
    REFUSE_IF(size == 0 || size > 256 || size % 32 != 0 || kv_heads == 0 || heads % kv_heads != 0);
    REFUSE_IF(first > start || start - first > room || start > 0x7fffffffu - n || window == 0 || window > 0x7fffffffu);
    START(q);
    draft_attend<<<dim3(heads, n), size>>>(F(q), F(k), F(v), F(ring_k), F(ring_v), F(out), (int)n, (int)start, (int)first, (int)heads, (int)kv_heads, (int)size, (int)window, (int)room);
    return cudaGetLastError();
}

}
