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

// The same for heads of 128 numbers, with other rounding. A block has all questions of the heads that share keys, so that each key and value is loaded
// once, 16 tokens at a time, and one part of the tokens. `draft_join` puts the parts together. A block has 128 threads.
static constexpr int DRAFT_ROWS = 16, DRAFT_PARTS = 8;

__global__ void draft_parts(const float *__restrict__ q, const float *__restrict__ k, const float *__restrict__ v, const float *__restrict__ ring_k,
                            const float *__restrict__ ring_v, float *__restrict__ out, int n, int start, int first, int heads, int kv_heads,
                            int window, int room, int each, int parts) {
    extern __shared__ __align__(16) float shared[];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, own = blockIdx.x, part = blockIdx.y;
    const int sharing = heads / kv_heads, asked = n * sharing, width = kv_heads * 128, end = start + n;
    // The questions, the results, the keys, the scores, and for each question the largest score, the sum of the chances and the last fade.
    float *asks = shared, *acc = asks + asked * 128, *held = acc + asked * 128, *scores = held + DRAFT_ROWS * 128;
    float *most = scores + asked * DRAFT_ROWS, *all = most + asked, *fade = all + asked;
    for (int a = 0; a < asked; a++) {
        asks[a * 128 + tid] = q[((size_t)(a / sharing) * heads + own * sharing + a % sharing) * 128 + tid];
        acc[a * 128 + tid] = 0.0f;
    }
    if (tid < asked) { most[tid] = -1e30f; all[tid] = 0.0f; }
    const int until = min(first + (part + 1) * each * DRAFT_ROWS, end);
    for (int from = first + part * each * DRAFT_ROWS; from < until; from += DRAFT_ROWS) {
        float value[DRAFT_ROWS];
        #pragma unroll
        for (int i = 0; i < DRAFT_ROWS; i++) {
            const int at = min(from + i, until - 1);
            const size_t row = (size_t)(at < start ? at % room : at - start) * width + own * 128 + tid;
            held[i * 128 + tid] = (at < start ? ring_k : k)[row];
            value[i] = (at < start ? ring_v : v)[row];
        }
        __syncthreads();
        for (int pair = warp; pair < asked * DRAFT_ROWS; pair += 4) {
            const int a = pair / DRAFT_ROWS, i = pair % DRAFT_ROWS, at = from + i;
            const float4 *one = (const float4 *)(asks + a * 128), *other = (const float4 *)(held + i * 128);
            const float4 x = one[lane], y = other[lane];
            float dot = warp_sum(fmaf(x.x, y.x, fmaf(x.y, y.y, fmaf(x.z, y.z, x.w * y.w)))) * 0.08838834764831845f;
            if (at >= until || at <= start + a / sharing - window) dot = -INFINITY;
            if (lane == 0) scores[pair] = dot;
        }
        __syncthreads();
        if (tid < asked) {
            float *mine = scores + tid * DRAFT_ROWS, next = most[tid], sum = 0.0f;
            for (int i = 0; i < DRAFT_ROWS; i++) next = fmaxf(next, mine[i]);
            for (int i = 0; i < DRAFT_ROWS; i++) { mine[i] = expf(mine[i] - next); sum += mine[i]; }
            fade[tid] = expf(most[tid] - next);
            all[tid] = fmaf(all[tid], fade[tid], sum);
            most[tid] = next;
        }
        __syncthreads();
        for (int a = 0; a < asked; a++) {
            float sum = acc[a * 128 + tid] * fade[a];
            #pragma unroll
            for (int i = 0; i < DRAFT_ROWS; i++) sum = fmaf(scores[a * DRAFT_ROWS + i], value[i], sum);
            acc[a * 128 + tid] = sum;
        }
        __syncthreads();
    }
    float2 *marks = (float2 *)(out + (size_t)parts * n * heads * 128);
    for (int a = 0; a < asked; a++) {
        const size_t to = ((size_t)part * n + a / sharing) * heads + own * sharing + a % sharing;
        out[to * 128 + tid] = acc[a * 128 + tid];
        if (tid == 0) marks[to] = make_float2(most[a], all[a]);
    }
}

__global__ void draft_join(const float *__restrict__ in, float *__restrict__ out, int n, int heads, int parts) {
    const size_t own = (size_t)blockIdx.y * heads + blockIdx.x, step = (size_t)n * heads;
    const float2 *marks = (const float2 *)(in + parts * step * 128) + own;
    float2 mark[DRAFT_PARTS];
    float top = -INFINITY, all = 0.0f, sum = 0.0f;
    for (int i = 0; i < parts; i++) { mark[i] = marks[i * step]; top = fmaxf(top, mark[i].x); }
    for (int i = 0; i < parts; i++) {
        const float by = expf(mark[i].x - top);
        all = fmaf(by, mark[i].y, all);
        sum = fmaf(by, in[(i * step + own) * 128 + threadIdx.x], sum);
    }
    out[own * 128 + threadIdx.x] = sum / all;
}

static uint32_t blocks_for(uint64_t count) {
    uint64_t blocks = (count + 255) / 256;
    return blocks > 65535 ? 65535 : (uint32_t)blocks;
}

extern "C" {

// `draft_attend` below may also overwrite the rest of `out` behind the results.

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
    const uint64_t rows = (uint64_t)start - first + n, asked = (uint64_t)n * (heads / kv_heads), result = (uint64_t)n * heads * 128;
    const uint64_t shared = (asked * (256 + DRAFT_ROWS + 3) + DRAFT_ROWS * 128) * 4;
    // The parts go behind the results, always to the same place, since a card runs one stream's kernels in order.
    if (size == 128 && asked <= 128 && shared <= 48 * 1024 && window <= room && out->len / 4 >= result + DRAFT_PARTS * (result + 2 * (uint64_t)n * heads)) {
        const uint32_t runs = (uint32_t)((rows + DRAFT_ROWS - 1) / DRAFT_ROWS), each = (runs + DRAFT_PARTS - 1) / DRAFT_PARTS, parts = (runs + each - 1) / each;
        draft_parts<<<dim3(kv_heads, parts), 128, shared>>>(F(q), F(k), F(v), F(ring_k), F(ring_v), F(out) + result, (int)n, (int)start, (int)first, (int)heads, (int)kv_heads, (int)window, (int)room, (int)each, (int)parts);
        error = cudaGetLastError();
        if (error) return error;
        draft_join<<<dim3(heads, n), 128>>>(F(out) + result, F(out), (int)n, (int)heads, (int)parts);
        return cudaGetLastError();
    }
    draft_attend<<<dim3(heads, n), size>>>(F(q), F(k), F(v), F(ring_k), F(ring_v), F(out), (int)n, (int)start, (int)first, (int)heads, (int)kv_heads, (int)size, (int)window, (int)room);
    return cudaGetLastError();
}

}
