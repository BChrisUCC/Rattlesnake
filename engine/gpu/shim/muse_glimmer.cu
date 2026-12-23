// CUDA 12.9 kernels for Muse Glimmer 1.5 (sm_60 and sm_86).
#include "parts.h"

bool has_tensor(int device); // in tensor.cu

// RMSNorm: out[t, i] = x[t, i] * rsqrt(mean(x^2) + eps) * w[i]
__global__ void muse_rms_norm_weighted(const float *x, const float *w, float *out, int size, float eps) {
    __shared__ float share[16];
    const float *from = x + (size_t)blockIdx.x * size;
    float *to = out + (size_t)blockIdx.x * size;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        float v = from[i];
        sq = fmaf(v, v, sq);
    }
    float by = 1.0f / sqrtf(block_sum(sq, share) / (float)size + eps);
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        to[i] = from[i] * by * w[i];
    }
}

// Fused post-RMSNorm (eps = 1e-8) + residual add: res[t, i] += sub[t, i] * rsqrt(mean(sub^2) + eps) * w[i]
__global__ void muse_post_norm_add(float *res, const float *sub, const float *w, int size, float eps) {
    __shared__ float share[16];
    float *r = res + (size_t)blockIdx.x * size;
    const float *s = sub + (size_t)blockIdx.x * size;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        float v = s[i];
        sq = fmaf(v, v, sq);
    }
    float by = 1.0f / sqrtf(block_sum(sq, share) / (float)size + eps);
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        r[i] += s[i] * by * w[i];
    }
}

// Both norms for up to 8,192 numbers, with the same bits: a thread loads all its numbers at once instead of one after another, and keeps them for the
// second step. ADD: `muse_post_norm_add`. A block has 256 threads. Works from sm_60 on.
template <bool ADD>
__global__ void norm_ahead(const float *__restrict__ x, const float *__restrict__ w, float *__restrict__ out, int size, float eps) {
    constexpr int MOST = 32;
    __shared__ float share[16];
    const float *from = x + (size_t)blockIdx.x * size;
    float *to = out + (size_t)blockIdx.x * size;
    const int tid = threadIdx.x;
    float v[MOST], by_w[MOST], old[MOST], sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < MOST; j++) if (tid + 256 * j < size) {
        v[j] = from[tid + 256 * j];
        by_w[j] = w[tid + 256 * j];
        if (ADD) old[j] = to[tid + 256 * j];
    }
    #pragma unroll
    for (int j = 0; j < MOST; j++) if (tid + 256 * j < size) sq = fmaf(v[j], v[j], sq);
    float by = 1.0f / sqrtf(block_sum(sq, share) / (float)size + eps);
    #pragma unroll
    for (int j = 0; j < MOST; j++) if (tid + 256 * j < size) {
        float y = v[j] * by * by_w[j];
        to[tid + 256 * j] = ADD ? old[j] + y : y;
    }
}

// Fused per-head QK RMSNorm + optional LLAMA_ROPE_TYPE_NORM (adjacent pairs (2k, 2k+1)).
// Grid: (heads, n), Block: head_size (must be <= 256, multiple of 32; 128 for Muse Glimmer).
__global__ void muse_qk_norm_rope(float *qk, const float *w, int heads, int head_size, int start_pos, float eps, float rope_base, int apply_rope) {
    __shared__ float share[16];
    __shared__ float buf[256];
    int head = blockIdx.x;
    int tok = blockIdx.y;
    int tid = threadIdx.x;
    float *v = qk + ((size_t)tok * heads + head) * head_size;
    float x = tid < head_size ? v[tid] : 0.0f;
    float sq = x * x;
    float by = 1.0f / sqrtf(block_sum(sq, share) / (float)head_size + eps);
    if (tid < head_size) {
        buf[tid] = x * by * w[tid];
    }
    __syncthreads();
    if (apply_rope) {
        int pair = tid;
        if (pair < head_size / 2) {
            double freq = 1.0 / pow((double)rope_base, (double)(2 * pair) / (double)head_size);
            double ang = (double)(start_pos + tok) * freq;
            float c = (float)cos(ang);
            float s = (float)sin(ang);
            float a = buf[2 * pair];
            float b = buf[2 * pair + 1];
            v[2 * pair] = a * c - b * s;
            v[2 * pair + 1] = a * s + b * c;
        }
    } else if (tid < head_size) {
        v[tid] = buf[tid];
    }
}

// Copy `n` tokens of KV (`[n, kv_width]` F32) into cache at `start_pos`.
__global__ void muse_kv_write(const float *src, float *dst, int start_pos, int kv_width, uint64_t count) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[(size_t)start_pos * kv_width + idx] = src[idx];
    }
}

// GQA causal SDPA with optional sliding window (F32 KV cache, online softmax).
// Grid: (heads, n), Block: 128 (or head_size).
// The largest of the block's values. `share` is as for `block_sum`.
__device__ __forceinline__ float block_max(float value, float *share) {
    for (int by = 1; by < 32; by *= 2) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, by));
    if (threadIdx.x % 32 == 0) share[threadIdx.x / 32] = value;
    __syncthreads();
    float most = share[0];
    for (int warp = 1; warp < (int)blockDim.x / 32; warp++) most = fmaxf(most, share[warp]);
    __syncthreads();
    return most;
}

// One block for each head of each token, with a thread for each number of a head. The tokens it sees come in runs of RUN. For the scores
// each warp takes other tokens, and for the results each thread adds up its own number, so that no thread waits within a run.
static constexpr int RUN = 2048;

__global__ void muse_attn_swa(const float *q, const float *k_cache, const float *v_cache, float *out,
                              int start_pos, int heads, int kv_heads, int head_size, int window, int is_swa) {
    __shared__ float share[16], scores[RUN];
    const int head = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, lane = tid % 32, warp = tid / 32, warps = head_size / 32;
    const int kv_width = kv_heads * head_size, end = start_pos + tok + 1;
    const int lo = (is_swa && end > window) ? (end - window) : 0;
    const float scale = 1.0f / sqrtf((float)head_size);
    const float *own_q = q + ((size_t)tok * heads + head) * head_size;
    const float *keys = k_cache + head / (heads / kv_heads) * head_size, *values = v_cache + head / (heads / kv_heads) * head_size;
    float qv[8];
    for (int part = 0; part < warps; part++) qv[part] = own_q[32 * part + lane];

    float most = -1e30f, all = 0.0f, acc = 0.0f;
    for (int first = lo; first < end; first += RUN) {
        const int count = min(RUN, end - first);
        float top = -1e30f;
        for (int i = warp; i < count; i += warps) {
            const float *key = keys + (size_t)(first + i) * kv_width + lane;
            float dot = 0.0f;
            for (int part = 0; part < warps; part++) dot = fmaf(qv[part], key[32 * part], dot);
            for (int by = 1; by < 32; by *= 2) dot += __shfl_xor_sync(0xffffffffu, dot, by);
            dot *= scale;
            if (lane == 0) scores[i] = dot;
            top = fmaxf(top, dot);
        }
        // `block_max` waits for all threads, so the scores are there.
        const float next = fmaxf(most, block_max(top, share)), fade = expf(most - next);
        float sum = 0.0f;
        for (int i = tid; i < count; i += head_size) {
            scores[i] = expf(scores[i] - next);
            sum += scores[i];
        }
        all = fmaf(all, fade, block_sum(sum, share));
        __syncthreads();
        float part = 0.0f;
        const float *value = values + (size_t)first * kv_width + tid;
        for (int i = 0; i < count; i++) part = fmaf(scores[i], value[(size_t)i * kv_width], part);
        acc = fmaf(acc, fade, part);
        most = next;
        __syncthreads();
    }
    out[((size_t)tok * heads + head) * head_size + tid] = acc / all;
}

static constexpr int SEEN = 32; // keys at a time in `attn_tiles`

// The same for 32 heads of 128 numbers and 2 heads for keys, with other rounding. A block has 32 questions, those of 2 tokens with the 16 heads that
// share keys, so that the keys and values are loaded once for all of them, 32 at a time. Each thread loads its part of the next 32 before it computes
// with these, so that it never waits for the card's memory. The scores are a product of 4 questions and 4 keys for each thread, the results one of 4
// questions and 8 numbers of the values. Works from sm_60 on. A block has 128 threads and takes 36 KB of shared memory. Bases must be multiples of 16
// bytes. For 128 tokens it takes 81 to 84% less time than `muse_attn_swa` on both cards, with an error of 1.0e-6 to 1.9e-6 against 0.9e-6
// (tools/probe/attnprobe.cu, 2026-12-22). PART: only `each` times 32 of the keys, so that many blocks can share one token's. `attn_join` ends that.
template <bool PART>
__global__ void attn_tiles(const float *__restrict__ q, const float *__restrict__ keys, const float *__restrict__ values, float *__restrict__ out,
                           int n, int start_pos, int window, int is_swa, int each, int parts) {
    __shared__ __align__(16) float asks[128][32], held[SEEN * 128], chances[SEEN][32], notes[32];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, group = blockIdx.x, token = blockIdx.y * 2, last = min(token + 1, n - 1);
    auto start_of = [&](int t) { int end = start_pos + t + 1; return is_swa && end > window ? end - window : 0; };
    const int lo = start_of(token), end = start_pos + last + 1, runs = (end - lo + SEEN - 1) / SEEN;
    const int from = PART ? blockIdx.z * each : 0, to = PART ? min(from + each, runs) : runs;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        int a = 8 * warp + j;
        float4 v = ((const float4 *)(q + ((size_t)min(token + a / 16, n - 1) * 32 + group * 16 + a % 16) * 128))[lane];
        asks[4 * lane][a] = v.x; asks[4 * lane + 1][a] = v.y; asks[4 * lane + 2][a] = v.z; asks[4 * lane + 3][a] = v.w;
    }
    float4 key[8], value[8];
    auto load = [&](int run) {
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            size_t at = (size_t)min(lo + run * SEEN + 8 * warp + j, end - 1) * 256 + group * 128 + 4 * lane;
            key[j] = *(const float4 *)(keys + at);
            value[j] = *(const float4 *)(values + at);
        }
    };
    // For the scores: 4 questions and 4 keys over half the numbers. For the results: 4 questions and 8 numbers.
    const int kg = lane % 8, half = lane / 8 % 2, qg = warp * 2 + lane / 16, own_q = tid / 16, own_d = tid % 16;
    const int asker = token + qg / 4, sees = start_of(asker), until = start_pos + asker + 1;
    float most[2] = {-1e30f, -1e30f}, all[2] = {}, acc[4][8] = {};
    if (from < to) load(from);
    for (int run = from; run < to; run++) {
        float4 now[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int r = 8 * warp + j;
            held[(4 * lane) * SEEN + r] = key[j].x; held[(4 * lane + 1) * SEEN + r] = key[j].y;
            held[(4 * lane + 2) * SEEN + r] = key[j].z; held[(4 * lane + 3) * SEEN + r] = key[j].w;
            now[j] = value[j];
        }
        if (run + 1 < to) load(run + 1);
        __syncthreads();
        float dots[4][4] = {};
        #pragma unroll 4
        for (int d = 64 * half; d < 64 * half + 64; d++) {
            float4 a = ((const float4 *)asks[d])[qg], b = ((const float4 *)(held + d * SEEN))[kg];
            float e[4] = {a.x, a.y, a.z, a.w}, f[4] = {b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int k = 0; k < 4; k++) dots[i][k] = fmaf(e[i], f[k], dots[i][k]);
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            float score[4], top = -INFINITY, sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float mine = half ? dots[2 + i][k] : dots[i][k], theirs = half ? dots[i][k] : dots[2 + i][k];
                int at = lo + run * SEEN + 4 * kg + k;
                score[k] = (mine + __shfl_xor_sync(0xffffffffu, theirs, 8)) * 0.08838834764831845f;
                if (at < sees || at >= until) score[k] = -INFINITY;
                top = fmaxf(top, score[k]);
            }
            #pragma unroll
            for (int by = 1; by < 8; by *= 2) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, by));
            float next = fmaxf(most[i], top), fade = expf(most[i] - next);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float chance = expf(score[k] - next);
                chances[4 * kg + k][4 * qg + 2 * half + i] = chance;
                sum += chance;
            }
            #pragma unroll
            for (int by = 1; by < 8; by *= 2) sum += __shfl_xor_sync(0xffffffffu, sum, by);
            all[i] = fmaf(all[i], fade, sum);
            most[i] = next;
            if (kg == 0) notes[4 * qg + 2 * half + i] = fade;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; j++) ((float4 *)held)[(8 * warp + j) * 32 + lane] = now[j];
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float fade = notes[4 * own_q + i];
            #pragma unroll
            for (int d = 0; d < 8; d++) acc[i][d] *= fade;
        }
        #pragma unroll 4
        for (int k = 0; k < SEEN; k++) {
            float4 c = ((const float4 *)chances[k])[own_q], a = ((const float4 *)held)[k * 32 + 2 * own_d], b = ((const float4 *)held)[k * 32 + 2 * own_d + 1];
            float e[4] = {c.x, c.y, c.z, c.w}, f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int d = 0; d < 8; d++) acc[i][d] = fmaf(e[i], f[d], acc[i][d]);
        }
        __syncthreads();
    }
    if (PART) {
        // For each part 32 heads with 128 sums, and after all parts the largest score and the sum of the chances.
        if (kg == 0) {
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int a = 4 * qg + 2 * half + i;
                if (a < 16) ((float2 *)(out + (size_t)parts * 4096))[(size_t)blockIdx.z * 32 + group * 16 + a] = make_float2(most[i], all[i]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int a = 4 * own_q + i;
            if (a < 16)
                #pragma unroll
                for (int d = 0; d < 8; d++) out[((size_t)blockIdx.z * 32 + group * 16 + a) * 128 + 8 * own_d + d] = acc[i][d];
        }
        return;
    }
    if (kg == 0) { notes[4 * qg + 2 * half] = all[0]; notes[4 * qg + 2 * half + 1] = all[1]; }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int a = 4 * own_q + i;
        if (token + a / 16 < n)
            #pragma unroll
            for (int d = 0; d < 8; d++) out[((size_t)(token + a / 16) * 32 + group * 16 + a % 16) * 128 + 8 * own_d + d] = acc[i][d] / notes[a];
    }
}

// Puts the parts of one token together, each scaled from its own largest score to the largest of all. A block for each head. Both together take 86 to 96%
// less time than `muse_attn_swa` after 2,100 tokens or more.
__global__ void attn_join(const float *__restrict__ in, float *__restrict__ out, int parts) {
    const float2 *marks = (const float2 *)(in + (size_t)parts * 4096) + blockIdx.x;
    const float *sums = in + blockIdx.x * 128 + threadIdx.x;
    float top = -INFINITY, all = 0.0f, acc = 0.0f;
    for (int first = 0; first < parts; first += 8) {
        float2 m[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) m[i] = marks[(size_t)min(first + i, parts - 1) * 32];
        #pragma unroll
        for (int i = 0; i < 8; i++) top = fmaxf(top, m[i].x);
    }
    for (int first = 0; first < parts; first += 8) {
        float2 m[8];
        float s[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) { int p = min(first + i, parts - 1); m[i] = marks[(size_t)p * 32]; s[i] = sums[(size_t)p * 4096]; }
        #pragma unroll
        for (int i = 0; i < 8; i++) if (first + i < parts) {
            float by = expf(m[i].x - top);
            all = fmaf(by, m[i].y, all);
            acc = fmaf(by, s[i], acc);
        }
    }
    out[blockIdx.x * 128 + threadIdx.x] = acc / all;
}

// Fused attention output gate: out[i] *= sigmoid(gate[i])
__global__ void muse_gate_sigmoid(float *out, const float *gate, uint64_t count) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (uint64_t)gridDim.x * blockDim.x) {
        out[i] *= sigmoid(gate[i]);
    }
}

// Fused SwiGLU: gate[i] = silu(gate[i]) * up[i]
__global__ void muse_silu_mul(float *gate, const float *up, uint64_t count) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (uint64_t)gridDim.x * blockDim.x) {
        float g = gate[i];
        gate[i] = (g * sigmoid(g)) * up[i];
    }
}

// Fused logit scaling and tanh softcapping: logits[i] = cap * tanh((logits[i] * scale) / cap)
__global__ void muse_softcap(float *logits, uint64_t count, float scale, float cap) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (uint64_t)gridDim.x * blockDim.x) {
        float v = logits[i] * scale;
        if (cap > 0.0f) {
            v = cap * tanhf(v / cap);
        }
        logits[i] = v;
    }
}

extern "C" {

uint32_t shim_muse_rms_norm_weighted(const Allocation *x, const Allocation *w, uint32_t w_off, const Allocation *out, uint32_t n, uint32_t size, float eps) {
    if (!n) return 0;
    START(x);
    // `x` and `out` are not the same buffer (the kernel's pointers are `restrict`).
    if (size <= 8192 && x->address != out->address) norm_ahead<false><<<n, 256>>>(F(x), F(w) + w_off, F(out), (int)size, eps);
    else muse_rms_norm_weighted<<<n, 256>>>(F(x), F(w) + w_off, F(out), (int)size, eps);
    return cudaGetLastError();
}

uint32_t shim_muse_post_norm_add(const Allocation *res, const Allocation *sub, const Allocation *w, uint32_t w_off, uint32_t n, uint32_t size, float eps) {
    if (!n) return 0;
    START(res);
    if (size <= 8192 && res->address != sub->address) norm_ahead<true><<<n, 256>>>(F(sub), F(w) + w_off, F(res), (int)size, eps);
    else muse_post_norm_add<<<n, 256>>>(F(res), F(sub), F(w) + w_off, (int)size, eps);
    return cudaGetLastError();
}

uint32_t shim_muse_qk_norm_rope(const Allocation *qk, const Allocation *w, uint32_t w_off, uint32_t n, uint32_t heads, uint32_t head_size, uint32_t start_pos, float eps, float rope_base, uint32_t apply_rope) {
    if (!n) return 0;
    REFUSE_IF(head_size > 256 || (head_size & 31));
    START(qk);
    dim3 grid(heads, n);
    muse_qk_norm_rope<<<grid, head_size>>>(F(qk), F(w) + w_off, (int)heads, (int)head_size, (int)start_pos, eps, rope_base, (int)apply_rope);
    return cudaGetLastError();
}

uint32_t shim_muse_kv_write(const Allocation *src, const Allocation *dst, uint32_t n, uint32_t start_pos, uint32_t kv_width, uint32_t room) {
    if (!n) return 0;
    REFUSE_IF(start_pos + n > room);
    START(src);
    uint64_t count = (uint64_t)n * kv_width;
    uint32_t blocks = (uint32_t)((count + 255) / 256);
    muse_kv_write<<<blocks, 256>>>(F(src), F(dst), (int)start_pos, (int)kv_width, count);
    return cudaGetLastError();
}

// May use the rest of `out` after the `n` results, too.
uint32_t shim_muse_attn_swa(const Allocation *q, const Allocation *k_cache, const Allocation *v_cache, const Allocation *out,
                            uint32_t n, uint32_t start_pos, uint32_t heads, uint32_t kv_heads, uint32_t head_size, uint32_t window, uint32_t is_swa, uint32_t room) {
    if (!n) return 0;
    REFUSE_IF(head_size > 256 || (head_size & 31) || kv_heads == 0 || (heads % kv_heads) != 0 || start_pos + n > room);
    START(q);
    if (heads == 32 && kv_heads == 2 && head_size == 128 && (q->address | k_cache->address | v_cache->address | out->address) % 16 == 0) {
        if (n >= 8) {
            attn_tiles<false><<<dim3(2, (n + 1) / 2), 128>>>(F(q), F(k_cache), F(v_cache), F(out), (int)n, (int)start_pos, (int)window, (int)is_swa, 0, 0);
            return cudaGetLastError();
        }
        // Up to 7 tokens, one after another: as many parts as fill the card (a P100 runs one block of this size on each of its 56 units). They go
        // behind the results, always to the same place, since a card runs one stream's kernels in order. The kernel below took 44 ms for 5 tokens after 8,000 in all 52 blocks, this about 10.
        const uint32_t most = has_tensor(q->device) ? 38 : 28;
        if ((is_swa && start_pos + 1 > window ? window : start_pos + 1) > 64 && out->len / 4 >= 4096 * (uint64_t)(most + n) + 64 * (uint64_t)most) {
            float *behind = F(out) + 4096 * (size_t)n;
            for (uint32_t at = 0; at < n; at++) {
                const uint32_t end = start_pos + at + 1, seen = is_swa && end > window ? window : end, runs = (seen + SEEN - 1) / SEEN;
                const uint32_t each = (runs + most - 1) / most, parts = (runs + each - 1) / each;
                attn_tiles<true><<<dim3(2, 1, parts), 128>>>(F(q) + 4096 * (size_t)at, F(k_cache), F(v_cache), behind, 1, (int)(start_pos + at), (int)window, (int)is_swa, (int)each, (int)parts);
                cudaError_t failed = cudaGetLastError();
                if (failed) return failed;
                attn_join<<<32, 128>>>(behind, F(out) + 4096 * (size_t)at, (int)parts);
                failed = cudaGetLastError();
                if (failed) return failed;
            }
            return cudaSuccess;
        }
    }
    dim3 grid(heads, n);
    muse_attn_swa<<<grid, head_size>>>(F(q), F(k_cache), F(v_cache), F(out), (int)start_pos, (int)heads, (int)kv_heads, (int)head_size, (int)window, (int)is_swa);
    return cudaGetLastError();
}

uint32_t shim_muse_gate_sigmoid(const Allocation *out, const Allocation *gate, uint64_t count) {
    if (!count) return 0;
    START(out);
    uint32_t blocks = (uint32_t)((count + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    muse_gate_sigmoid<<<blocks, 256>>>(F(out), F(gate), count);
    return cudaGetLastError();
}

uint32_t shim_muse_silu_mul(const Allocation *gate, const Allocation *up, uint64_t count) {
    if (!count) return 0;
    START(gate);
    uint32_t blocks = (uint32_t)((count + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    muse_silu_mul<<<blocks, 256>>>(F(gate), F(up), count);
    return cudaGetLastError();
}

uint32_t shim_muse_softcap(const Allocation *logits, uint64_t count, float scale, float cap) {
    if (!count) return 0;
    START(logits);
    uint32_t blocks = (uint32_t)((count + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    muse_softcap<<<blocks, 256>>>(F(logits), count, scale, cap);
    return cudaGetLastError();
}

}
