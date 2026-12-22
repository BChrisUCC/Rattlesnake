// CUDA 12.9 kernels for Muse Glimmer 1.5 (sm_60 and sm_86).
#include "parts.h"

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
    muse_rms_norm_weighted<<<n, 256>>>(F(x), F(w) + w_off, F(out), (int)size, eps);
    return cudaGetLastError();
}

uint32_t shim_muse_post_norm_add(const Allocation *res, const Allocation *sub, const Allocation *w, uint32_t w_off, uint32_t n, uint32_t size, float eps) {
    if (!n) return 0;
    START(res);
    muse_post_norm_add<<<n, 256>>>(F(res), F(sub), F(w) + w_off, (int)size, eps);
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

uint32_t shim_muse_attn_swa(const Allocation *q, const Allocation *k_cache, const Allocation *v_cache, const Allocation *out,
                            uint32_t n, uint32_t start_pos, uint32_t heads, uint32_t kv_heads, uint32_t head_size, uint32_t window, uint32_t is_swa, uint32_t room) {
    if (!n) return 0;
    REFUSE_IF(head_size > 256 || (head_size & 31) || kv_heads == 0 || (heads % kv_heads) != 0 || start_pos + n > room);
    START(q);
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
