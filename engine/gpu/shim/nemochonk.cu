// The parts of NemoChonk's layers that Qwen4 doesn't have. `n` is always the number of tokens.
#include "parts.h"

// The mix of the streams that a sublayer reads, divided by the root of its mean square. One block for each token.
__global__ void read_streams(const float *streams_of, const float *shares, const float *weights, float *out, int streams, int hidden, float epsilon) {
    __shared__ float share[16];
    const float *from = streams_of + (size_t)blockIdx.x * streams * hidden;
    float *to = out + (size_t)blockIdx.x * hidden, squares = 0;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float sum = 0;
        for (int s = 0; s < streams; s++) sum = fmaf(from[s * hidden + i], shares[s], sum);
        to[i] = sum;
        squares = fmaf(sum, sum, squares);
    }
    float by = 1.0f / sqrtf(block_sum(squares, share) / hidden + epsilon);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) to[i] = to[i] * by * weights[i];
}

// The same for up to EACH numbers a thread, with the same bits: all loads at once, since they don't wait for each other, and the
// sums stay in registers.
template <int STREAMS, int EACH>
__global__ void read_streams_ahead(const float *__restrict__ streams_of, const float *__restrict__ shares, const float *__restrict__ weights, float *__restrict__ out, int hidden, float epsilon) {
    __shared__ float share[16];
    const float *from = streams_of + (size_t)blockIdx.x * STREAMS * hidden;
    float *to = out + (size_t)blockIdx.x * hidden, squares = 0, v[EACH][STREAMS], w[EACH], by[STREAMS], sums[EACH];
    #pragma unroll
    for (int s = 0; s < STREAMS; s++) by[s] = shares[s];
    #pragma unroll
    for (int u = 0; u < EACH; u++) {
        int i = threadIdx.x + u * blockDim.x;
        if (i < hidden) {
            #pragma unroll
            for (int s = 0; s < STREAMS; s++) v[u][s] = from[s * hidden + i];
            w[u] = weights[i];
        }
    }
    #pragma unroll
    for (int u = 0; u < EACH; u++) if (threadIdx.x + u * blockDim.x < hidden) {
        float sum = 0;
        #pragma unroll
        for (int s = 0; s < STREAMS; s++) sum = fmaf(v[u][s], by[s], sum);
        sums[u] = sum;
        squares = fmaf(sum, sum, squares);
    }
    float scale = 1.0f / sqrtf(block_sum(squares, share) / hidden + epsilon);
    #pragma unroll
    for (int u = 0; u < EACH; u++) {
        int i = threadIdx.x + u * blockDim.x;
        if (i < hidden) to[i] = sums[u] * scale * w[u];
    }
}

// Each stream keeps a part of itself and takes a part of the result.
__global__ void write_streams(float *streams_of, const float *results, const float *keeps, const float *takes, int streams, int hidden) {
    float keep = keeps[blockIdx.x], take = takes[blockIdx.x];
    float *to = streams_of + ((size_t)blockIdx.y * streams + blockIdx.x) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) to[i] = fmaf(results[(size_t)blockIdx.y * hidden + i], take, to[i] * keep);
}

__global__ void layer_norm(const float *x, const float *weights, const float *bias, float *out, int size, float epsilon) {
    __shared__ float share[16];
    const float *from = x + (size_t)blockIdx.x * size;
    float *to = out + (size_t)blockIdx.x * size, sum = 0, rest = 0, squares = 0;
    for (int i = threadIdx.x; i < size; i += blockDim.x) sum += from[i];
    float mean = block_sum(sum, share) / size;
    __syncthreads();
    // The second round takes off what the first one's mean was wrong by.
    for (int i = threadIdx.x; i < size; i += blockDim.x) rest += from[i] - mean;
    rest = block_sum(rest, share) / size;
    __syncthreads();
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        float v = from[i] - mean - rest;
        squares = fmaf(v, v, squares);
    }
    float by = 1.0f / sqrtf(block_sum(squares, share) / size + epsilon);
    for (int i = threadIdx.x; i < size; i += blockDim.x) to[i] = (from[i] - mean - rest) * by * weights[i] + bias[i];
}

__global__ void clamped_square(float *x, uint64_t count) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (uint64_t)gridDim.x * blockDim.x) x[i] = clamp_squared(x[i]);
}

// Register-cached specialization of delta_product for common fixed dimensions.
template <int SIZE, int VALUE_SIZE>
__global__ void delta_product_reg(const float *queries, const float *keys, const float *values, const float *gates, const float *fades, const float *corrects,
                                  float *memory, const float *speed, const float *bias, const float *weights, float *out, int n, int heads,
                                  int updates, float least, float epsilon) {
    constexpr int WAYS = SIZE / VALUE_SIZE;
    __shared__ float query[SIZE], key[2][SIZE], part[SIZE], share[8];
    int head = blockIdx.x, tid = threadIdx.x, j = tid % VALUE_SIZE, way = tid / VALUE_SIZE;
    float *own = memory + (size_t)head * SIZE * VALUE_SIZE;
    float col[VALUE_SIZE];
    #pragma unroll
    for (int r = 0; r < VALUE_SIZE; r++) col[r] = own[(way + r * WAYS) * VALUE_SIZE + j];
    float root = 1.0f / sqrtf((float)SIZE);
    float change = 0, kept = 1;
    int steps = n * updates;
    for (int step = -1; step < steps; step++) {
        int next = step + 1;
        bool more = next < steps, reads = step >= 0 && next % updates == 0;
        const float *own_key = key[step & 1], *next_key = key[next & 1];
        size_t next_place = (size_t)next * heads + head;
        float next_kept = 1;
        __syncthreads();
        if (more) {
            float k = keys[next_place * SIZE + tid];
            k *= 1.0f / sqrtf(block_sum(k * k, share) + 1e-6f);
            __syncthreads();
            key[next & 1][tid] = k;
            if (next % updates == 0) {
                float y = fades[(size_t)(next / updates) * heads + head] + bias[head];
                next_kept = expf(fmaxf(speed[head] * (fmaxf(y, 0.0f) + log1pf(expf(-fabsf(y)))), least));
            }
        }
        if (reads) {
            float q = queries[((size_t)(step / updates) * heads + head) * SIZE + tid];
            q = q * (1.0f / sqrtf(block_sum(q * q, share) + 1e-6f)) * root;
            __syncthreads();
            query[tid] = q;
        }
        __syncthreads();
        float held = 0, read = 0;
        #pragma unroll
        for (int r = 0; r < VALUE_SIZE; r++) {
            int i = way + r * WAYS;
            float m = col[r];
            if (step >= 0) {
                m = fmaf(change, own_key[i], m * kept);
                col[r] = m;
                if (reads) read = fmaf(m, query[i], read);
            }
            if (more) held = fmaf(m * next_kept, next_key[i], held);
        }
        if (more) {
            part[tid] = held;
            __syncthreads();
            held = 0;
            for (int w = 0; w < WAYS; w++) held += part[w * VALUE_SIZE + j];
            change = (values[next_place * VALUE_SIZE + j] - held) * (1.0f / (1.0f + expf(-corrects[next_place])));
            __syncthreads();
        }
        if (reads) {
            part[tid] = read;
            __syncthreads();
            read = 0;
            for (int w = 0; w < WAYS; w++) read += part[w * VALUE_SIZE + j];
            size_t place = ((size_t)(step / updates) * heads + head) * VALUE_SIZE + j;
            float gate = gates[place];
            read *= gate * sigmoid(gate);
            float by = 1.0f / sqrtf(block_sum(way == 0 ? read * read : 0.0f, share) / VALUE_SIZE + epsilon);
            if (way == 0) out[place] = read * by * weights[head * VALUE_SIZE + j];
        }
        kept = next_kept;
    }
    #pragma unroll
    for (int r = 0; r < VALUE_SIZE; r++) own[(way + r * WAYS) * VALUE_SIZE + j] = col[r];
}

// The gated delta product. One block has one head, whose memory has a row for each number of the key.
__global__ void delta_product(const float *queries, const float *keys, const float *values, const float *gates, const float *fades, const float *corrects,
                              float *memory, const float *speed, const float *bias, const float *weights, float *out, int n, int heads,
                              int size, int value_size, int updates, float least, float epsilon) {
    // Two keys, for a step and the next one.
    __shared__ float query[256], key[2][256], part[256], share[8];
    int head = blockIdx.x, tid = threadIdx.x, ways = size / value_size, j = tid % value_size, way = tid / value_size;
    float *own = memory + (size_t)head * size * value_size;
    float root = 1.0f / sqrtf((float)size);
    // What the memory is multiplied with before a step: less than 1 only before a token's first.
    float change = 0, kept = 1;
    int steps = n * updates;
    for (int step = -1; step < steps; step++) {
        int next = step + 1;
        bool more = next < steps, reads = step >= 0 && next % updates == 0;
        const float *own_key = key[step & 1], *next_key = key[next & 1];
        size_t next_place = (size_t)next * heads + head;
        float next_kept = 1;
        __syncthreads();
        if (more) {
            float k = keys[next_place * size + tid];
            k *= 1.0f / sqrtf(block_sum(k * k, share) + 1e-6f);
            __syncthreads();
            key[next & 1][tid] = k;
            if (next % updates == 0) {
                float y = fades[(size_t)(next / updates) * heads + head] + bias[head];
                next_kept = expf(fmaxf(speed[head] * (fmaxf(y, 0.0f) + log1pf(expf(-fabsf(y)))), least));
            }
        }
        if (reads) {
            float q = queries[((size_t)(step / updates) * heads + head) * size + tid];
            q = q * (1.0f / sqrtf(block_sum(q * q, share) + 1e-6f)) * root;
            __syncthreads();
            query[tid] = q;
        }
        __syncthreads();
        float held = 0, read = 0;
        for (int i = way; i < size; i += ways) {
            float m = own[i * value_size + j];
            if (step >= 0) {
                m = fmaf(change, own_key[i], m * kept);
                own[i * value_size + j] = m;
                if (reads) read = fmaf(m, query[i], read);
            }
            if (more) held = fmaf(m * next_kept, next_key[i], held);
        }
        if (more) {
            part[tid] = held;
            __syncthreads();
            held = 0;
            for (int w = 0; w < ways; w++) held += part[w * value_size + j];
            change = (values[next_place * value_size + j] - held) * (1.0f / (1.0f + expf(-corrects[next_place])));
            __syncthreads();
        }
        if (reads) {
            part[tid] = read;
            __syncthreads();
            read = 0;
            for (int w = 0; w < ways; w++) read += part[w * value_size + j];
            size_t place = ((size_t)(step / updates) * heads + head) * value_size + j;
            float gate = gates[place];
            read *= gate * sigmoid(gate);
            float by = 1.0f / sqrtf(block_sum(way == 0 ? read * read : 0.0f, share) / value_size + epsilon);
            if (way == 0) out[place] = read * by * weights[head * value_size + j];
        }
        kept = next_kept;
    }
}

// The experts with the highest sums of sigmoid and bias, the best first, and the lower number if two are equal. The bias
// doesn't count for the shares, which add up to `scale`.
__global__ void route_biased(const float *scores, const float *bias, const uint32_t *map, uint32_t *chosen, uint32_t *slots, float *shares,
                             int experts, int used, float scale, float near) {
    __shared__ uint64_t top[8];
    __shared__ uint32_t keys[512];
    __shared__ float sigs[512];
    int tid = threadIdx.x, warp = tid / LANES;
    const float *own = scores + (size_t)blockIdx.x * experts;
    const bool use_cache = experts <= 512;
    if (use_cache) {
        for (int e = tid; e < experts; e += blockDim.x) {
            float s = sigmoid(own[e]);
            float ranked = s + bias[e] + (map[e] != ~0u ? near : 0.0f);
            uint32_t bits = __float_as_uint(isnan(ranked) ? -INFINITY : ranked);
            keys[e] = bits >> 31 ? ~bits : bits | 0x80000000u;
            sigs[e] = s;
        }
        __syncthreads();
    }
    size_t to = (size_t)blockIdx.x * used;
    uint64_t last = ~0ull;
    float mine_share = 0, total = 0;
    for (int u = 0; u < used; u++) {
        uint64_t mine = 0;
        for (int e = tid; e < experts; e += blockDim.x) {
            uint32_t key;
            if (use_cache) {
                key = keys[e];
            } else {
                float ranked = sigmoid(own[e]) + bias[e] + (map[e] != ~0u ? near : 0.0f);
                uint32_t bits = __float_as_uint(isnan(ranked) ? -INFINITY : ranked);
                key = bits >> 31 ? ~bits : bits | 0x80000000u;
            }
            uint64_t code = (uint64_t)key << 32 | (uint32_t)(experts - e);
            if (code < last && code > mine) mine = code;
        }
        for (int far = 16; far; far >>= 1) {
            uint64_t other = __shfl_xor_sync(0xffffffffu, (unsigned long long)mine, far);
            if (other > mine) mine = other;
        }
        __syncthreads();
        if (tid % LANES == 0) top[warp] = mine;
        __syncthreads();
        for (int w = 0; w < 8; w++) if (top[w] > mine) mine = top[w];
        last = mine;
        uint32_t expert = experts - (uint32_t)mine;
        float score = use_cache ? sigs[expert] : sigmoid(own[expert]);
        total += score;
        if (tid == u) {
            mine_share = score;
            chosen[to + u] = expert;
            slots[to + u] = map[expert];
        }
    }
    if (tid < used) shares[to + tid] = total > 0.0f ? mine_share / total * scale : scale / (float)used;
}

extern "C" {

uint32_t shim_read_streams(const Allocation *from, const Allocation *shares, const Allocation *weights, const Allocation *out, uint32_t n,
                           uint32_t streams, uint32_t hidden, float epsilon) {
    START(from)
    if (streams == 3 && hidden <= 6 * 512) read_streams_ahead<3, 6><<<n, 512>>>(F(from), F(shares), F(weights), F(out), hidden, epsilon);
    else read_streams<<<n, 512>>>(F(from), F(shares), F(weights), F(out), streams, hidden, epsilon);
    return cudaGetLastError();
}

uint32_t shim_write_streams(const Allocation *to, const Allocation *results, const Allocation *keeps, const Allocation *takes, uint32_t n,
                            uint32_t streams, uint32_t hidden) {
    START(to)
    write_streams<<<dim3(streams, n), 512>>>(F(to), F(results), F(keeps), F(takes), streams, hidden);
    return cudaGetLastError();
}

uint32_t shim_layer_norm(const Allocation *x, const Allocation *weights, const Allocation *bias, const Allocation *out, uint32_t n,
                         uint32_t size, float epsilon) {
    START(x)
    layer_norm<<<n, 256>>>(F(x), F(weights), F(bias), F(out), size, epsilon);
    return cudaGetLastError();
}

uint32_t shim_clamped_square(const Allocation *x, uint32_t count) {
    START(x)
    clamped_square<<<count / 256 + 1 < 4096 ? count / 256 + 1 : 4096, 256>>>(F(x), count);
    return cudaGetLastError();
}

uint32_t shim_delta_product(const Allocation *queries, const Allocation *keys, const Allocation *values, const Allocation *gates,
                            const Allocation *fades, const Allocation *corrects, const Allocation *memory, const Allocation *speed,
                            const Allocation *bias, const Allocation *weights, const Allocation *out, uint32_t n, uint32_t heads, uint32_t size,
                            uint32_t value_size, uint32_t updates, float least, float epsilon) {
    REFUSE_IF(size % LANES || size > 256 || !value_size || size % value_size || !updates)
    START(queries)
    if (size == 128 && value_size == 64) {
        delta_product_reg<128, 64><<<heads, 128>>>(F(queries), F(keys), F(values), F(gates), F(fades), F(corrects), F(memory), F(speed), F(bias), F(weights),
                                                   F(out), n, heads, updates, least, epsilon);
    } else if (size == 128 && value_size == 128) {
        delta_product_reg<128, 128><<<heads, 128>>>(F(queries), F(keys), F(values), F(gates), F(fades), F(corrects), F(memory), F(speed), F(bias), F(weights),
                                                    F(out), n, heads, updates, least, epsilon);
    } else {
        delta_product<<<heads, size>>>(F(queries), F(keys), F(values), F(gates), F(fades), F(corrects), F(memory), F(speed), F(bias), F(weights),
                                       F(out), n, heads, size, value_size, updates, least, epsilon);
    }
    return cudaGetLastError();
}

uint32_t shim_route_biased(const Allocation *scores, const Allocation *bias, const Allocation *map, const Allocation *chosen,
                           const Allocation *slots, const Allocation *shares, uint32_t n, uint32_t experts, uint32_t used, float scale, float near) {
    REFUSE_IF(used > 256 || used > experts)
    START(scores)
    route_biased<<<n, 256>>>(F(scores), F(bias), U(map), U(chosen), U(slots), F(shares), experts, used, scale, near);
    return cudaGetLastError();
}

}
