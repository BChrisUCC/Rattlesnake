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

// The gated delta product. One block has one head, whose memory has a row for each number of the key. A thread has a number
// of the key, and a part of a column of the memory. The tokens follow each other.
__global__ void delta_product(const float *queries, const float *keys, const float *values, const float *gates, const float *fades, const float *corrects,
                              float *memory, const float *speed, const float *bias, const float *weights, float *out, int n, int heads,
                              int size, int value_size, int updates, float least, float epsilon) {
    __shared__ float query[256], key[256], part[256], share[8];
    int head = blockIdx.x, tid = threadIdx.x, ways = size / value_size, j = tid % value_size, way = tid / value_size;
    float *own = memory + (size_t)head * size * value_size;
    float root = 1.0f / sqrtf((float)size);
    for (int t = 0; t < n; t++) {
        float q = queries[((size_t)t * heads + head) * size + tid];
        q = q * (1.0f / sqrtf(block_sum(q * q, share) + 1e-6f)) * root;
        float y = fades[(size_t)t * heads + head] + bias[head];
        float kept = expf(fmaxf(speed[head] * (fmaxf(y, 0.0f) + log1pf(expf(-fabsf(y)))), least));
        __syncthreads();
        query[tid] = q;
        float read = 0;
        for (int u = 0; u < updates; u++) {
            size_t place = ((size_t)t * updates + u) * heads + head;
            float k = keys[place * size + tid];
            k *= 1.0f / sqrtf(block_sum(k * k, share) + 1e-6f);
            __syncthreads();
            key[tid] = k;
            __syncthreads();
            float held = 0;
            for (int i = way; i < size; i += ways) {
                float m = own[i * value_size + j];
                if (u == 0) own[i * value_size + j] = m = m * kept;
                held = fmaf(m, key[i], held);
            }
            part[tid] = held;
            __syncthreads();
            held = 0;
            for (int w = 0; w < ways; w++) held += part[w * value_size + j];
            float change = (values[place * value_size + j] - held) * (1.0f / (1.0f + expf(-corrects[place])));
            for (int i = way; i < size; i += ways) {
                float m = fmaf(change, key[i], own[i * value_size + j]);
                own[i * value_size + j] = m;
                if (u + 1 == updates) read = fmaf(m, query[i], read);
            }
            __syncthreads();
        }
        part[tid] = read;
        __syncthreads();
        read = 0;
        for (int w = 0; w < ways; w++) read += part[w * value_size + j];
        size_t place = ((size_t)t * heads + head) * value_size + j;
        float gate = gates[place];
        read *= gate * sigmoid(gate);
        float by = 1.0f / sqrtf(block_sum(way == 0 ? read * read : 0.0f, share) / value_size + epsilon);
        if (way == 0) out[place] = read * by * weights[head * value_size + j];
        __syncthreads();
    }
}

// The experts with the highest sums of sigmoid and bias, the best first, and the lower number if two are equal. The bias
// doesn't count for the shares, which add up to `scale`.
__global__ void route_biased(const float *scores, const float *bias, const uint32_t *map, uint32_t *chosen, uint32_t *slots, float *shares,
                             int experts, int used, float scale) {
    __shared__ uint64_t top[8];
    int tid = threadIdx.x, warp = tid / LANES;
    const float *own = scores + (size_t)blockIdx.x * experts;
    size_t to = (size_t)blockIdx.x * used;
    uint64_t last = ~0ull;
    float mine_share = 0, total = 0;
    for (int u = 0; u < used; u++) {
        uint64_t mine = 0;
        for (int e = tid; e < experts; e += blockDim.x) {
            uint32_t bits = __float_as_uint(sigmoid(own[e]) + bias[e]);
            uint64_t code = (uint64_t)(bits >> 31 ? ~bits : bits | 0x80000000u) << 32 | (uint32_t)(experts - e);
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
        float score = sigmoid(own[expert]);
        total += score;
        if (tid == u) {
            mine_share = score;
            chosen[to + u] = expert;
            slots[to + u] = map[expert];
        }
    }
    if (tid < used) shares[to + tid] = mine_share / total * scale;
}

extern "C" {

uint32_t shim_read_streams(const Allocation *from, const Allocation *shares, const Allocation *weights, const Allocation *out, uint32_t n,
                           uint32_t streams, uint32_t hidden, float epsilon) {
    START(from)
    read_streams<<<n, 512>>>(F(from), F(shares), F(weights), F(out), streams, hidden, epsilon);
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
    delta_product<<<heads, size>>>(F(queries), F(keys), F(values), F(gates), F(fades), F(corrects), F(memory), F(speed), F(bias), F(weights),
                                   F(out), n, heads, size, value_size, updates, least, epsilon);
    return cudaGetLastError();
}

uint32_t shim_route_biased(const Allocation *scores, const Allocation *bias, const Allocation *map, const Allocation *chosen,
                           const Allocation *slots, const Allocation *shares, uint32_t n, uint32_t experts, uint32_t used, float scale) {
    REFUSE_IF(used > 256 || used > experts)
    START(scores)
    route_biased<<<n, 256>>>(F(scores), F(bias), U(map), U(chosen), U(slots), F(shares), experts, used, scale);
    return cudaGetLastError();
}

}
