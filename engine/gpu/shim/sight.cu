// CUDA 12.9 kernels for the picture parts of the models (sm_60 and sm_86).
#include "parts.h"

// LayerNorm with weights and a bias, or RMSNorm without the bias. A block for each row.
__global__ void sight_norm(const float *__restrict__ x, const float *__restrict__ weights, const float *__restrict__ bias, float *__restrict__ out, int size, float eps) {
    __shared__ float share[16];
    const float *own = x + (size_t)blockIdx.x * size;
    float *to = out + (size_t)blockIdx.x * size;
    float mean = 0.0f;
    if (bias) {
        for (int i = threadIdx.x; i < size; i += blockDim.x) mean += own[i];
        mean = block_sum(mean, share) / size;
    }
    float square = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) square = fmaf(own[i] - mean, own[i] - mean, square);
    __syncthreads();
    const float by = 1.0f / sqrtf(block_sum(square, share) / size + eps);
    for (int i = threadIdx.x; i < size; i += blockDim.x) to[i] = fmaf((own[i] - mean) * by, weights[i], bias ? bias[i] : 0.0f);
}

// Adds a bias to each row, and bends the numbers: 0 not at all, 1 GELU by tanh, 2 GELU, 3 SiLU.
__global__ void sight_bend(float *x, const float *__restrict__ bias, int size, int kind, uint64_t count) {
    for (uint64_t at = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; at < count; at += (uint64_t)gridDim.x * blockDim.x) {
        float v = x[at];
        if (bias) v += bias[at % size];
        if (kind == 1) v = 0.5f * v * (1.0f + tanhf(0.7978845608f * fmaf(0.044715f * v * v, v, v)));
        if (kind == 2) v = 0.5f * v * (1.0f + erff(v * 0.7071067812f));
        if (kind == 3) v = v * sigmoid(v);
        x[at] = v;
    }
}

// Multiplies each number by the SiLU of its gate.
__global__ void sight_gate(float *__restrict__ x, const float *__restrict__ gates, uint64_t count) {
    for (uint64_t at = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; at < count; at += (uint64_t)gridDim.x * blockDim.x) {
        const float v = gates[at];
        x[at] *= v * sigmoid(v);
    }
}

// From rows with queries, keys and values one after another, the numbers of each head together. Queries and keys are turned, and a key's numbers
// lie `n` apart. A turn has the cosines and then the sines. A block for each head of each row.
__global__ void sight_part(const float *__restrict__ x, const float *__restrict__ turns, float *__restrict__ queries, float *__restrict__ keys,
                           float *__restrict__ values, int n, int heads, int size) {
    const int row = blockIdx.x, head = blockIdx.y, half = size / 2;
    const float *own = x + ((size_t)row * 3 * heads + head) * size, *turn = turns + (size_t)row * size;
    const size_t start = (size_t)head * n * size;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        const int pair = i % half;
        const float c = turn[pair], s = turn[pair + half];
        for (int which = 0; which < 2; which++) {
            const float *from = own + (size_t)which * heads * size;
            const float a = from[pair], b = from[pair + half], v = i < half ? fmaf(a, c, -(b * s)) : fmaf(b, c, a * s);
            if (which) keys[start + (size_t)i * n + row] = v; else queries[start + (size_t)row * size + i] = v;
        }
        values[start + (size_t)row * size + i] = own[(size_t)2 * heads * size + i];
    }
}

// The same for the rows of only the queries, the keys or the values of a text model: which = 0, 1 or 2.
__global__ void text_part(const float *__restrict__ x, const float *__restrict__ turns, float *__restrict__ out, int n, int heads, int size, int which) {
    const int row = blockIdx.x, head = blockIdx.y, half = size / 2;
    const float *own = x + ((size_t)row * heads + head) * size, *turn = turns + (size_t)row * size;
    const size_t start = (size_t)head * n * size;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        const int pair = i % half;
        const float c = turn[pair], s = turn[pair + half], a = own[pair], b = own[pair + half];
        const float v = which == 2 ? own[i] : i < half ? fmaf(a, c, -(b * s)) : fmaf(b, c, a * s);
        out[which == 1 ? start + (size_t)i * n + row : start + (size_t)row * size + i] = v;
    }
}

// Each row sees all rows of its run, or with `causal` only those up to itself. `shared` heads after another have the same keys and values. The runs are those of the rows from `begin` to `stop`, and the last can be shorter. A block does ASKS queries of a head, with 4 threads for each number of a head: first each thread matches one
// key with all queries, and then it adds up one number of the values for a quarter of the queries.
static constexpr int ASKS = 16;

__global__ void sight_attend(const float *__restrict__ queries, const float *__restrict__ keys, const float *__restrict__ values, float *__restrict__ out,
                             int n, int heads, int size, int run, int begin, int stop, int shared, bool causal) {
    extern __shared__ float room[];
    float *asks = room, *scores = room + ASKS * size, *tops = scores + ASKS * 4 * size;
    const int threads = 4 * size, warps = (threads + LANES - 1) / LANES, tid = threadIdx.x;
    const int tiles = (run + ASKS - 1) / ASKS, head = blockIdx.y, from = begin + (int)(blockIdx.x / tiles) * run, last = min(stop, from + run);
    const int first = from + (int)(blockIdx.x % tiles) * ASKS, count = min(ASKS, last - first), end = causal ? first + count : last;
    if (count <= 0) return;
    const size_t start = (size_t)head * n * size, kept = (size_t)(head / shared) * n * size;
    const float scale = 1.0f / sqrtf((float)size);
    for (int i = tid; i < count * size; i += threads) asks[i] = queries[start + (size_t)first * size + i] * scale;
    __syncthreads();
    const int column = tid % size, quarter = tid / size;
    float sums[ASKS / 4], all[ASKS / 4], top[ASKS / 4];
    for (int j = 0; j < ASKS / 4; j++) { sums[j] = 0.0f; all[j] = 0.0f; top[j] = -INFINITY; }
    for (int at = from; at < end; at += threads) {
        const int here = min(threads, end - at);
        float dots[ASKS];
        for (int j = 0; j < ASKS; j++) dots[j] = 0.0f;
        if (tid < here) {
            for (int i = 0; i < size; i++) {
                const float key = keys[kept + (size_t)i * n + at + tid];
                for (int j = 0; j < ASKS; j++) dots[j] = fmaf(asks[j * size + i], key, dots[j]);
            }
            for (int j = 0; j < count; j++) scores[j * threads + tid] = causal && at + tid > first + j ? -INFINITY : dots[j];
        }
        // The last warp can be a part of one, so a lane's partner may be missing. The highest score is found without shuffles then.
        for (int j = 0; j < count; j++) {
            if (tid % LANES == 0) tops[j * warps + tid / LANES] = -INFINITY;
        }
        __syncthreads();
        for (int j = tid % LANES; j < count; j += LANES) {
            const int warp = tid / LANES;
            float most = -INFINITY;
            for (int k = warp * LANES; k < min(here, (warp + 1) * LANES); k++) most = fmaxf(most, scores[j * threads + k]);
            tops[j * warps + warp] = most;
        }
        __syncthreads();
        for (int j = 0; j < ASKS / 4; j++) {
            const int own = quarter * (ASKS / 4) + j;
            if (own >= count) break;
            float most = top[j];
            for (int warp = 0; warp < warps; warp++) most = fmaxf(most, tops[own * warps + warp]);
            const float less = expf(top[j] - most);
            sums[j] *= less;
            all[j] *= less;
            top[j] = most;
        }
        // Each share is calculated once for all columns of the values.
        for (int j = 0; j < ASKS / 4; j++) {
            const int own = quarter * (ASKS / 4) + j;
            if (own >= count) break;
            for (int k = column; k < here; k += size) scores[own * threads + k] = expf(scores[own * threads + k] - top[j]);
        }
        __syncthreads();
        for (int k = 0; k < here; k++) {
            const float value = values[kept + (size_t)(at + k) * size + column];
            for (int j = 0; j < ASKS / 4; j++) {
                const int own = quarter * (ASKS / 4) + j;
                if (own >= count) break;
                const float share = scores[own * threads + k];
                sums[j] = fmaf(share, value, sums[j]);
                all[j] += share;
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < ASKS / 4; j++) {
        const int own = quarter * (ASKS / 4) + j;
        if (own < count) out[((size_t)(first + own) * heads + head) * size + column] = sums[j] / all[j];
    }
}

extern "C" {

uint32_t shim_sight_norm(const Allocation *x, const Allocation *weights, const Allocation *bias, const Allocation *out, uint32_t n, uint32_t size, float eps) {
    REFUSE_IF(!n || !size || size > 65536)
    START(x)
    sight_norm<<<n, 256>>>(F(x), F(weights), bias->len ? F(bias) : NULL, F(out), size, eps);
    return cudaGetLastError();
}

uint32_t shim_sight_bend(const Allocation *x, const Allocation *bias, uint32_t n, uint32_t size, uint32_t kind) {
    REFUSE_IF(!n || !size || kind > 3)
    START(x)
    const uint64_t count = (uint64_t)n * size, blocks = (count + 255) / 256;
    sight_bend<<<blocks < 16384 ? blocks : 16384, 256>>>(F(x), bias->len ? F(bias) : NULL, size, kind, count);
    return cudaGetLastError();
}

uint32_t shim_sight_gate(const Allocation *x, const Allocation *gates, uint32_t n, uint32_t size) {
    REFUSE_IF(!n || !size)
    START(x)
    const uint64_t count = (uint64_t)n * size, blocks = (count + 255) / 256;
    sight_gate<<<blocks < 16384 ? blocks : 16384, 256>>>(F(x), F(gates), count);
    return cudaGetLastError();
}

uint32_t shim_sight_part(const Allocation *x, const Allocation *turns, const Allocation *queries, const Allocation *keys, const Allocation *values,
                         uint32_t n, uint32_t heads, uint32_t size) {
    REFUSE_IF(!n || !heads || !size || size % 2 || size > 256 || n > 65536 || heads > 256)
    START(x)
    sight_part<<<dim3(n, heads), size>>>(F(x), F(turns), F(queries), F(keys), F(values), n, heads, size);
    return cudaGetLastError();
}

uint32_t shim_sight_attend(const Allocation *queries, const Allocation *keys, const Allocation *values, const Allocation *out, uint32_t n, uint32_t heads,
                           uint32_t size, uint32_t run, uint32_t begin, uint32_t count) {
    REFUSE_IF(!n || !heads || !size || size > 128 || !run || !count || run > count || n > 65536 || heads > 256 || begin > n || count > n - begin)
    START(queries)
    const uint32_t threads = 4 * size, warps = (threads + LANES - 1) / LANES, tiles = (count + run - 1) / run * ((run + ASKS - 1) / ASKS);
    const size_t shared = sizeof(float) * (ASKS * size + ASKS * threads + ASKS * warps);
    REFUSE_IF(shared > 48 * 1024)
    sight_attend<<<dim3(tiles, heads), threads, shared>>>(F(queries), F(keys), F(values), F(out), n, heads, size, run, begin, begin + count, 1, false);
    return cudaGetLastError();
}

uint32_t shim_text_part(const Allocation *x, const Allocation *turns, const Allocation *out, uint32_t n, uint32_t heads, uint32_t size, uint32_t which) {
    REFUSE_IF(!n || !heads || !size || size % 2 || size > 256 || n > 65535 || heads > 256 || which > 2)
    START(x)
    text_part<<<dim3(n, heads), size>>>(F(x), F(turns), F(out), n, heads, size, which);
    return cudaGetLastError();
}

uint32_t shim_text_attend(const Allocation *queries, const Allocation *keys, const Allocation *values, const Allocation *out, uint32_t n, uint32_t heads,
                          uint32_t groups, uint32_t size, uint32_t begin, uint32_t count) {
    REFUSE_IF(!n || !heads || !groups || heads % groups || !size || size > 128 || !count || n > 65535 || heads > 256 || begin > n || count > n - begin)
    START(queries)
    const uint32_t threads = 4 * size, warps = (threads + LANES - 1) / LANES;
    const size_t shared = sizeof(float) * (ASKS * size + ASKS * threads + ASKS * warps);
    REFUSE_IF(shared > 48 * 1024)
    sight_attend<<<dim3((count + ASKS - 1) / ASKS, heads), threads, shared>>>(F(queries), F(keys), F(values), F(out), n, heads, size, count, begin, begin + count, heads / groups, true);
    return cudaGetLastError();
}

}
