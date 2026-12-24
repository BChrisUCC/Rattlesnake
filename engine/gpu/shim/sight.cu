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

// Each row sees all rows of its run, or with `causal` only those up to itself. `shared` heads after another have the same keys and values. The runs are
// those of the rows from `begin` to `stop`, and the last can be shorter. A block has ASKS queries of a head and takes KEYS keys at a time. Its 128 threads
// are 8 groups of 16 for 4 queries each. A thread first matches its queries with 2 keys, and then adds up COLUMNS numbers of the values for them. All
// that threads use together is in the shared memory, so the card's memory is read once for all queries. The highest score so far is taken off
// before `expf`, and what was added up before shrinks when it grows.
// 32 keys at a time were as fast as 64 or up to a fifth faster, on both cards (2026-12-24).
static constexpr int ASKS = 32, KEYS = 32;

template <int COLUMNS>
__global__ void sight_attend(const float *__restrict__ queries, const float *__restrict__ keys, const float *__restrict__ values, float *__restrict__ out,
                             int n, int heads, int size, int run, int begin, int stop, int shared, bool causal) {
    static constexpr int WIDE = 16 * COLUMNS;
    __shared__ __align__(16) float asks[WIDE][ASKS];
    __shared__ __align__(16) union { float keys[WIDE][KEYS]; float values[KEYS][WIDE]; } room;
    __shared__ __align__(16) float shares[KEYS][ASKS];
    constexpr int OWN = KEYS / 16, LOADS = KEYS * WIDE / 128; // keys of a thread, and the numbers it loads at once
    const int tid = threadIdx.x, group = tid / 16, own = tid % 16;
    const int tiles = (run + ASKS - 1) / ASKS, head = blockIdx.y, from = begin + (int)(blockIdx.x / tiles) * run, last = min(stop, from + run);
    const int first = from + (int)(blockIdx.x % tiles) * ASKS, count = min(ASKS, last - first), end = causal ? first + count : last;
    if (count <= 0) return;
    const size_t start = (size_t)head * n * size, kept = (size_t)(head / shared) * n * size;
    const float scale = 1.0f / sqrtf((float)size);
    // Queries past the end repeat the last one, and their results are dropped.
    for (int i = tid; i < WIDE * ASKS; i += 128) {
        const int column = i / ASKS, ask = first + min(i % ASKS, count - 1);
        asks[column][i % ASKS] = column < size ? queries[start + (size_t)ask * size + column] * scale : 0.0f;
    }
    float sums[4][COLUMNS] = {}, all[4] = {}, top[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (int at = from; at < end; at += KEYS) {
        const int here = min(KEYS, end - at);
        // All loads come before the first store, since they overlap then: with one after another the P100 took 1.4 times as long for a picture.
        float in[LOADS];
        #pragma unroll
        for (int l = 0; l < LOADS; l++) {
            const int i = tid + 128 * l, column = i / KEYS, key = i % KEYS;
            in[l] = key < here && column < size ? keys[kept + (size_t)column * n + at + key] : 0.0f;
        }
        #pragma unroll
        for (int l = 0; l < LOADS; l++) { const int i = tid + 128 * l; room.keys[i / KEYS][i % KEYS] = in[l]; }
        __syncthreads();
        float dots[4][OWN] = {};
        for (int i = 0; i < size; i++) {
            const float4 a = ((const float4 *)asks[i])[group];
            const float q[4] = {a.x, a.y, a.z, a.w};
            float k[OWN];
            #pragma unroll
            for (int j = 0; j < OWN; j += 2) { const float2 two = *(const float2 *)&room.keys[i][own * OWN + j]; k[j] = two.x; k[j + 1] = two.y; }
            #pragma unroll
            for (int r = 0; r < 4; r++)
                #pragma unroll
                for (int j = 0; j < OWN; j++) dots[r][j] = fmaf(q[r], k[j], dots[r][j]);
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int ask = first + min(4 * group + r, count - 1);
            float most = top[r];
            #pragma unroll
            for (int j = 0; j < OWN; j++) {
                const int key = own * OWN + j;
                if (key >= here || (causal && at + key > ask)) dots[r][j] = -INFINITY;
                most = fmaxf(most, dots[r][j]);
            }
            #pragma unroll
            for (int far = 8; far; far >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, far));
            const float less = expf(top[r] - most);
            top[r] = most;
            all[r] *= less;
            #pragma unroll
            for (int c = 0; c < COLUMNS; c++) sums[r][c] *= less;
            #pragma unroll
            for (int j = 0; j < OWN; j++) {
                const float share = expf(dots[r][j] - most);
                shares[own * OWN + j][4 * group + r] = share;
                all[r] += share;
            }
        }
        #pragma unroll
        for (int l = 0; l < LOADS; l++) {
            const int i = tid + 128 * l, key = i / WIDE, column = i % WIDE;
            in[l] = key < here && column < size ? values[kept + (size_t)(at + key) * size + column] : 0.0f;
        }
        #pragma unroll
        for (int l = 0; l < LOADS; l++) { const int i = tid + 128 * l; room.values[i / WIDE][i % WIDE] = in[l]; }
        __syncthreads();
        for (int k = 0; k < here; k++) {
            const float4 a = ((const float4 *)shares[k])[group];
            const float p[4] = {a.x, a.y, a.z, a.w};
            float v[COLUMNS];
            #pragma unroll
            for (int c = 0; c < COLUMNS; c++) v[c] = room.values[k][own * COLUMNS + c];
            #pragma unroll
            for (int r = 0; r < 4; r++)
                #pragma unroll
                for (int c = 0; c < COLUMNS; c++) sums[r][c] = fmaf(p[r], v[c], sums[r][c]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int far = 8; far; far >>= 1) all[r] += __shfl_xor_sync(0xffffffffu, all[r], far);
        const int ask = 4 * group + r;
        if (ask >= count) continue;
        #pragma unroll
        for (int c = 0; c < COLUMNS; c++) {
            const int column = own * COLUMNS + c;
            if (column < size) out[((size_t)(first + ask) * heads + head) * size + column] = sums[r][c] / all[r];
        }
    }
}

static uint32_t start_attend(const Allocation *queries, const Allocation *keys, const Allocation *values, const Allocation *out, uint32_t n, uint32_t heads,
                             uint32_t size, uint32_t run, uint32_t begin, uint32_t count, uint32_t shared, bool causal) {
    const dim3 grid((count + run - 1) / run * ((run + ASKS - 1) / ASKS), heads);
#define RUN(COLUMNS) sight_attend<COLUMNS><<<grid, 128>>>(F(queries), F(keys), F(values), F(out), n, heads, size, run, begin, begin + count, shared, causal)
    if (size <= 64) RUN(4); else if (size <= 80) RUN(5); else if (size <= 96) RUN(6); else RUN(8);
#undef RUN
    return cudaGetLastError();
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
    return start_attend(queries, keys, values, out, n, heads, size, run, begin, count, 1, false);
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
    return start_attend(queries, keys, values, out, n, heads, size, count, begin, count, heads / groups, true);
}

}
