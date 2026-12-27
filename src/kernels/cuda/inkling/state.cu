// The residual stream: embedding, short convolutions, and the depth attention that mixes finished blocks into the
// input of the next sublayer. In passes 2 and 3 a layer also gets a message, a mix of the last two blocks of the
// pass before, which a controller blends into its input.
//
// Every kernel here handles one row per block. A thread holds 8 channels.
#include "ink.cuh"

namespace ik {

constexpr float QUERY_SCALE = 1.0f / 48.0f; // 2304^-0.5

static __device__ __forceinline__ float rms_inv(float sum_sq) { return rsqrt_a(add(__fdiv_rn(sum_sq, (float)D), 1e-6f)); }

// out[q] is the sum of x[i] over the sources i < n, each divided by its RMS and weighted by a softmax over
// (query q * x[i]) / RMS. sh is shared, (N + N * Q) * 9 floats.
template <uint32_t N, uint32_t Q>
static __device__ __forceinline__ void depth_mix(const float (*x)[8], uint32_t n, uint32_t nq, const float *query, float (*out)[8], float *sh) {
    const uint32_t col = 8 * threadIdx.x;
    float v[N + N * Q];
#pragma unroll
    for (uint32_t i = 0; i < N; i++) {
        v[i] = 0;
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) v[i] = fmaf(x[i][k], x[i][k], v[i]);
    }
#pragma unroll
    for (uint32_t q = 0; q < Q; q++) {
        float y[8] = {};
        if (q < nq) load8(query + q * D + col, y);
#pragma unroll
        for (uint32_t i = 0; i < N; i++) {
            float t = 0;
#pragma unroll
            for (uint32_t k = 0; k < 8; k++) t = fmaf(mul(y[k], QUERY_SCALE), x[i][k], t);
            v[N + q * N + i] = t;
        }
    }
    block_sum<N + N * Q>(v, sh);
    float inv[N];
#pragma unroll
    for (uint32_t i = 0; i < N; i++) inv[i] = rsqrt_a(fmaf(v[i], 1.0f / (float)D, 1e-6f));
#pragma unroll
    for (uint32_t q = 0; q < Q; q++) {
        float l[N], top = -FLT_MAX, sum = 0;
#pragma unroll
        for (uint32_t i = 0; i < N; i++) {
            l[i] = i < n ? mul(v[N + q * N + i], inv[i]) : -FLT_MAX;
            top = fmaxf(top, l[i]);
        }
#pragma unroll
        for (uint32_t i = 0; i < N; i++) {
            l[i] = i < n ? expf(l[i] - top) : 0.0f;
            sum = add(sum, l[i]);
            l[i] = mul(l[i], inv[i]);
        }
        const float scale = __fdiv_rn(1.0f, sum);
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
            float t = 0;
#pragma unroll
            for (uint32_t i = 0; i < N; i++) t = i < n ? fmaf(l[i], x[i][k], t) : t;
            out[q][k] = mul(t, scale);
        }
    }
}

// y[q] /= RMS(y[q]), then times row q of weight. Without a weight it stops at the RMS.
template <uint32_t Q> static __device__ __forceinline__ void rms_norm(float (*y)[8], uint32_t nq, const bf16 *weight, float *sh) {
    float v[Q];
#pragma unroll
    for (uint32_t q = 0; q < Q; q++) {
        v[q] = 0;
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) v[q] = fmaf(y[q][k], y[q][k], v[q]);
    }
    block_sum<Q>(v, sh);
#pragma unroll
    for (uint32_t q = 0; q < Q; q++) {
        if (q >= nq) break;
        const float inv = rms_inv(v[q]);
        float wt[8];
        if (weight) load8(weight + q * D + 8 * threadIdx.x, wt);
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
            y[q][k] = mul(y[q][k], inv);
            if (weight) y[q][k] = mul(y[q][k], wt[k]);
        }
    }
}

// The convolution over this position and the 3 before it, plus the input itself, times 5^-0.5. It adds the
// input to the history. cur is row `row` of `rows_x`, which holds the inputs of all rows of this step.
static __device__ __forceinline__ void short_conv(const InkEntry *tab, uint8_t *a, uint32_t visit, const InkRow *rows, uint32_t row, uint32_t stream,
                                                  const bf16 *taps, const float *cur, const bf16 *rows_x, float *out) {
    const uint32_t col = 8 * threadIdx.x;
    const InkRow &r = rows[row];
    float tap[4][8], t[8] = {};
#pragma unroll
    for (uint32_t k = 0; k < 4; k++) load8(taps + 4 * col + 8 * k, tap[k]); // [channel][tap]: 2 channels per 8 values
#pragma unroll
    for (uint32_t k = 0; k < 4; k++) {
        const uint32_t lag = 3 - k;
        float x[8] = {};
        if (lag == 0)
#pragma unroll
            for (uint32_t i = 0; i < 8; i++) x[i] = cur[i];
        else if (rows_x && r.depth >= lag) load8(rows_x + (uint64_t)(row - lag) * D + col, x);
        else if (r.pos >= lag) load8(conv_at(tab, a, visit, r, r.pos - lag) + stream + col, x);
#pragma unroll
        for (uint32_t i = 0; i < 8; i++) t[i] = fmaf(x[i], tap[i / 2][i % 2 * 4 + k], t[i]);
    }
    store8(conv_at(tab, a, visit, r, r.pos) + stream + col, cur);
#pragma unroll
    for (uint32_t i = 0; i < 8; i++) out[i] = round_bf(mul(add(t[i], cur[i]), 0.4472135954999579f));
}

static __device__ __forceinline__ bf16 *stack_at(uint8_t *a, uint32_t block, uint32_t pass, uint32_t row) {
    return (bf16 *)(a + A_STACK + stack_slot(block, pass) * Scratch<D * 2>::bytes) + (uint64_t)row * D;
}
template <class T> static __device__ __forceinline__ T *stream_at(uint8_t *a, uint64_t base, uint32_t stream, uint32_t row, uint32_t width) {
    return (T *)(a + base + stream * up256((uint64_t)RC * width * sizeof(T))) + (uint64_t)row * width;
}

// The messages of streams stream0 to stream0 + nq - 1 for visit v, and the normalized pairs that go into the
// controllers. dest[q] is the input that message q blends into. A layer with one input uses dest[0] for all.
template <uint32_t Q>
static __device__ __forceinline__ void messages(const uint8_t *w, uint8_t *a, const Visit &v, uint32_t row, uint32_t stream0, float (*dest)[8], uint32_t n_dest, float *sh) {
    const uint32_t col = 8 * threadIdx.x;
    float bank[2][8], msg[Q][8];
    load8(stack_at(a, 2, v.pass - 1, row) + col, bank[0]);
    load8(stack_at(a, 3, v.pass - 1, row) + col, bank[1]);
    depth_mix<2, Q>(bank, 2, Q, (const float *)(w + w_layer(v.layer) + L_MSG_QUERY) + stream0 * D, msg, sh);
#pragma unroll
    for (uint32_t q = 0; q < Q; q++) {
        store8(stream_at<float>(a, A_MSG, stream0 + q, row, D) + col, msg[q]);
        if (q < n_dest) store8(stream_at<float>(a, A_DEST, stream0 + q, row, D) + col, dest[q]);
    }
    rms_norm<Q>(dest, n_dest, nullptr, sh);
    rms_norm<Q>(msg, Q, nullptr, sh);
#pragma unroll
    for (uint32_t q = 0; q < Q; q++) {
        bf16 *pair = stream_at<bf16>(a, A_PAIR, stream0 + q, row, 2 * D);
        store8(pair + col, dest[q < n_dest ? q : 0]);
        store8(pair + D + col, msg[q]);
    }
}

} // namespace ik

// Token to normalized embedding, and the input of layer 0. grid (rows); block 288
extern "C" __global__ void ik_embed(IK_ARGS) {
    using namespace ik;
    __shared__ float sh[ROW_WARPS];
    const uint32_t row = blockIdx.x, col = 8 * threadIdx.x;
    if (row >= ((const InkStep *)s)->n_rows) return;
    float x[1][8];
    load8((const bf16 *)(w + W_EMBED) + (uint64_t)rows_of(s)[row].token * D + col, x[0]);
    rms_norm<1>(x, 1, (const bf16 *)(w + W_EMBED_NORM), sh);
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) x[0][k] = round_bf(x[0][k]);
    store8(stack_at(a, 0, 0, row) + col, x[0]);
    rms_norm<1>(x, 1, (const bf16 *)(w + w_layer(0) + L_ATTN_NORM), sh);
    store8(stream_at<bf16>(a, A_XIN, 0, row, D) + col, x[0]);
}

// After attention: its convolution, then the MLP input. grid (rows); block 288
extern "C" __global__ void ik_mid(IK_ARGS) {
    using namespace ik;
    __shared__ float sh[10 * ROW_WARPS];
    const Visit v(c.chunk & 0xFFFFu);
    const uint32_t row = blockIdx.x, col = 8 * threadIdx.x;
    if (row >= ((const InkStep *)s)->n_rows) return;
    const uint8_t *L = w + w_layer(v.layer);
    const bf16 *wo = (const bf16 *)(a + A_WO);
    float cur[8], out[8], x[5][8] = {}, y[1][8];
    load8(wo + (uint64_t)row * D + col, cur);
    short_conv(tab, a, v.v, rows_of(s), row, STREAM_ATTN, (const bf16 *)(L + L_ATTN_CONV), cur, wo, out);
    store8((bf16 *)(a + A_AOUT) + (uint64_t)row * D + col, out);
    const uint32_t n = v.blocks + v.first; // finished blocks. The last source is the running block with out added.
#pragma unroll
    for (uint32_t i = 0; i < 5; i++) {
        if (i <= v.blocks) load8(stack_at(a, i, v.pass, row) + col, x[i]);
        if (i == n)
#pragma unroll
            for (uint32_t k = 0; k < 8; k++) x[i][k] = v.first ? out[k] : add(x[i][k], out[k]);
    }
    depth_mix<5, 1>(x, n + 1, 1, (const float *)(L + L_MLP_QUERY), y, sh);
    if (v.looped) {
        messages<1>(w, a, v, row, 3, y, 1, sh);
    } else {
        rms_norm<1>(y, 1, (const bf16 *)(L + L_MLP_NORM), sh);
        store8((bf16 *)(a + A_MIN) + (uint64_t)row * D + col, y[0]);
    }
}

// After the experts: their sum, its convolution, the residual update, and the inputs of the next visit or the
// final hidden state. grid (rows); block 288
extern "C" __global__ void ik_post(IK_ARGS) {
    using namespace ik;
    __shared__ float sh[20 * ROW_WARPS];
    const Visit v(c.chunk & 0xFFFFu), nv(v.v + 1);
    const uint32_t row = blockIdx.x, col = 8 * threadIdx.x;
    const bool last = v.v == 47;
    if (row >= ((const InkStep *)s)->n_rows) return;
    const uint8_t *L = w + w_layer(v.layer), *N = w + w_layer(last ? 0 : nv.layer);
    // The convolution needs the summed outputs of up to 3 rows before this one.
    const InkRow *rows = rows_of(s);
    const bf16 *o2 = (const bf16 *)(a + A_O2);
    float hist[4][8];
#pragma unroll
    for (uint32_t lag = 0; lag < 4; lag++) {
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) hist[lag][k] = 0;
        if (lag <= rows[row].depth) {
            float o[8][8];
#pragma unroll
            for (uint32_t i = 0; i < 8; i++) load8(o2 + ((uint64_t)(row - lag) * 8 + i) * D + col, o[i]);
#pragma unroll
            for (uint32_t i = 0; i < 8; i++)
#pragma unroll
                for (uint32_t k = 0; k < 8; k++) hist[lag][k] = add(hist[lag][k], o[i][k]);
#pragma unroll
            for (uint32_t k = 0; k < 8; k++) hist[lag][k] = round_bf(hist[lag][k]);
        } else if (rows[row].pos >= lag) {
            load8(conv_at(tab, a, v.v, rows[row], rows[row].pos - lag) + STREAM_MLP + col, hist[lag]);
        }
    }
    float tap[4][8], out[8] = {}, x[5][8] = {}, y[3][8] = {};
#pragma unroll
    for (uint32_t k = 0; k < 4; k++) load8((const bf16 *)(L + L_MLP_CONV) + 4 * col + 8 * k, tap[k]);
#pragma unroll
    for (uint32_t k = 0; k < 4; k++)
#pragma unroll
        for (uint32_t i = 0; i < 8; i++) out[i] = fmaf(hist[3 - k][i], tap[i / 2][i % 2 * 4 + k], out[i]);
    store8(conv_at(tab, a, v.v, rows[row], rows[row].pos) + STREAM_MLP + col, hist[0]);
#pragma unroll
    for (uint32_t i = 0; i < 8; i++) out[i] = round_bf(mul(add(out[i], hist[0][i]), 0.4472135954999579f));

    const uint32_t n = v.blocks + v.first;
    float ao[8];
    load8((const bf16 *)(a + A_AOUT) + (uint64_t)row * D + col, ao);
#pragma unroll
    for (uint32_t i = 0; i < 5; i++) {
        if (i <= v.blocks) load8(stack_at(a, i, v.pass, row) + col, x[i]);
        if (i == n)
#pragma unroll
            for (uint32_t k = 0; k < 8; k++) x[i][k] = round_bf(add(v.first ? ao[k] : add(x[i][k], ao[k]), out[k]));
    }
    float run[8];
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) run[k] = n == 1 ? x[1][k] : n == 2 ? x[2][k] : n == 3 ? x[3][k] : x[4][k];
    store8(stack_at(a, n, v.pass, row) + col, run);

    const uint32_t nq = !last && nv.full ? 3 : 1;
    if (nv.looped && nv.layer == 6) load8((const float *)(a + A_PDEST) + (uint64_t)row * D + col, y[0]); // a new pass
    else depth_mix<5, 3>(x, n + 1, nq, (const float *)(last ? w + W_OUT_QUERY : N + L_ATTN_QUERY), y, sh);
    if (nv.v == 6) store8((float *)(a + A_PDEST) + (uint64_t)row * D + col, y[0]);
    if (nv.looped) {
        messages<3>(w, a, nv, row, 0, y, nq, sh);
    } else {
        rms_norm<3>(y, nq, (const bf16 *)(last ? w + W_NORM : N + L_ATTN_NORM), sh);
#pragma unroll
        for (uint32_t q = 0; q < 3; q++)
            if (q < nq) store8(stream_at<bf16>(a, A_XIN, q, row, D) + col, y[q]);
    }
}

// (1 - tanh(forget)) * input + tanh(gain) * message, normalized: the inputs of a looped visit.
// chunk >> 16 is 0 for the streams q, k, and v, and 1 for the MLP. grid (rows, streams); block 288
extern "C" __global__ void ik_ctrl_blend(IK_ARGS) {
    using namespace ik;
    __shared__ float sh[ROW_WARPS];
    const Visit v(c.chunk & 0xFFFFu);
    const uint32_t row = blockIdx.x, col = 8 * threadIdx.x;
    const bool mlp = c.chunk >> 16;
    const uint32_t stream = mlp ? 3 : blockIdx.y, own = mlp || v.full ? stream : 0; // which input and norm
    if (row >= ((const InkStep *)s)->n_rows) return;
    const uint8_t *L = w + w_layer(v.layer);
    float gain[8], forget[8], dest[8], msg[8], y[1][8];
    const float *gf = stream_at<float>(a, A_GF, stream, row, 2 * D);
    load8(gf + col, gain);
    load8(gf + D + col, forget);
    load8(stream_at<float>(a, A_DEST, own, row, D) + col, dest);
    load8(stream_at<float>(a, A_MSG, stream, row, D) + col, msg);
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) y[0][k] = add(mul(add(1.0f, -tanhf(forget[k])), dest[k]), mul(tanhf(gain[k]), msg[k]));
    rms_norm<1>(y, 1, (const bf16 *)(mlp ? L + L_MLP_NORM : L + L_ATTN_NORM + own * D * 2), sh);
    store8(mlp ? (bf16 *)(a + A_MIN) + (uint64_t)row * D + col : stream_at<bf16>(a, A_XIN, stream, row, D) + col, y[0]);
}
