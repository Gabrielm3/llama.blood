// BF16 matrix products: the grouped q, r, gate, sink, k, v projection, the attention output, the router, the
// message controllers, and the vocabulary. A warp takes one panel of 16 output columns and up to 8 * GROUPS rows of X.
// The order of additions does not depend on the number of rows, so a row gets the same bits in every step.
#include "ink.cuh"

namespace ik {

// Adds panel * X^T to acc. panel is a packed panel of CH chunks (load.cu), x is [row][16 * CH].
// acc[j] gets output columns g and g + 8 of rows row0 + 8j + 2t and + 1 (mma.cuh).
// stride is the length of a row of x. U is the number of chunks in flight.
template <uint32_t CH, uint32_t GROUPS, uint32_t U>
static __device__ __forceinline__ void panel_product(const uint8_t *panel, const bf16 *x, uint32_t stride, uint32_t row0, uint32_t n_rows, float (*acc)[4]) {
    static_assert(CH % U == 0 && U % 2 == 0, "whole batches of chunk pairs");
    const uint32_t lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const uint4 *w = (const uint4 *)panel + lane;
    for (uint32_t c = 0; c < CH; c += U) {
        uint4 p[U], b[GROUPS][U / 2];
#pragma unroll
        for (uint32_t u = 0; u < U; u++) p[u] = w[(c + u) * 32];
#pragma unroll
        for (uint32_t j = 0; j < GROUPS; j++) {
            const uint32_t r = row0 + 8 * j + g;
            const uint4 *xr = (const uint4 *)(x + (uint64_t)r * stride);
#pragma unroll
            for (uint32_t u = 0; u < U / 2; u++) b[j][u] = r < n_rows ? xr[(c / 2 + u) * 4 + t] : make_uint4(0, 0, 0, 0);
        }
        loads_first();
#pragma unroll
        for (uint32_t u = 0; u < U; u++)
#pragma unroll
            for (uint32_t j = 0; j < GROUPS; j++) {
                const uint32_t bb[2] = {u % 2 ? b[j][u / 2].z : b[j][u / 2].x, u % 2 ? b[j][u / 2].w : b[j][u / 2].y};
                mma_bf16(acc[j], (const uint32_t *)&p[u], bb);
            }
    }
}

// Stores acc: out is [row][stride], col0 the first column of the panel.
template <uint32_t GROUPS, class F>
static __device__ __forceinline__ void panel_store(float (*acc)[4], uint32_t row0, uint32_t n_rows, F put) {
    const uint32_t lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
#pragma unroll
    for (uint32_t j = 0; j < GROUPS; j++)
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t r = row0 + 8 * j + 2 * t + i % 2;
            if (r < n_rows) put(r, g + 8 * (i / 2), acc[j][i]);
        }
}

// A product adds up 4 parts of its inputs, each on its own, in order. With few rows the 4 warps of a block take a part
// each of one panel. With many rows a warp takes one panel after part, and the 4 warps take 4 panels, which share X.
// put(row, column in the panel, value) stores the result.
template <uint32_t CH, uint32_t GROUPS, uint32_t U, class F>
static __device__ __forceinline__ void product_few(const uint8_t *m, const bf16 *x, uint32_t row0, uint32_t n, F put) {
    __shared__ float sh[3][32][GROUPS][4];
    const uint32_t part = threadIdx.x / 32, lane = threadIdx.x % 32;
    float acc[GROUPS][4] = {};
    panel_product<CH / 4, GROUPS, U>(m + part * (CH / 4) * 512, x + part * CH * 4, CH * 16, row0, n, acc);
    if (part)
#pragma unroll
        for (uint32_t i = 0; i < 4 * GROUPS; i++) sh[part - 1][lane][i / 4][i % 4] = acc[i / 4][i % 4];
    __syncthreads();
    if (part) return;
#pragma unroll
    for (uint32_t p = 0; p < 3; p++)
#pragma unroll
        for (uint32_t i = 0; i < 4 * GROUPS; i++) acc[i / 4][i % 4] = add(acc[i / 4][i % 4], sh[p][lane][i / 4][i % 4]);
    panel_store<GROUPS>(acc, row0, n, put);
}
template <uint32_t CH, uint32_t GROUPS, uint32_t U, class F>
static __device__ __forceinline__ void product_many(const uint8_t *m, const bf16 *x, uint32_t row0, uint32_t n, F put) {
    float sum[GROUPS][4];
    for (uint32_t part = 0; part < 4; part++) {
        float acc[GROUPS][4] = {};
        panel_product<CH / 4, GROUPS, U>(m + part * (CH / 4) * 512, x + part * CH * 4, CH * 16, row0, n, acc);
#pragma unroll
        for (uint32_t i = 0; i < 4 * GROUPS; i++) sum[i / 4][i % 4] = part ? add(sum[i / 4][i % 4], acc[i / 4][i % 4]) : acc[i / 4][i % 4];
    }
    panel_store<GROUPS>(sum, row0, n, put);
}

} // namespace ik

// Kernels NAME_t1 for up to 8 rows and NAME_t4 for more: grid (panels, rows / 8 or 32); block 128.
// NAME_t8 for more than 32 rows: grid (panels / 4, rows / 64); block 128.
#define IK_DENSE(name, SPLIT, GROUPS, CH, U, SETUP, X, PUT)                                                   \
    extern "C" __global__ void name(IK_ARGS) {                                                                \
        using namespace ik;                                                                                   \
        const Timed timed(s, c);                                                                              \
        const uint32_t panel = SPLIT ? blockIdx.x : blockIdx.x * 4 + threadIdx.x / 32, row0 = blockIdx.y * 8 * GROUPS; \
        const InkStep *st = (const InkStep *)s;                                                               \
        uint32_t n = st->n_rows, panels;                                                                      \
        SETUP                                                                                                 \
        if (panel >= panels || row0 >= n) return;                                                             \
        const auto put = [&](uint32_t r, uint32_t i, float v) { PUT; };                                       \
        if constexpr (SPLIT) product_few<CH, GROUPS, U>(m + (uint64_t)panel * CH * 512, X, row0, n, put);               \
        else product_many<CH, GROUPS, U>(m + (uint64_t)panel * CH * 512, X, row0, n, put);                    \
    }

// The projection reads q, r, gate, and sink from input 0, k from input 1, and v from input 2. Without messages
// the three are the same row in an SWA layer, and only input 0 is set. chunk >> 16 is 0 for all columns, 1 for those that the
// attention needs, and 2 for the gate and the sink, which only its last step needs.
#define IK_PROJ_SETUP                                                                                         \
    const Visit v(c.chunk & 0xFFFFu);                                                                         \
    const uint8_t *m = w + w_layer(v.layer) + L_PROJ;                                                         \
    const uint32_t part = c.chunk >> 16, gates = (P_K - P_GATE) / 16;                                         \
    const uint32_t all = part == 0 || (part == 1 && panel < P_GATE / 16) ? panel : part == 1 ? panel + gates : panel + P_GATE / 16; \
    const uint32_t col = 16 * all;                                                                            \
    const bool is_k = (col >= P_K && col < P_V) || (col >= P_DK && col < P_DV), is_v = col >= P_V && !is_k;   \
    const uint32_t src = !v.full && !v.looped ? 0 : is_k ? 1 : is_v ? 2 : 0;                                  \
    panels = part == 2 ? gates : (v.full ? P_ALL : P_DK) / 16 - (part == 1 ? gates : 0);                      \
    m += (int64_t)((int32_t)all - (int32_t)panel) * 144 * 512; /* the caller adds panel */                     \
    const bf16 *x = (const bf16 *)(a + A_XIN) + (uint64_t)src * RC * D;                                       \
    bf16 *y = (bf16 *)(a + A_PROJ);
#define IK_PROJ_PUT y[(uint64_t)r * P_ALL + col + i] = (bf16)to_bf(v)
IK_DENSE(ik_proj_t1, true, 1, 144, 18, IK_PROJ_SETUP, x, IK_PROJ_PUT)
IK_DENSE(ik_proj_t4, true, 4, 144, 6, IK_PROJ_SETUP, x, IK_PROJ_PUT)
IK_DENSE(ik_proj_t8, false, 8, 144, 4, IK_PROJ_SETUP, x, IK_PROJ_PUT)

#define IK_WO_SETUP                                                                                           \
    const uint8_t *m = w + w_layer(Visit(c.chunk & 0xFFFFu).layer) + L_WO;                                    \
    const bf16 *x = (const bf16 *)(a + A_ATT);                                                                \
    bf16 *y = (bf16 *)(a + A_WO);                                                                             \
    panels = D / 16;
#define IK_WO_PUT y[(uint64_t)r * D + 16 * panel + i] = (bf16)to_bf(v)
IK_DENSE(ik_wo_t1, true, 1, 192, 16, IK_WO_SETUP, x, IK_WO_PUT)
IK_DENSE(ik_wo_t4, true, 4, 192, 6, IK_WO_SETUP, x, IK_WO_PUT)
IK_DENSE(ik_wo_t8, false, 8, 192, 4, IK_WO_SETUP, x, IK_WO_PUT)

#define IK_ROUTER_SETUP                                                                                       \
    const uint8_t *m = w + w_layer(Visit(c.chunk & 0xFFFFu).layer) + L_GATE;                                  \
    const bf16 *x = (const bf16 *)(a + A_MIN);                                                                \
    float *y = (float *)(a + A_RLOG);                                                                         \
    panels = EXPERTS / 16;
#define IK_ROUTER_PUT y[r * EXPERTS + 16 * panel + i] = v
IK_DENSE(ik_router_t1, true, 1, 144, 18, IK_ROUTER_SETUP, x, IK_ROUTER_PUT)
IK_DENSE(ik_router_t4, true, 4, 144, 6, IK_ROUTER_SETUP, x, IK_ROUTER_PUT)
IK_DENSE(ik_router_t8, false, 8, 144, 4, IK_ROUTER_SETUP, x, IK_ROUTER_PUT)

// Logits 30 * tanh(z / 30) of the rows that need them. In PHASE_LAST that is the last row, stored as row 0.
// The matrix is large, so 4 warps take 4 panels also with few rows. grid (panels / 4, rows / (8, 32, or 64)); block 128
#define IK_HEAD_SETUP                                                                                         \
    const uint8_t *m = w + W_HEAD;                                                                            \
    const bf16 *x = (const bf16 *)(a + A_XIN);                                                                \
    if (st->phase == PHASE_LAST) { x += (uint64_t)(n - 1) * D; n = 1; }                                       \
    float *y = (float *)(a + A_LOGITS);                                                                       \
    panels = (VOCAB + 15) / 16;
#define IK_HEAD_PUT y[(uint64_t)r * VOCAB_ROWS + 16 * panel + i] = 30.0f * tanhf(v / 30.0f)
IK_DENSE(ik_head_t1, false, 1, 144, 18, IK_HEAD_SETUP, x, IK_HEAD_PUT)
IK_DENSE(ik_head_t4, false, 4, 144, 6, IK_HEAD_SETUP, x, IK_HEAD_PUT)
IK_DENSE(ik_head_t8, false, 8, 144, 4, IK_HEAD_SETUP, x, IK_HEAD_PUT)

namespace ik {

// The message controllers of layers 6 to 17, a product of rank 64 per stream. chunk >> 16 is 0 for the streams q,
// k, and v, and 1 for the MLP.
template <uint32_t GROUPS> static __device__ __forceinline__ void ctrl_down(const uint8_t *w, uint8_t *a, const uint8_t *s, const Consts &c) {
    __shared__ float part[7][32][GROUPS][4];
    const uint32_t stream = (c.chunk >> 16 ? 3 : 0) + blockIdx.x / 4, panel = blockIdx.x % 4, row0 = 8 * GROUPS * blockIdx.y;
    const uint32_t n = ((const InkStep *)s)->n_rows, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row0 >= n) return;
    const uint8_t *m = w + w_layer(Visit(c.chunk & 0xFFFFu).layer) + L_CTRL_DOWN + stream * CTRL_BYTES;
    const bf16 *x = (const bf16 *)(a + A_PAIR + stream * Scratch<D * 4>::bytes);
    bf16 *y = (bf16 *)(a + A_HID + stream * Scratch<RANK * 2>::bytes);
    float acc[GROUPS][4] = {};
    panel_product<36, GROUPS, GROUPS == 1 ? 18 : 6>(m + ((uint64_t)panel * 288 + warp * 36) * 512, x + warp * 576, 2 * D, row0, n, acc);
    if (warp)
#pragma unroll
        for (uint32_t i = 0; i < 4 * GROUPS; i++) part[warp - 1][lane][i / 4][i % 4] = acc[i / 4][i % 4];
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (uint32_t p = 0; p < 7; p++)
#pragma unroll
        for (uint32_t i = 0; i < 4 * GROUPS; i++) acc[i / 4][i % 4] = add(acc[i / 4][i % 4], part[p][lane][i / 4][i % 4]);
    panel_store<GROUPS>(acc, row0, n, [&](uint32_t r, uint32_t i, float v) { y[r * RANK + 16 * panel + i] = (bf16)to_bf(v); });
}
template <uint32_t GROUPS> static __device__ __forceinline__ void ctrl_up(const uint8_t *w, uint8_t *a, const uint8_t *s, const Consts &c) {
    const uint32_t stream = (c.chunk >> 16 ? 3 : 0) + blockIdx.x / 72, panel = blockIdx.x % 72 * 4 + threadIdx.x / 32, row0 = 8 * GROUPS * blockIdx.y;
    const uint32_t n = ((const InkStep *)s)->n_rows;
    if (row0 >= n) return;
    const uint8_t *m = w + w_layer(Visit(c.chunk & 0xFFFFu).layer) + L_CTRL_UP + stream * CTRL_BYTES;
    const bf16 *x = (const bf16 *)(a + A_HID + stream * Scratch<RANK * 2>::bytes);
    float *y = (float *)(a + A_GF + stream * Scratch<D * 8>::bytes);
    float acc[GROUPS][4] = {};
    panel_product<4, GROUPS, 4>(m + (uint64_t)panel * 4 * 512, x, RANK, row0, n, acc);
    panel_store<GROUPS>(acc, row0, n, [&](uint32_t r, uint32_t i, float v) { y[(uint64_t)r * 2 * D + 16 * panel + i] = v; });
}

} // namespace ik

// grid (4 * streams, rows / 8 or 32); block 256: each warp takes an eighth of the 4,608 inputs of a panel
extern "C" __global__ __launch_bounds__(256) void ik_ctrl_down_t1(IK_ARGS) { const ik::Timed timed(s, c); ik::ctrl_down<1>(w, a, s, c); }
extern "C" __global__ __launch_bounds__(256) void ik_ctrl_down_t4(IK_ARGS) { const ik::Timed timed(s, c); ik::ctrl_down<4>(w, a, s, c); }
// grid (72 * streams, rows / 8 or 64); block 128
extern "C" __global__ void ik_ctrl_up_t1(IK_ARGS) { const ik::Timed timed(s, c); ik::ctrl_up<1>(w, a, s, c); }
extern "C" __global__ void ik_ctrl_up_t8(IK_ARGS) { const ik::Timed timed(s, c); ik::ctrl_up<8>(w, a, s, c); }

// Reads weights that later kernels need, while the kernels beside it leave the memory idle, so that they are in the L2
// cache by then. No kernel waits for it (see cuda_bridge.c). chunk >> 16 says which:
//   0  the attention output of this visit and all of the next visit but that and its experts, and in the last visit the
//      start of the head
//   1  the down product of up to 16 jobs of this visit
// The grid leaves SMs to the kernels beside it, and few requests are in flight, since those kernels wait behind them:
// 36 blocks * 64 threads * 8 loads * 32 bytes = 0.6 MB. With 1.5 MB, `ik_pro` took 3 times as long. grid (36); block 64
extern "C" __global__ void ik_fetch(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    const uint32_t what = c.chunk >> 16, n = ((const InkStep *)s)->n_rows;
    const Visit v(c.chunk & 0xFFFFu), nv(v.v + 1);
    const bool last = v.v == 47;
    const uint8_t *L = w + w_layer(v.layer), *N = w + w_layer(last ? 0 : nv.layer);
    const uint32_t jobs = what ? min(16u, TOPK * n) : 1;
    const uint32_t index = blockIdx.x / jobs * 64 + threadIdx.x, threads = gridDim.x / jobs * 64;
    uint32_t sum = 0;
    // One word of every 32 bytes.
    auto touch = [&](const uint8_t *from, uint64_t bytes) {
        const uint64_t step = 32ull * threads;
        for (uint64_t i = 32ull * index; i < bytes; i += 8 * step)
#pragma unroll
            for (uint32_t k = 0; k < 8; k++) sum ^= *(const uint32_t *)(from + (i + k * step < bytes ? i + k * step : i));
    };
    if (what == 0) {
        touch(L + L_WO, L_GATE - L_WO);
        if (last) {
            touch(w + W_HEAD, 24 << 20);
        } else {
            touch(N + L_GATE, (nv.looped ? L_AMAX13 : L_CTRL_DOWN) - L_GATE);
            touch(N + L_PROJ, (nv.full ? P_ALL : P_DK) * D * 2);
        }
    } else {
        const bool fp8 = v.layer >= FP8_LAYER;
        const InkJob &job = ((const InkJob *)(a + A_JOBS))[blockIdx.x % jobs];
        if (job.n == 0) return;
        touch(L + l_w2(fp8) + job.expert * (codes13(fp8) / 2 / EXPERTS), codes13(fp8) / 2 / EXPERTS);
        touch(L + l_s2(fp8) + job.expert * (scales13(fp8) / 2 / EXPERTS), scales13(fp8) / 2 / EXPERTS);
    }
    // Without a use of the sum the compiler would drop the loads. Nothing reads this word.
    if (sum == 0x9E3779B9u) *(uint32_t *)(s + S_OUT + RL * sizeof(InkOut)) = sum;
}

// The best and second best token of each row, the lower ID on a tie. Every block finds those of 4,096 tokens, and the last
// one of a row to finish picks from all blocks and writes an InkOut record to the step output.
// grid (49, rows); block 256
extern "C" __global__ __launch_bounds__(256) void ik_argmax(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ InkOut sh[8];
    const InkStep *st = (const InkStep *)s;
    const uint32_t row = blockIdx.y, n = st->phase == PHASE_LAST ? 1 : st->n_rows, tid = threadIdx.x, piece = blockIdx.x, blocks = gridDim.x;
    if (row >= n) return;
    InkOut b = {0xFFFFFFFFu, 0xFFFFFFFFu, -FLT_MAX, -FLT_MAX};
    auto take = [&](float x, uint32_t i) {
        const bool first = x > b.top || (x == b.top && i < b.id), second = x > b.top2 || (x == b.top2 && i < b.id2);
        b.id2 = first ? b.id : second ? i : b.id2; b.top2 = first ? b.top : second ? x : b.top2;
        b.id = first ? i : b.id; b.top = first ? x : b.top;
    };
    const float4 *z = (const float4 *)((const float *)(a + A_LOGITS) + (uint64_t)row * VOCAB_ROWS) + 1024 * piece + tid;
    float4 x[4];
#pragma unroll
    for (uint32_t u = 0; u < 4; u++) x[u] = z[256 * u]; // the rows have room for 201,024 tokens, 49 pieces are 200,704
    loads_first();
#pragma unroll
    for (uint32_t u = 0; u < 4; u++) {
        const uint32_t i = 4096 * piece + 4 * (256 * u + tid);
        if (i < VOCAB) take(x[u].x, i);
        if (i + 1 < VOCAB) take(x[u].y, i + 1);
        if (i + 2 < VOCAB) take(x[u].z, i + 2);
        if (i + 3 < VOCAB) take(x[u].w, i + 3);
    }
#pragma unroll
    for (uint32_t d = 16; d; d /= 2) {
        const InkOut o = {__shfl_xor_sync(~0u, b.id, d), __shfl_xor_sync(~0u, b.id2, d), __shfl_xor_sync(~0u, b.top, d), __shfl_xor_sync(~0u, b.top2, d)};
        take(o.top, o.id); take(o.top2, o.id2);
    }
    if (tid % 32 == 0) sh[tid / 32] = b;
    __syncthreads();
    if (tid) return;
    InkOut *best = (InkOut *)(a + A_BEST) + row * PIECES;
    uint32_t *done = (uint32_t *)(a + A_BEST + up256(RL * PIECES * 16)) + row;
#pragma unroll
    for (uint32_t k = 1; k < 8; k++) { take(sh[k].top, sh[k].id); take(sh[k].top2, sh[k].id2); }
    best[piece] = b;
    __threadfence();
    if (atomicAdd(done, 1) + 1 != blocks) return;
    __threadfence();
    *done = 0;
    for (uint32_t k = 0; k < blocks; k++) {
        if (k == piece) continue;
        const InkOut o = best[k];
        take(o.top, o.id); take(o.top2, o.id2);
    }
    ((InkOut *)(s + S_OUT))[row] = b;
}
