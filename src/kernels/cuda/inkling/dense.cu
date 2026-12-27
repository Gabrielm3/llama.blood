// BF16 matrix products: the grouped q, r, gate, sink, k, v projection, the attention output, the router, the
// message controllers, and the vocabulary. A warp takes one panel of 16 output columns and up to 8 * GROUPS rows of X.
#include "ink.cuh"

namespace ik {

// Adds panel * X^T to acc. panel is a packed panel of CH chunks (load.cu), x is [row][16 * CH].
// acc[j] gets output columns g and g + 8 of rows row0 + 8j + 2t and + 1 (mma.cuh).
// stride is the length of a row of x. U is the number of chunks in flight.
template <uint32_t CH, uint32_t GROUPS, uint32_t U = GROUPS == 1 ? 16 : 8>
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

} // namespace ik

// grid (panels / 4, rows / (8 * GROUPS)); block 128
#define IK_DENSE(name, GROUPS, CH, PANELS, SETUP, X, PUT)                                                     \
    extern "C" __global__ void name(IK_ARGS) {                                                                \
        using namespace ik;                                                                                   \
        const uint32_t panel = blockIdx.x * 4 + threadIdx.x / 32, row0 = blockIdx.y * 8 * GROUPS;             \
        const InkStep *st = (const InkStep *)s;                                                               \
        uint32_t n = st->n_rows;                                                                              \
        SETUP                                                                                                 \
        if (panel >= (PANELS) || row0 >= n) return;                                                           \
        float acc[GROUPS][4] = {};                                                                            \
        panel_product<CH, GROUPS>(m + (uint64_t)panel * CH * 512, X, CH * 16, row0, n, acc);                           \
        panel_store<GROUPS>(acc, row0, n, [&](uint32_t r, uint32_t i, float v) { PUT; });                     \
    }

// The projection reads q, r, gate, and sink from input 0, k from input 1, and v from input 2. Without messages
// the three are the same row in an SWA layer, and only input 0 is set.
#define IK_PROJ_SETUP                                                                                         \
    const Visit v(c.chunk & 0xFFFFu);                                                                         \
    const uint8_t *m = w + w_layer(v.layer) + L_PROJ;                                                         \
    const uint32_t col = 16 * panel;                                                                          \
    const bool is_k = (col >= P_K && col < P_V) || (col >= P_DK && col < P_DV), is_v = col >= P_V && !is_k;   \
    const uint32_t src = !v.full && !v.looped ? 0 : is_k ? 1 : is_v ? 2 : 0;                                  \
    const uint32_t panels = v.full ? P_ALL / 16 : P_DK / 16;                                                  \
    const bf16 *x = (const bf16 *)(a + A_XIN) + (uint64_t)src * RC * D;                                       \
    bf16 *y = (bf16 *)(a + A_PROJ);
#define IK_PROJ_PUT y[(uint64_t)r * P_ALL + col + i] = (bf16)to_bf(v)
IK_DENSE(ik_proj_t1, 1, 144, panels, IK_PROJ_SETUP, x, IK_PROJ_PUT)
IK_DENSE(ik_proj_t4, 4, 144, panels, IK_PROJ_SETUP, x, IK_PROJ_PUT)

#define IK_WO_SETUP                                                                                           \
    const uint8_t *m = w + w_layer(Visit(c.chunk & 0xFFFFu).layer) + L_WO;                                    \
    const bf16 *x = (const bf16 *)(a + A_ATT);                                                                \
    bf16 *y = (bf16 *)(a + A_WO);
#define IK_WO_PUT y[(uint64_t)r * D + 16 * panel + i] = (bf16)to_bf(v)
IK_DENSE(ik_wo_t1, 1, 192, D / 16, IK_WO_SETUP, x, IK_WO_PUT)
IK_DENSE(ik_wo_t4, 4, 192, D / 16, IK_WO_SETUP, x, IK_WO_PUT)

#define IK_ROUTER_SETUP                                                                                       \
    const uint8_t *m = w + w_layer(Visit(c.chunk & 0xFFFFu).layer) + L_GATE;                                  \
    const bf16 *x = (const bf16 *)(a + A_MIN);                                                                \
    float *y = (float *)(a + A_RLOG);
IK_DENSE(ik_router_t1, 1, 144, EXPERTS / 16, IK_ROUTER_SETUP, x, y[r * EXPERTS + 16 * panel + i] = v)
IK_DENSE(ik_router_t4, 4, 144, EXPERTS / 16, IK_ROUTER_SETUP, x, y[r * EXPERTS + 16 * panel + i] = v)

// Logits 30 * tanh(z / 30) of the rows that need them. In PHASE_LAST that is the last row, stored as row 0.
#define IK_HEAD_SETUP                                                                                         \
    const uint8_t *m = w + W_HEAD;                                                                            \
    const bf16 *x = (const bf16 *)(a + A_XIN);                                                                \
    if (st->phase == PHASE_LAST) { x += (uint64_t)(n - 1) * D; n = 1; }                                       \
    float *y = (float *)(a + A_LOGITS);
#define IK_HEAD_PUT y[(uint64_t)r * VOCAB_ROWS + 16 * panel + i] = 30.0f * tanhf(v / 30.0f)
IK_DENSE(ik_head_t1, 1, 144, (VOCAB + 15) / 16, IK_HEAD_SETUP, x, IK_HEAD_PUT)
IK_DENSE(ik_head_t4, 4, 144, (VOCAB + 15) / 16, IK_HEAD_SETUP, x, IK_HEAD_PUT)

// The message controllers of layers 6 to 17, a product of rank 64 per stream. chunk >> 16 is 0 for the streams q,
// k, and v, and 1 for the MLP.
// grid (4 * streams, rows / 8); block 256: each warp takes an eighth of the 4,608 inputs of a panel.
extern "C" __global__ void ik_ctrl_down(IK_ARGS) {
    using namespace ik;
    __shared__ float part[7][32][4];
    const uint32_t stream = (c.chunk >> 16 ? 3 : 0) + blockIdx.x / 4, panel = blockIdx.x % 4, row0 = 8 * blockIdx.y;
    const uint32_t n = ((const InkStep *)s)->n_rows, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row0 >= n) return;
    const uint8_t *m = w + w_layer(Visit(c.chunk & 0xFFFFu).layer) + L_CTRL_DOWN + stream * CTRL_BYTES;
    const bf16 *x = (const bf16 *)(a + A_PAIR + stream * Scratch<D * 4>::bytes);
    bf16 *y = (bf16 *)(a + A_HID + stream * Scratch<RANK * 2>::bytes);
    float acc[1][4] = {};
    panel_product<36, 1, 18>(m + ((uint64_t)panel * 288 + warp * 36) * 512, x + warp * 576, 2 * D, row0, n, acc);
    if (warp)
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) part[warp - 1][lane][i] = acc[0][i];
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (uint32_t p = 0; p < 7; p++)
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) acc[0][i] = add(acc[0][i], part[p][lane][i]);
    panel_store<1>(acc, row0, n, [&](uint32_t r, uint32_t i, float v) { y[r * RANK + 16 * panel + i] = (bf16)to_bf(v); });
}
// grid (72 * streams, rows / 8); block 128
extern "C" __global__ void ik_ctrl_up(IK_ARGS) {
    using namespace ik;
    const uint32_t stream = (c.chunk >> 16 ? 3 : 0) + blockIdx.x / 72, panel = blockIdx.x % 72 * 4 + threadIdx.x / 32, row0 = 8 * blockIdx.y;
    const uint32_t n = ((const InkStep *)s)->n_rows;
    if (row0 >= n) return;
    const uint8_t *m = w + w_layer(Visit(c.chunk & 0xFFFFu).layer) + L_CTRL_UP + stream * CTRL_BYTES;
    const bf16 *x = (const bf16 *)(a + A_HID + stream * Scratch<RANK * 2>::bytes);
    float *y = (float *)(a + A_GF + stream * Scratch<D * 8>::bytes);
    float acc[1][4] = {};
    panel_product<4, 1, 4>(m + (uint64_t)panel * 4 * 512, x, RANK, row0, n, acc);
    panel_store<1>(acc, row0, n, [&](uint32_t r, uint32_t i, float v) { y[(uint64_t)r * 2 * D + 16 * panel + i] = v; });
}

// The best and second best token of each row, the lower ID on a tie. Writes InkOut records to the step output.
// grid (rows); block 1024
extern "C" __global__ void ik_argmax(IK_ARGS) {
    using namespace ik;
    __shared__ float sv[64];
    __shared__ uint32_t si[64];
    const InkStep *st = (const InkStep *)s;
    const uint32_t row = blockIdx.x, n = st->phase == PHASE_LAST ? 1 : st->n_rows, tid = threadIdx.x;
    if (row >= n) return;
    const float4 *z = (const float4 *)((const float *)(a + A_LOGITS) + (uint64_t)row * VOCAB_ROWS);
    float b0 = -FLT_MAX, b1 = -FLT_MAX;
    uint32_t i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu;
    auto take = [&](float x, uint32_t i) {
        if (x > b0 || (x == b0 && i < i0)) { b1 = b0; i1 = i0; b0 = x; i0 = i; }
        else if (x > b1 || (x == b1 && i < i1)) { b1 = x; i1 = i; }
    };
    for (uint32_t k = tid; k < (VOCAB + 3) / 4; k += 8 * 1024) {
        float4 v[8];
#pragma unroll
        for (uint32_t u = 0; u < 8; u++) v[u] = k + 1024 * u < (VOCAB + 3) / 4 ? z[k + 1024 * u] : make_float4(-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX);
#pragma unroll
        for (uint32_t u = 0; u < 8; u++) {
            const uint32_t i = 4 * (k + 1024 * u);
            if (i < VOCAB) take(v[u].x, i);
            if (i + 1 < VOCAB) take(v[u].y, i + 1);
            if (i + 2 < VOCAB) take(v[u].z, i + 2);
            if (i + 3 < VOCAB) take(v[u].w, i + 3);
        }
    }
#pragma unroll
    for (uint32_t d = 16; d; d /= 2) {
        const float x0 = __shfl_xor_sync(~0u, b0, d), x1 = __shfl_xor_sync(~0u, b1, d);
        const uint32_t j0 = __shfl_xor_sync(~0u, i0, d), j1 = __shfl_xor_sync(~0u, i1, d);
        take(x0, j0); take(x1, j1);
    }
    if (tid % 32 == 0) { sv[tid / 16] = b0; sv[tid / 16 + 1] = b1; si[tid / 16] = i0; si[tid / 16 + 1] = i1; }
    __syncthreads();
    if (tid == 0) {
        b0 = b1 = -FLT_MAX; i0 = i1 = 0xFFFFFFFFu;
        for (uint32_t k = 0; k < 64; k++) take(sv[k], si[k]);
        ((InkOut *)(s + st->output_off))[row] = InkOut{i0, i1, b0, b1};
    }
}
