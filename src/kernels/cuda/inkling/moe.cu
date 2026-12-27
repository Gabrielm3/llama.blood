// The mixture of experts: 8 of 128 experts per token. An expert is y = W2 * act(W13 * x), with 2,304 interleaved
// gate and up channels in the middle. Layers 0 to 19 have NVFP4 weights (4 bits), layers 20 to 23 MXFP8 (8 bits).
// Both products run on block-scaled codes in the tensor cores, so inputs are quantized to the same format.
//
// route: top 8 experts per row, their weights, and the codes of x.   group: rows by expert, 8 per job.
// up: W13 * x.   act: the activation, scaled by the expert's weight, and its codes.   down: W2 * act.
#include "ink.cuh"

namespace ik {

// Block maximum over WARPS warps. sh is shared.
template <uint32_t WARPS> static __device__ __forceinline__ float block_max(float v, float *sh) {
    v = warp_max(v);
    if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = v;
    __syncthreads();
    v = sh[0];
#pragma unroll
    for (uint32_t i = 1; i < WARPS; i++) v = fmaxf(v, sh[i]);
    return v;
}

// All 32 threads of a warp must call this, also those without values.
static __device__ __forceinline__ float pair_max(float v) { return fmaxf(v, __shfl_xor_sync(~0u, v, 1)); }

// Quantizes 16 values of a row of N. Block i is values 16i to 16i + 15. For MXFP8, threads 2i and 2i + 1 share a
// scale, and amax32 is the largest magnitude of both. codes and scales are the row's.
template <uint32_t N> static __device__ __forceinline__ void quantize(const float *x, uint32_t i, bool fp8, const RowScale &rs, float amax32, uint8_t *codes, uint8_t *scales) {
    uint32_t *out = (uint32_t *)codes;
    if (!fp8) {
        uint32_t code[2];
        scales[i] = (uint8_t)quant_nvfp4(x, rs, code);
        put_code(out, N / 64, 2 * i, code[0]);
        put_code(out, N / 64, 2 * i + 1, code[1]);
        return;
    }
    const uint32_t e = mxfp8_exponent(amax32);
#pragma unroll
    for (uint32_t k = 0; k < 4; k++)
        put_code(out, N / 32, 4 * i + k, mxfp8_value(x[4 * k], e) | mxfp8_value(x[4 * k + 1], e) << 8 | mxfp8_value(x[4 * k + 2], e) << 16 | mxfp8_value(x[4 * k + 3], e) << 24);
    if (i % 2 == 0) scales[i / 2] = (uint8_t)e;
}

} // namespace ik

// grid (rows); block 160
extern "C" __global__ void ik_route(IK_ARGS) {
    using namespace ik;
    __shared__ float sh[5], key[EXPERTS], z[EXPERTS], ls[TOPK];
    __shared__ uint32_t id[TOPK];
    const Visit v(c.chunk & 0xFFFFu);
    const uint32_t row = blockIdx.x, i = threadIdx.x;
    if (row >= ((const InkStep *)s)->n_rows) return;
    const uint8_t *L = w + w_layer(v.layer);
    const bool fp8 = v.layer >= FP8_LAYER;
    if (i < EXPERTS) {
        z[i] = ((const float *)(a + A_RLOG))[row * EXPERTS + i];
        key[i] = add(__fdiv_rn(1.0f, add(1.0f, expf(-z[i]))), ((const float *)(L + L_GATE_BIAS))[i]);
    }
    float x[16] = {}, amax = 0;
    if (i < D / 16) {
        const bf16 *in = (const bf16 *)(a + A_MIN) + (uint64_t)row * D + 16 * i;
        load8(in, x); load8(in + 8, x + 8);
#pragma unroll
        for (uint32_t k = 0; k < 16; k++) amax = fmaxf(amax, fabsf(x[k]));
    }
    const float whole = block_max<5>(amax, sh), pair = pair_max(amax);
    if (i < D / 16) quantize<D>(x, i, fp8, RowScale(whole), pair, a + A_XC + (uint64_t)row * D, a + A_XS + (uint64_t)row * 144);
    // The rank of expert i. The lower ID wins a tie.
    if (i < EXPERTS) {
        uint32_t rank = 0;
        for (uint32_t j = 0; j < EXPERTS; j++) rank += key[j] > key[i] || (key[j] == key[i] && j < i);
        if (rank < TOPK) {
            id[rank] = i;
            ls[rank] = add(fminf(z[i], 0.0f), -log1pf(expf(-fabsf(z[i]))));
        }
    }
    __syncthreads();
    if (i >= TOPK) return;
    float top = ls[0], e[TOPK];
#pragma unroll
    for (uint32_t k = 1; k < TOPK; k++) top = fmaxf(top, ls[k]);
#pragma unroll
    for (uint32_t k = 0; k < TOPK; k++) e[k] = expf(add(ls[k], -top));
    const float total = add(add(add(e[0], e[2]), add(e[1], e[3])), add(add(e[4], e[6]), add(e[5], e[7])));
    const uint32_t at = row * TOPK + i, x_id = id[i];
    ((uint32_t *)(a + A_IDS))[at] = x_id;
    ((float *)(a + A_GAMMA))[at] = mul(expf(add(ls[i], -add(top, logf(total)))), 8.0f);
    ((float *)(a + A_RS13))[at] = mul(mul(whole, ((const float *)(L + L_AMAX13))[x_id]), __frcp_rn(mul(1536.0f, *(const float *)(L + L_DEN13))));
}

// Lists the rows of each expert, 8 per job, and clears the unused jobs. grid (1); block 128
extern "C" __global__ void ik_group(IK_ARGS) {
    using namespace ik;
    __shared__ uint8_t of[RC * TOPK];
    __shared__ uint32_t jobs[EXPERTS];
    const uint32_t n = ((const InkStep *)s)->n_rows * TOPK, e = threadIdx.x;
    const uint32_t most = min(c.rows * TOPK, c.rows + EXPERTS); // jobs that the products look at
    for (uint32_t k = e; k < n; k += EXPERTS) of[k] = (uint8_t)((const uint32_t *)(a + A_IDS))[k];
    __syncthreads();
    uint32_t mine = 0, first = 0, total = 0;
    for (uint32_t k = 0; k < n; k++) mine += of[k] == e;
    jobs[e] = (mine + 7) / 8;
    __syncthreads();
    for (uint32_t k = 0; k < EXPERTS; k++) { first += k < e ? jobs[k] : 0; total += jobs[k]; }
    InkJob *out = (InkJob *)(a + A_JOBS);
    uint32_t seen = 0;
    if (mine)
        for (uint32_t k = 0; k < n; k++)
            if (of[k] == e) {
                InkJob &j = out[first + seen / 8];
                if (seen % 8 == 0) { j.expert = e; j.n = min(mine - seen, 8u); }
                j.slot[seen++ % 8] = k;
            }
    for (uint32_t k = total + e; k < most; k += EXPERTS) out[k].n = 0;
}

namespace ik {

// One panel of 16 outputs per warp for the rows of a job. U is the number of chunks in flight.
template <bool FP8, bool DOWN, uint32_t U> static __device__ __forceinline__ void expert_product(const uint8_t *w, uint8_t *a, const Consts &c) {
    constexpr uint32_t K = DOWN ? NE : D, CH = FP8 ? K / 32 : K / 64, SCALES = FP8 ? CH : 4 * CH, PER = FP8 ? 4 : 1;
    static_assert(CH % U == 0 && U % PER == 0, "whole batches");
    const InkJob &job = ((const InkJob *)(a + A_JOBS))[blockIdx.y];
    const uint32_t n = job.n;
    if (n == 0) return;
    const uint8_t *L = w + w_layer(Visit(c.chunk & 0xFFFFu).layer);
    const uint32_t panel = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const uint32_t out_row = job.expert * D + 16 * panel, slot = g < n ? job.slot[g] : 0;
    const uint8_t *code = L + (DOWN ? l_w2(FP8) : L_W13) + (uint64_t)(out_row / 16) * CH * 512 + 16 * lane;
    const uint8_t *scale = L + (DOWN ? l_s2(FP8) : l_s13(FP8)) + (uint64_t)(out_row + g + 8 * t) * SCALES;
    const uint8_t *x = DOWN ? a + A_AC + (uint64_t)slot * NE : a + A_XC + (uint64_t)(slot / 8) * D;
    const uint8_t *xs = DOWN ? a + A_AS + (uint64_t)slot * 72 : a + A_XS + (uint64_t)(slot / 8) * 144;
    const uint2 *xt = (const uint2 *)x + t * CH;
    float acc[4] = {};
    for (uint32_t c0 = 0; c0 < CH; c0 += U) {
        uint4 p[U];
        uint2 b[U];
        uint32_t sa[U / PER], sb[U / PER];
#pragma unroll
        for (uint32_t i = 0; i < U; i++) {
            p[i] = *(const uint4 *)(code + (uint64_t)(c0 + i) * 512);
            b[i] = g < n ? xt[c0 + i] : make_uint2(0, 0);
        }
#pragma unroll
        for (uint32_t i = 0; i < U / PER; i++) {
            sa[i] = t < 2 ? ((const uint32_t *)scale)[c0 / PER + i] : 0;
            sb[i] = t == 0 && g < n ? ((const uint32_t *)xs)[c0 / PER + i] : 0;
        }
        loads_first();
#pragma unroll
        for (uint32_t i = 0; i < U; i++) {
            const uint32_t bb[2] = {b[i].x, b[i].y};
            if (FP8) mma_mxfp8(acc, (const uint32_t *)&p[i], bb, sa[i / PER] >> 8 * (i % PER) & 255u, sb[i / PER] >> 8 * (i % PER) & 255u);
            else mma_nvfp4(acc, (const uint32_t *)&p[i], bb, sa[i / PER], sb[i / PER]);
        }
    }
    bf16 *y = (bf16 *)(a + (DOWN ? A_O2 : A_O13));
    const float *rs = (const float *)(a + (DOWN ? A_RS2 : A_RS13));
#pragma unroll
    for (uint32_t i = 0; i < 2; i++) {
        if (2 * t + i >= n) continue;
        const uint32_t to = job.slot[2 * t + i];
        const float f = FP8 ? 1.0f : rs[to];
        y[(uint64_t)to * D + 16 * panel + g] = (bf16)to_bf(FP8 ? acc[i] : mul(acc[i], f));
        y[(uint64_t)to * D + 16 * panel + g + 8] = (bf16)to_bf(FP8 ? acc[2 + i] : mul(acc[2 + i], f));
    }
}

} // namespace ik

// grid (36, jobs); block 128
extern "C" __global__ void ik_up_nv4(IK_ARGS) { ik::expert_product<false, false, 18>(w, a, c); }
extern "C" __global__ void ik_up_mx8(IK_ARGS) { ik::expert_product<true, false, 24>(w, a, c); }
extern "C" __global__ void ik_down_nv4(IK_ARGS) { ik::expert_product<false, true, 18>(w, a, c); }
extern "C" __global__ void ik_down_mx8(IK_ARGS) { ik::expert_product<true, true, 12>(w, a, c); }

// 4 tanh(gate / 4) * sigmoid(gate) * 25 tanh(up / 25) * weight. grid (8, rows); block 96, of which 72 work
extern "C" __global__ void ik_act(IK_ARGS) {
    using namespace ik;
    __shared__ float sh[3];
    const Visit v(c.chunk & 0xFFFFu);
    const uint32_t row = blockIdx.y, at = row * TOPK + blockIdx.x, i = threadIdx.x;
    if (row >= ((const InkStep *)s)->n_rows) return;
    const uint8_t *L = w + w_layer(v.layer);
    auto tanh_a = [](float x) { float r; asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; };
    float y[16] = {}, amax = 0;
    if (i < NE / 16) {
        const float gamma = ((const float *)(a + A_GAMMA))[at];
        const bf16 *in = (const bf16 *)(a + A_O13) + (uint64_t)at * D + 32 * i;
        float x[32];
#pragma unroll
        for (uint32_t k = 0; k < 4; k++) load8(in + 8 * k, x + 8 * k);
#pragma unroll
        for (uint32_t k = 0; k < 16; k++) {
            const float gate = x[2 * k], up = x[2 * k + 1];
            const float capped = mul(4.0f, tanh_a(mul(gate, 0.25f))), wide = mul(25.0f, tanh_a(__fdiv_rn(up, 25.0f)));
            y[k] = round_bf(mul(mul(mul(capped, sigmoid_a(gate)), wide), gamma));
            amax = fmaxf(amax, fabsf(y[k]));
        }
    }
    const float whole = block_max<3>(amax, sh), pair = pair_max(amax);
    if (i < NE / 16) quantize<NE>(y, i, v.layer >= FP8_LAYER, RowScale(whole), pair, a + A_AC + (uint64_t)at * NE, a + A_AS + (uint64_t)at * 72);
    if (i == 0) {
        const uint32_t e = ((const uint32_t *)(a + A_IDS))[at];
        ((float *)(a + A_RS2))[at] = mul(mul(whole, ((const float *)(L + L_AMAX2))[e]), __frcp_rn(mul(1536.0f, *(const float *)(L + L_DEN2))));
    }
}
