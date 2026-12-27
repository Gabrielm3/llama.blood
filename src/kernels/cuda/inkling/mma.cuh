// The three tensor core products of the Inkling 2 kernels, on RTX PRO 6000 (sm_120a).
//
// In a warp, thread 4 * g + t (g = 0 to 7, t = 0 to 3) holds:
//   A: rows g (a[0], a[2]) and g + 8 (a[1], a[3])
//   B: column g (b[0], b[1])
//   C: rows g (c[0], c[1]) and g + 8 (c[2], c[3]), columns 2t and 2t + 1
// The inputs k in a register, and which row or column scale a thread supplies:
//   NVFP4  K = 64, 4 bits: a[0], a[1], b[0] hold k = 8t to 8t + 7, and a[2], a[3], b[1] hold 32 more.
//          A scale covers 16 inputs, so a row has 4, one per byte of a word.
//   MXFP8  K = 32, 8 bits: k = 4t to 4t + 3, and 16 more. A row has 1 scale, byte 0 here.
//   BF16   K = 16: k = 2t, 2t + 1, and 8 more.
// Row scales come from thread t = 0 (row g) and t = 1 (row g + 8), column scales from t = 0.
#pragma once
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
// The two block-scaled products in software, for `modal run bench/modal_inkling.py::memcheck` only: the memory
// checker does not support the RTX PRO 6000, and the GPUs that it supports lack these instructions.
template <bool FOUR> static __device__ __noinline__ float4 mma_soft(uint4 a, uint2 b, uint32_t sa, uint32_t sb) {
    uint32_t l;
    asm("mov.u32 %0, %%laneid;" : "=r"(l));
    const uint32_t row = l / 4 * 4, col = l % 4 * 8;
    const uint32_t sr[2] = {__shfl_sync(~0u, sa, row), __shfl_sync(~0u, sa, row + 1)};
    const uint32_t sc[2] = {__shfl_sync(~0u, sb, col), __shfl_sync(~0u, sb, col + 4)};
    auto twice_e2m1 = [](uint32_t v) { const int x = 0xc8643210u >> 4 * (v & 7) & 15; return v & 8 ? -x : x; };
    auto e4m3 = [](uint32_t v) {
        const uint32_t e = v >> 3 & 15, m = v & 7;
        const float x = e ? ldexpf(8.0f + m, (int)e - 10) : ldexpf((float)m, -9);
        return v & 128 ? -x : x;
    };
    float sum[4] = {0, 0, 0, 0};
#pragma unroll
    for (uint32_t h = 0; h < 2; h++)
#pragma unroll
    for (uint32_t p = 0; p < 4; p++) {
        const uint32_t x[2] = {__shfl_sync(~0u, h ? a.z : a.x, row + p), __shfl_sync(~0u, h ? a.w : a.y, row + p)};
        const uint32_t y[2] = {__shfl_sync(~0u, h ? b.y : b.x, col + p), __shfl_sync(~0u, h ? b.y : b.x, col + 4 + p)};
        const uint32_t block = FOUR ? 8 * (2 * h + p / 2) : 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t u = x[i / 2], v = y[i % 2], r = sr[i / 2] >> block & 255, q = sc[i % 2] >> block & 255;
            if (FOUR) {
                int part = 0;
#pragma unroll
                for (int k = 0; k < 32; k += 4) part += twice_e2m1(u >> k) * twice_e2m1(v >> k);
                sum[i] += 0.25f * part * (e4m3(r) * e4m3(q));
            } else {
                float part = 0;
#pragma unroll
                for (int k = 0; k < 32; k += 8) part += e4m3(u >> k & 255) * e4m3(v >> k & 255);
                sum[i] += part * ldexpf(1.0f, (int)(r + q) - 254);
            }
        }
    }
    return make_float4(sum[0], sum[1], sum[2], sum[3]);
}
template <bool FOUR> static __device__ __forceinline__ void mma_add(float *c, const uint32_t *a, const uint32_t *b, uint32_t sa, uint32_t sb) {
    const float4 x = mma_soft<FOUR>(make_uint4(a[0], a[1], a[2], a[3]), make_uint2(b[0], b[1]), sa, sb);
    c[0] += x.x, c[1] += x.y, c[2] += x.z, c[3] += x.w;
}
static __device__ __forceinline__ void mma_nvfp4(float *c, const uint32_t *a, const uint32_t *b, uint32_t sa, uint32_t sb) { mma_add<true>(c, a, b, sa, sb); }
static __device__ __forceinline__ void mma_mxfp8(float *c, const uint32_t *a, const uint32_t *b, uint32_t sa, uint32_t sb) { mma_add<false>(c, a, b, sa, sb); }
#else
static __device__ __forceinline__ void mma_nvfp4(float *c, const uint32_t *a, const uint32_t *b, uint32_t sa, uint32_t sb) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
}
static __device__ __forceinline__ void mma_mxfp8(float *c, const uint32_t *a, const uint32_t *b, uint32_t sa, uint32_t sb) {
    asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
}
#endif
static __device__ __forceinline__ void mma_bf16(float *c, const uint32_t *a, const uint32_t *b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
