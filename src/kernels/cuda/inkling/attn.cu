// Attention with learned relative positions, and with keys that many agents share.
//
// The score of query q at position p for key k at position j is q * k / sqrt(128) + bias(p - j), where the bias of
// distances 0 to 1,023 comes from a projection of the token. FULL layers read all keys and have no bias beyond
// that. SWA layers read only those 1,024 keys. A sink score, which has no value, takes part in the softmax.
//
// Keys are split at multiples of 256 positions into leaves. A block takes one KV head and one leaf for many query
// rows, and writes a partial {max score, mass, sum of values} per query. So keys in the shared prefix are read
// from memory once per step, not once per agent. ik_merge adds up the leaves of a row in order of position.
// Because leaves do not depend on who owns the keys, a shared prefix gives the same bits as private copies.
#include "ink.cuh"

namespace ik {

constexpr float SCORE_SCALE = 0.08838834764831845f; // 128^-0.5
constexpr float Q_CLIP = 22.627416997969522f, R_CLIP = 8.0f, CLIP_EPS = 1e-6f;

static __device__ __forceinline__ float l2_clip(float sum_sq, float limit) {
    const float norm = sum_sq > 0 ? mul(sum_sq, rsqrt_a(sum_sq)) : 0.0f;
    return fminf(__fdiv_rn(limit, add(norm, CLIP_EPS)), 1.0f);
}

} // namespace ik

// Per token and KV head h: clips q and r of heads 3h to 3h + 2, computes the bias of the 1,024 distances, runs the
// convolutions of k and v, and writes both to the caches. grid (8, rows); block 128
extern "C" __global__ void ik_pro(IK_ARGS) {
    using namespace ik;
    __shared__ float sh[5][4];
    const Visit v(c.chunk & 0xFFFFu);
    const uint32_t h = blockIdx.x, row = blockIdx.y, i = threadIdx.x;
    if (row >= ((const InkStep *)s)->n_rows) return;
    const InkRow r = rows_of(s)[row];
    const uint8_t *L = w + w_layer(v.layer);
    const bf16 *proj = (const bf16 *)(a + A_PROJ) + (uint64_t)row * P_ALL;
    const float tau = v.full ? add(1.0f, mul(0.1f, logf(fmaxf(__fdiv_rn((float)(r.pos + 1), 8192.0f), 1.0f)))) : 1.0f;

    float q[3], kv[2], sum[5];
#pragma unroll
    for (uint32_t k = 0; k < 3; k++) {
        const uint32_t e = (3 * h + k) * HD + i;
        q[k] = mul(bf(proj[P_Q + e]), bf(((const bf16 *)(L + L_Q_SCALE))[e]));
        sum[k] = mul(q[k], q[k]);
    }
    const uint32_t col = h * HD + i;
#pragma unroll
    for (uint32_t kind = 0; kind < 2; kind++) {
        const uint32_t p = kind ? P_V : P_K, stream = kind ? STREAM_V : STREAM_K;
        const bf16 *tap = (const bf16 *)(L + (kind ? L_V_CONV : L_K_CONV));
        const float cur = bf(proj[p + col]);
        float x[4] = {cur, 0, 0, 0}, t = 0;
#pragma unroll
        for (uint32_t lag = 1; lag < 4; lag++) {
            if (r.depth >= lag) x[lag] = bf((proj - (uint64_t)lag * P_ALL)[p + col]);
            else if (r.pos >= lag) x[lag] = bf((conv_at(tab, a, v.v, r, r.pos - lag) + stream)[col]);
        }
        if (v.full) { // the taps depend on the token
            const bf16 *dyn = proj + (kind ? P_DV : P_DK) + 4 * h;
#pragma unroll
            for (uint32_t lag = 0; lag < 4; lag++) {
                const float g = add(bf(tap[lag * 1024 + col]), bf(dyn[lag]));
                t = lag ? fmaf(x[lag], g, t) : mul(x[0], g);
            }
        } else {
#pragma unroll
            for (uint32_t k = 0; k < 4; k++) t = fmaf(x[3 - k], bf(tap[col * 4 + k]), t);
        }
        (conv_at(tab, a, v.v, r, r.pos) + stream)[col] = proj[p + col];
        kv[kind] = round_bf(mul(add(t, cur), v.full ? 1.0f / 3.0f : 0.4472135954999579f));
        sum[3 + kind] = mul(kv[kind], kv[kind]);
    }
#pragma unroll
    for (uint32_t k = 0; k < 5; k++) {
        sum[k] = warp_sum(sum[k]);
        if (i % 32 == 0) sh[k][i / 32] = sum[k];
    }
    __syncthreads();
#pragma unroll
    for (uint32_t k = 0; k < 5; k++) sum[k] = add(add(add(sh[k][0], sh[k][1]), sh[k][2]), sh[k][3]);
#pragma unroll
    for (uint32_t k = 0; k < 3; k++) {
        float y = mul(q[k], l2_clip(sum[k], Q_CLIP));
        if (v.full) y = mul(round_bf(y), tau);
        ((bf16 *)(a + A_QC))[((uint64_t)row * HQ + 3 * h + k) * HD + i] = (bf16)to_bf(y);
    }
    const Cache cache(tab, a, v, h, r.agent, r.prefix_len);
    cache.at(0, r.pos)[i] = (bf16)to_bf(mul(kv[0], l2_clip(sum[3], Q_CLIP)));
    cache.at(1, r.pos)[i] = (bf16)to_bf(mul(kv[1], rsqrt_a(add(__fdiv_rn(sum[4], (float)HD), 1e-6f))));

    // Thread i computes the bias of distances 8i to 8i + 7.
    float d[16][8];
#pragma unroll
    for (uint32_t j = 0; j < 16; j++) load8((const bf16 *)(L + L_REL) + j * EXTENT + 8 * i, d[j]);
#pragma unroll
    for (uint32_t k = 0; k < 3; k++) {
        float x[16], t = 0, y[8] = {};
        load8(proj + P_R + (3 * h + k) * DREL, x);
        load8(proj + P_R + (3 * h + k) * DREL + 8, x + 8);
        float g[16];
        load8((const bf16 *)(L + L_R_SCALE) + (3 * h + k) * DREL, g);
        load8((const bf16 *)(L + L_R_SCALE) + (3 * h + k) * DREL + 8, g + 8);
#pragma unroll
        for (uint32_t j = 0; j < 16; j++) { x[j] = mul(x[j], g[j]); t = fmaf(x[j], x[j], t); }
        const float clip = l2_clip(t, R_CLIP);
#pragma unroll
        for (uint32_t j = 0; j < 16; j++) {
            x[j] = round_bf(mul(x[j], clip));
            if (v.full) x[j] = round_bf(mul(x[j], tau));
#pragma unroll
            for (uint32_t e = 0; e < 8; e++) y[e] = fmaf(x[j], d[j][e], y[e]);
        }
        store8((bf16 *)(a + A_REL) + ((uint64_t)row * HQ + 3 * h + k) * EXTENT + 8 * i, y);
    }
}

namespace ik {

struct Partial { float m, l; }; // the largest score, and the sum of exp(score - m)

// One leaf of one KV head for the queries of up to 16 * SETS / 3 rows. A warp takes 16 queries and half a leaf, in
// two atoms of 64 keys. In a warp, thread 4g + t holds dimensions 32t to 32t + 31 of queries g and g + 8 and of
// keys g mod 8. Of the values it holds dimensions 16g to 16g + 15 of keys 2t and 2t + 1 mod 8.
template <uint32_t SETS, bool SHARED>
static __device__ __forceinline__ void attend(const uint8_t *w, const InkEntry *tab, uint8_t *a, const uint8_t *s, const Consts &c) {
    __shared__ float su[SETS][32][64];
    __shared__ Partial sp[SETS][32][2];
    constexpr uint32_t ROWS = SHARED ? (SETS == 3 ? 16 : SETS == 2 ? 8 : 5) : 1;
    const Visit v(c.chunk & 0xFFFFu);
    const InkStep *st = (const InkStep *)s;
    const InkRow *rows = rows_of(s);
    const uint32_t h = blockIdx.x % HK, slot = blockIdx.x / HK, row0 = blockIdx.y * ROWS, n = st->n_rows;
    if (row0 >= n) return;
    const uint32_t row1 = row0 + ROWS < n ? row0 + ROWS : n;
    uint32_t lo = rows[row0].pos, hi = lo; // the positions of these rows
    if (SHARED)
        for (uint32_t r = row0 + 1; r < row1; r++) { lo = min(lo, rows[r].pos); hi = max(hi, rows[r].pos); }
    const uint32_t from = v.full || lo < WINDOW ? 0 : (lo - (WINDOW - 1)) / LEAF, split = rows[row0].prefix_len / LEAF;
    // Shared leaves end at the last whole leaf of the prefix. When the rows are the prefix, they are all shared.
    const uint32_t end = rows[row0].agent == PREFIX || !SHARED ? hi / LEAF + 1 : split;
    const uint32_t leaf = (SHARED ? from : max(from, split)) + slot;
    if (leaf >= end) return;

    const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, set = warp / 2, half = warp % 2;
    const Cache cache(tab, a, v, h, SHARED ? (uint32_t)PREFIX : rows[row0].agent, rows[row0].prefix_len);
    uint32_t q[2][16], qrow[2], qpos[2];
    const bf16 *bias[2];
    Partial p[2];
    float u[16][4];
#pragma unroll
    for (uint32_t i = 0; i < 2; i++) {
        const uint32_t j = 16 * set + g + 8 * i, r = row0 + j / 3;
        qrow[i] = r;
        qpos[i] = r < row1 ? rows[r].pos : 0;
        const bf16 *src = (const bf16 *)(a + A_QC) + (((uint64_t)r * HQ + 3 * h + j % 3) * HD + 32 * t);
#pragma unroll
        for (uint32_t k = 0; k < 4; k++) {
            const uint4 x = r < row1 ? ((const uint4 *)src)[k] : make_uint4(0, 0, 0, 0);
            q[i][4 * k] = x.x; q[i][4 * k + 1] = x.y; q[i][4 * k + 2] = x.z; q[i][4 * k + 3] = x.w;
        }
        bias[i] = (const bf16 *)(a + A_REL) + ((uint64_t)r * HQ + 3 * h + j % 3) * EXTENT;
        p[i] = Partial{-FLT_MAX, 0};
    }
#pragma unroll
    for (uint32_t d = 0; d < 16; d++)
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) u[d][i] = 0;

    for (uint32_t atom = 0; atom < 2; atom++) {
        const uint32_t key0 = leaf * LEAF + half * 128 + atom * 64;
        float x[8][4] = {};
#pragma unroll
        for (uint32_t j0 = 0; j0 < 8; j0 += 4) {
            uint4 k[4][4];
#pragma unroll
            for (uint32_t j = 0; j < 4; j++) {
                const uint32_t key = key0 + 8 * (j0 + j) + g;
                const uint4 *src = (const uint4 *)(cache.at(0, key) + 32 * t);
#pragma unroll
                for (uint32_t e = 0; e < 4; e++) k[j][e] = key <= hi ? src[e] : make_uint4(0, 0, 0, 0);
            }
            loads_first();
#pragma unroll
            for (uint32_t j = 0; j < 4; j++)
#pragma unroll
                for (uint32_t e = 0; e < 8; e++) {
                    const uint32_t aa[4] = {q[0][2 * e], q[1][2 * e], q[0][2 * e + 1], q[1][2 * e + 1]};
                    const uint4 y = k[j][e / 2];
                    const uint32_t bb[2] = {e % 2 ? y.z : y.x, e % 2 ? y.w : y.y};
                    mma_bf16(x[j0 + j], aa, bb);
                }
        }
        // Scores. Bias, mask, and the largest score of each query.
        float top[2] = {-FLT_MAX, -FLT_MAX}, mass[2] = {0, 0};
#pragma unroll
        for (uint32_t j = 0; j < 8; j++)
#pragma unroll
            for (uint32_t i = 0; i < 4; i++) {
                const uint32_t key = key0 + 8 * j + 2 * t + i % 2, e = i / 2, far = qpos[e] - key;
                const bool ok = qrow[e] < row1 && key <= qpos[e] && (v.full || far < WINDOW);
                const float b = ok && far < EXTENT ? bf(bias[e][far]) : 0.0f;
                x[j][i] = ok ? add(mul(x[j][i], SCORE_SCALE), b) : -FLT_MAX;
                top[e] = fmaxf(top[e], x[j][i]);
            }
        uint32_t pack[2][8];
#pragma unroll
        for (uint32_t e = 0; e < 2; e++) {
            top[e] = fmaxf(top[e], __shfl_xor_sync(~0u, top[e], 1));
            top[e] = fmaxf(top[e], __shfl_xor_sync(~0u, top[e], 2));
            const float m = fmaxf(p[e].m, top[e]), old = p[e].l > 0 ? expf(p[e].m - m) : 0.0f;
#pragma unroll
            for (uint32_t j = 0; j < 8; j++) {
                const float y0 = x[j][2 * e] == -FLT_MAX ? 0.0f : expf(x[j][2 * e] - m);
                const float y1 = x[j][2 * e + 1] == -FLT_MAX ? 0.0f : expf(x[j][2 * e + 1] - m);
                mass[e] += y0 + y1;
                pack[e][j] = pack_bf(y0, y1);
            }
            mass[e] += __shfl_xor_sync(~0u, mass[e], 1);
            mass[e] += __shfl_xor_sync(~0u, mass[e], 2);
            p[e].l = fmaf(p[e].l, old, mass[e]);
            p[e].m = m;
#pragma unroll
            for (uint32_t d = 0; d < 16; d++) { u[d][2 * e] = mul(u[d][2 * e], old); u[d][2 * e + 1] = mul(u[d][2 * e + 1], old); }
        }
#pragma unroll
        for (uint32_t j0 = 0; j0 < 4; j0 += 2) {
            uint4 y[2][4][2];
#pragma unroll
            for (uint32_t j = 0; j < 2; j++)
#pragma unroll
                for (uint32_t i = 0; i < 4; i++) {
                    const uint32_t key = key0 + 16 * (j0 + j) + 8 * (i / 2) + 2 * t + i % 2;
                    const uint4 *src = (const uint4 *)(cache.at(1, key) + 16 * g);
#pragma unroll
                    for (uint32_t e = 0; e < 2; e++) y[j][i][e] = key <= hi ? src[e] : make_uint4(0, 0, 0, 0);
                }
            loads_first();
#pragma unroll
            for (uint32_t j = 0; j < 2; j++) {
                const uint32_t aa[4] = {pack[0][2 * (j0 + j)], pack[1][2 * (j0 + j)], pack[0][2 * (j0 + j) + 1], pack[1][2 * (j0 + j) + 1]};
#pragma unroll
                for (uint32_t d = 0; d < 16; d += 2) {
                    uint32_t z[4];
#pragma unroll
                    for (uint32_t i = 0; i < 4; i++) {
                        const uint4 f = y[j][i][d / 8];
                        z[i] = d % 8 / 2 == 0 ? f.x : d % 8 / 2 == 1 ? f.y : d % 8 / 2 == 2 ? f.z : f.w;
                    }
                    const uint32_t b0[2] = {(z[0] & 0xFFFFu) | z[1] << 16, (z[2] & 0xFFFFu) | z[3] << 16};
                    const uint32_t b1[2] = {z[0] >> 16 | (z[1] & 0xFFFF0000u), z[2] >> 16 | (z[3] & 0xFFFF0000u)};
                    mma_bf16(u[d], aa, b0);
                    mma_bf16(u[d + 1], aa, b1);
                }
            }
        }
    }
    // The second half of the leaf goes to the warp of the first half.
    if (half) {
#pragma unroll
        for (uint32_t d = 0; d < 16; d++)
#pragma unroll
            for (uint32_t i = 0; i < 4; i++) su[set][lane][4 * d + i] = u[d][i];
        sp[set][lane][0] = p[0]; sp[set][lane][1] = p[1];
    }
    __syncthreads();
    if (half) return;
#pragma unroll
    for (uint32_t e = 0; e < 2; e++) {
        const uint32_t j = 16 * set + g + 8 * e;
        if (qrow[e] >= row1) continue;
        const Partial o = sp[set][lane][e];
        const float m = fmaxf(p[e].m, o.m), f0 = p[e].l > 0 ? expf(p[e].m - m) : 0.0f, f1 = o.l > 0 ? expf(o.m - m) : 0.0f;
        const uint64_t at = ((uint64_t)qrow[e] * LEAVES + (v.full ? leaf : leaf % 8)) * HQ + 3 * h + j % 3;
        if (t == 0) ((Partial *)(a + A_PM))[at] = Partial{m, fmaf(p[e].l, f0, mul(o.l, f1))};
        float *out = (float *)(a + A_PU) + at * HD + 32 * t;
#pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            float y[16];
#pragma unroll
            for (uint32_t d = 0; d < 16; d++) y[d] = fmaf(u[d][2 * e + i], f0, mul(su[set][lane][4 * d + 2 * e + i], f1));
            store8(out + 16 * i, y);
            store8(out + 16 * i + 8, y + 8);
        }
    }
}

} // namespace ik

// grid (8 * leaves, rows / 5, 8, or 16); block 64, 128, or 192
extern "C" __global__ void ik_attn_shared_b5(IK_ARGS) { ik::attend<1, true>(w, tab, a, s, c); }
extern "C" __global__ void ik_attn_shared_b8(IK_ARGS) { ik::attend<2, true>(w, tab, a, s, c); }
extern "C" __global__ void ik_attn_shared_b16(IK_ARGS) { ik::attend<3, true>(w, tab, a, s, c); }
// The leaves after the shared ones. grid (8 * leaves, rows); block 64
extern "C" __global__ void ik_attn_own(IK_ARGS) { ik::attend<1, false>(w, tab, a, s, c); }

// Adds up the leaves of a row and applies the gate and the sink. grid (8, rows); block 96: a warp per query head
extern "C" __global__ void ik_merge(IK_ARGS) {
    using namespace ik;
    __shared__ Partial sp[3][LEAVES];
    const Visit v(c.chunk & 0xFFFFu);
    const uint32_t row = blockIdx.y, k = threadIdx.x / 32, lane = threadIdx.x % 32, qh = 3 * blockIdx.x + k;
    if (row >= ((const InkStep *)s)->n_rows) return;
    const uint32_t pos = rows_of(s)[row].pos, last = pos / LEAF, first = v.full || pos < WINDOW ? 0 : (pos - (WINDOW - 1)) / LEAF;
    const uint32_t n = last - first + 1;
    auto at = [&](uint32_t i) { return ((uint64_t)row * LEAVES + (v.full ? first + i : (first + i) % 8)) * HQ + qh; };
    float m = -FLT_MAX;
    for (uint32_t i = lane; i < n; i += 32) {
        const Partial x = ((const Partial *)(a + A_PM))[at(i)];
        sp[k][i] = x;
        m = fmaxf(m, x.m);
    }
    m = warp_max(m);
    __syncthreads();
    float l = 0;
    float4 y = make_float4(0, 0, 0, 0);
    const float4 *pu = (const float4 *)(a + A_PU);
    for (uint32_t i0 = 0; i0 < n; i0 += 8) {
        float4 x[8];
#pragma unroll
        for (uint32_t i = 0; i < 8; i++) x[i] = i0 + i < n ? pu[at(i0 + i) * 32 + lane] : make_float4(0, 0, 0, 0);
        loads_first();
#pragma unroll
        for (uint32_t i = 0; i < 8; i++) {
            if (i0 + i >= n) break;
            const Partial p = sp[k][i0 + i];
            const float f = p.l > 0 ? expf(p.m - m) : 0.0f;
            l = fmaf(p.l, f, l);
            y.x = fmaf(x[i].x, f, y.x); y.y = fmaf(x[i].y, f, y.y); y.z = fmaf(x[i].z, f, y.z); y.w = fmaf(x[i].w, f, y.w);
        }
    }
    const bf16 *proj = (const bf16 *)(a + A_PROJ) + (uint64_t)row * P_ALL;
    const uint2 gate = *(const uint2 *)(proj + P_GATE + qh * HD + 4 * lane);
    const float open = sigmoid_a(add(add(m, logf(l)), -bf(proj[P_SINK + qh]))), inv = __fdiv_rn(1.0f, l);
    auto out = [&](float x, float g) { return mul(mul(mul(x, inv), sigmoid_a(g)), open); };
    *(uint2 *)((bf16 *)(a + A_ATT) + ((uint64_t)row * HQ + qh) * HD + 4 * lane) =
        make_uint2(pack_bf(out(y.x, bf(gate.x)), out(y.y, bf_hi(gate.x))), pack_bf(out(y.z, bf(gate.y)), out(y.w, bf_hi(gate.y))));
}
