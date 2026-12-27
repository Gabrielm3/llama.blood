// Packs weight matrices for the tensor core products of dense.cu and moe.cu.
//
// A packed matrix is a list of panels of 16 rows. A panel is a list of chunks of 32 bytes per row, 512 bytes
// in all: 16 bytes for each of the 32 threads of a warp, which are its four A registers (see mma.cuh). So a
// warp reads a panel from start to end in full-width loads.
//   BF16 (kind 0): chunks 2i and 2i + 1 cover 64 bytes of a row, and thread t takes bytes 16t to 16t + 15 of
//                  them, so that it can read its inputs with one 16-byte load.
//   codes (kind 1): the natural order of the product, which ties inputs to block scales.
// Block scales stay in row order.
#include "ink.cuh"

// The word of a packed matrix that holds word k of row r.
static __device__ __forceinline__ uint64_t ik_packed_word(uint32_t r, uint32_t k, uint32_t chunks, uint32_t kind) {
    uint32_t chunk, t, hi;
    if (kind == 0) { chunk = k / 16 * 2 + k % 4 / 2; t = k % 16 / 4; hi = k % 2; }
    else { chunk = k / 8; t = k % 4; hi = k % 8 / 4; }
    return ((uint64_t)(r / 16) * chunks + chunk) * 128 + 4 * (4 * (r % 8) + t) + 2 * hi + r % 16 / 8;
}

// grid (any); block 256. Every thread takes every (grid * 256)-th word.
extern "C" __global__ void ik_pack(IK_ARGS) {
    const ik::InkPack p = *(const ik::InkPack *)s;
    const uint32_t words = p.row_bytes / 4, chunks = p.row_bytes / 32;
    const uint32_t *raw = (const uint32_t *)(a + p.raw);
    uint32_t *out = (uint32_t *)(w + p.packed);
    const uint64_t n = (uint64_t)((p.rows + 15) / 16 * 16) * words;
    for (uint64_t i = blockIdx.x * 256ull + threadIdx.x; i < n; i += gridDim.x * 256ull) {
        const uint32_t r = (uint32_t)(i / words), k = (uint32_t)(i % words);
        out[ik_packed_word(r, k, chunks, p.kind)] = r < p.rows ? raw[i] : 0u;
    }
}
// Compares a packed matrix with its rows and adds the number of words that differ to the word after the InkPack.
extern "C" __global__ void ik_pack_check(IK_ARGS) {
    const ik::InkPack p = *(const ik::InkPack *)s;
    const uint32_t words = p.row_bytes / 4, chunks = p.row_bytes / 32;
    const uint32_t *in = (const uint32_t *)(w + p.packed), *raw = (const uint32_t *)(a + p.raw);
    const uint64_t n = (uint64_t)p.rows * words;
    uint32_t bad = 0;
    for (uint64_t i = blockIdx.x * 256ull + threadIdx.x; i < n; i += gridDim.x * 256ull)
        bad += raw[i] != in[ik_packed_word((uint32_t)(i / words), (uint32_t)(i % words), chunks, p.kind)];
    if (bad) atomicAdd((uint32_t *)(s + sizeof(ik::InkPack)), bad);
}

// Writes the layout constants of ink.cuh to the arena, so that the host can compare them with its own.
extern "C" __global__ void ik_layout(IK_ARGS) {
    using namespace ik;
    const uint64_t v[] = {
        W_EMBED, W_EMBED_NORM, W_NORM, W_OUT_QUERY, W_HEAD, W_LAYERS, w_layer(1), w_layer(20), w_layer(21), W_ALL,
        L_PROJ, L_WO, L_GATE, L_GATE_BIAS, L_ATTN_NORM, L_MLP_NORM, L_Q_SCALE, L_R_SCALE, L_REL, L_K_CONV, L_V_CONV,
        L_ATTN_CONV, L_MLP_CONV, L_ATTN_QUERY, L_MLP_QUERY, L_MSG_QUERY, L_CTRL_DOWN, L_CTRL_UP, L_AMAX13, L_DEN13, L_AMAX2,
        L_DEN2, L_W13, l_s13(false), l_w2(false), l_s2(false), l_s13(true), l_w2(true), l_s2(true),
        A_XIN, A_RLOG, A_IDS, A_LOGITS, A_CACHES, S_OUT,
    };
    const uint32_t n = sizeof v / sizeof v[0];
    if (threadIdx.x == 0) *(uint64_t *)a = n;
    if (threadIdx.x < n) ((uint64_t *)a)[1 + threadIdx.x] = v[threadIdx.x];
}
