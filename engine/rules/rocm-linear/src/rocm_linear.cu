// RDNA 3/3.5 HIP GEMV and WMMA GEMM kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

typedef float v8f __attribute__((ext_vector_type(8)));
typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef short bf16x16 __attribute__((ext_vector_type(16)));

TESSERA_FN float wave_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
    return v;
}

TESSERA_FN float f16_to_f32(u16 h) {
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

// Branchless RNE f32 pair to packed bf16.
TESSERA_FN u32 pack2_bf16_fast(float a, float b) {
    u32 ba = __float_as_uint(a);
    u32 bb = __float_as_uint(b);
    ba += 0x7FFFu + ((ba >> 16u) & 1u);
    bb += 0x7FFFu + ((bb >> 16u) & 1u);
    return __builtin_amdgcn_perm(bb, ba, 0x07060302u);
}

TESSERA_FN float apply_gemv_act(float v, u32 mode, float a, float b, const float* other, u32 row) {
    if (mode == 1u) {
        float t = a * v;
        return t / (1.0f + expf(-t));
    }
    if (mode == 2u) return b / (1.0f + expf(-(a * v)));
    if (mode == 3u) return tanhf(a * v);
    if (mode == 4u) return (1.0f / (1.0f + expf(-v))) * other[row];
    if (mode == 5u) return tanhf(v) * other[row];
    return v;
}

TESSERA_FN float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

TESSERA_FN float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

TESSERA_FN float load_bias_1(const u8* p, u32 col, bool bf16) {
    return bf16 ? prim::from_bf16(reinterpret_cast<const u16*>(p)[col])
                : reinterpret_cast<const float*>(p)[col];
}

TESSERA_FN float load_mm_bias(u32 mode, const float* other, const u8* bias_p, u32 col) {
    u32 base = mode & 15u;
    bool bf16 = (mode & 16u) != 0u;
    if (base == 2u || base == 6u || base == 7u) {
        return load_bias_1(reinterpret_cast<const u8*>(other), col, bf16);
    }
    return (base == 8u) ? load_bias_1(bias_p, col, bf16) : 0.0f;
}

TESSERA_FN float mm_act_val(float v, u32 base, float bv, const float* other, u64 idx) {
    if (base == 1u) return v + other[idx];
    if (base == 2u) return v + bv;
    if (base == 3u) return (v / (1.0f + expf(-v))) * other[idx];
    if (base == 4u) return v * other[idx];
    if (base == 5u) return v / (1.0f + expf(-v));
    if (base == 6u) return gelu_tanh(v + bv);
    if (base == 7u) return gelu_exact(v + bv);
    if (base == 8u) return v + bv + other[idx];
    if (base == 9u) return (1.0f / (1.0f + expf(-v))) * other[idx];
    if (base == 10u) return 1.0f / (1.0f + expf(-v));
    if (base == 11u) return tanhf(v) * other[idx];
    if (base == 12u) return tanhf(v);
    return v;
}

TESSERA_FN float apply_mm_act(float v, u32 mode, const float* other, const u8* bias_p, u64 idx,
                              u32 col) {
    return mm_act_val(v, mode & 15u, load_mm_bias(mode, other, bias_p, col), other, idx);
}

TESSERA_FN void unpack8_bf16(uint4 wv, float (&w)[8]) {
    w[0] = __uint_as_float(wv.x << 16u);
    w[1] = __uint_as_float(wv.x & 0xFFFF0000u);
    w[2] = __uint_as_float(wv.y << 16u);
    w[3] = __uint_as_float(wv.y & 0xFFFF0000u);
    w[4] = __uint_as_float(wv.z << 16u);
    w[5] = __uint_as_float(wv.z & 0xFFFF0000u);
    w[6] = __uint_as_float(wv.w << 16u);
    w[7] = __uint_as_float(wv.w & 0xFFFF0000u);
}

TESSERA_FN float fma8(float s, const float (&w)[8], float4 x0, float4 x1) {
    s = fmaf(w[0], x0.x, s);
    s = fmaf(w[1], x0.y, s);
    s = fmaf(w[2], x0.z, s);
    s = fmaf(w[3], x0.w, s);
    s = fmaf(w[4], x1.x, s);
    s = fmaf(w[5], x1.y, s);
    s = fmaf(w[6], x1.z, s);
    return fmaf(w[7], x1.w, s);
}

TESSERA_FN float dot8_bf16(uint4 wv, const float* xp) {
    float wf[8];
    unpack8_bf16(wv, wf);
    return fma8(0.0f, wf, *reinterpret_cast<const float4*>(xp),
                *reinterpret_cast<const float4*>(xp + 4u));
}

TESSERA_FN void store_tile_act(v8f a, const float* other, const u8* bias_p, float* y, u32 rm,
                               u32 col, u32 m, u32 n, u32 mode, u32 half_r) {
    if (col >= n) return;
    u32 base = mode & 15u;
    float bv = load_mm_bias(mode, other, bias_p, col);
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
        u32 row = rm + 2u * e + half_r;
        if (row < m) {
            u64 idx = u64(row) * n + col;
            y[idx] = mm_act_val(a[e], base, bv, other, idx);
        }
    }
}

template <u32 WM, u32 WN, bool SPLIT>
TESSERA_FN void store_wmma_grid(const v8f acc[WM][WN], const float* other, const u8* bias_p,
                                float* y, u32 r0, u32 c0, u32 wm_id, u32 wn_id, u32 m, u32 n,
                                u32 mode, u32 split, u32 lane) {
    u32 half_r = lane >> 4u;
    u32 lane16 = lane & 15u;
    if (SPLIT || mode == 0u) {
        u64 base = SPLIT ? u64(split) * m : 0ull;
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                u32 col = c0 + (wn_id * WN + ni) * 16u + lane16;
                if (col < n) {
                    u32 rm = r0 + (wm_id * WM + mi) * 16u;
#pragma unroll
                    for (u32 e = 0u; e < 8u; e++) {
                        u32 row = rm + 2u * e + half_r;
                        if (row < m) y[(base + row) * n + col] = acc[mi][ni][e];
                    }
                }
            }
        }
        return;
    }
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 col = c0 + (wn_id * WN + ni) * 16u + lane16;
            u32 rm = r0 + (wm_id * WM + mi) * 16u;
            store_tile_act(acc[mi][ni], other, bias_p, y, rm, col, m, n, mode, half_r);
        }
    }
}

// Clamps finite f32 to f16 range and converts.
TESSERA_FN _Float16 to_f16_safe(float x) {
    return static_cast<_Float16>(fminf(fmaxf(x, -65504.0f), 65504.0f));
}

// Loads FP16 activation tile into LDS buffers.
template <u32 BM, u32 NT, bool HI_LO>
TESSERA_FN void load_x_tile(const float* x, _Float16 s_xh[BM][40],
                            _Float16 s_xl[HI_LO ? BM : 1u][40], u32 r0, u32 kb, u32 m, u32 k,
                            u32 tid) {
    typedef _Float16 f16x4 __attribute__((ext_vector_type(4)));
    constexpr u32 RSTEP = NT / 8u;
    u32 tr = tid >> 3u;
    u32 tc = (tid & 7u) << 2u;
#pragma unroll
    for (u32 s = 0u; s < BM / RSTEP; s++) {
        u32 rl = s * RSTEP + tr;
        u32 row = r0 + rl;
        u32 ck = kb + tc;
        float4 v = (row < m && ck < k) ? *reinterpret_cast<const float4*>(x + u64(row) * k + ck)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        _Float16 h0 = to_f16_safe(v.x);
        _Float16 h1 = to_f16_safe(v.y);
        _Float16 h2 = to_f16_safe(v.z);
        _Float16 h3 = to_f16_safe(v.w);
        *reinterpret_cast<f16x4*>(&s_xh[rl][tc]) = (f16x4){h0, h1, h2, h3};
        if constexpr (HI_LO) {
            *reinterpret_cast<f16x4*>(&s_xl[rl][tc]) = (f16x4){
                to_f16_safe(v.x - float(h0)), to_f16_safe(v.y - float(h1)),
                to_f16_safe(v.z - float(h2)), to_f16_safe(v.w - float(h3))};
        }
    }
}

template <u32 BK>
TESSERA_FN u32 bf16_swizzle(u32 idx) {
    return (BK >= 64u) ? ((idx & 7u) << 3u) : (((idx >> 1u) & 3u) << 3u);
}

// Prefetches FP32 activations for one K=BK BF16 WMMA tile.
template <u32 BM, u32 BK, u32 NT>
TESSERA_FN void fetch_x_bf16(const float* x, float4 rx[BM / (NT / (BK / 4u))], u32 r0, u32 kb,
                             u32 m, u32 k, u32 tid) {
    constexpr u32 XTP = BK / 4u;
    constexpr u32 RSTEP = NT / XTP;
    u32 tr = tid / XTP, tc = (tid & (XTP - 1u)) << 2u;
#pragma unroll
    for (u32 s = 0u; s < BM / RSTEP; s++) {
        u32 row = r0 + s * RSTEP + tr, ck = kb + tc;
        rx[s] = (row < m && ck < k) ? *reinterpret_cast<const float4*>(x + u64(row) * k + ck)
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// Converts prefetched activations to BF16 in XOR-swizzled LDS.
template <u32 BM, u32 BK, u32 NT>
TESSERA_FN void store_x_bf16(const float4 rx[BM / (NT / (BK / 4u))], short s_x[BM][BK], u32 tid) {
    constexpr u32 XTP = BK / 4u;
    constexpr u32 RSTEP = NT / XTP;
    u32 tr = tid / XTP, tc = (tid & (XTP - 1u)) << 2u;
#pragma unroll
    for (u32 s = 0u; s < BM / RSTEP; s++) {
        u32 rl = s * RSTEP + tr;
        u32 sw = bf16_swizzle<BK>(rl);
        *reinterpret_cast<uint2*>(&s_x[rl][tc ^ sw]) =
            make_uint2(pack2_bf16_fast(rx[s].x, rx[s].y), pack2_bf16_fast(rx[s].z, rx[s].w));
    }
}

// Prefetches raw BF16 weights for one K=BK tile.
template <u32 BN, u32 BK, u32 NT>
TESSERA_FN void fetch_w_bf16(const u16* w, uint4 rw[BN / (NT / (BK / 8u))], u32 c0, u32 kb, u32 n,
                             u32 k, u32 tid) {
    constexpr u32 WTP = BK / 8u;
    constexpr u32 CSTEP = NT / WTP;
    u32 wr = tid / WTP, wc = (tid & (WTP - 1u)) << 3u;
#pragma unroll
    for (u32 s = 0u; s < BN / CSTEP; s++) {
        u32 col = c0 + s * CSTEP + wr, ck = kb + wc;
        rw[s] = (col < n && ck < k) ? *reinterpret_cast<const uint4*>(w + u64(col) * k + ck)
                                    : make_uint4(0u, 0u, 0u, 0u);
    }
}

// Writes prefetched BF16 weights into XOR-swizzled LDS.
template <u32 BN, u32 BK, u32 NT>
TESSERA_FN void store_w_bf16(const uint4 rw[BN / (NT / (BK / 8u))], short s_w[BN][BK], u32 tid) {
    constexpr u32 WTP = BK / 8u;
    constexpr u32 CSTEP = NT / WTP;
    u32 wr = tid / WTP, wc = (tid & (WTP - 1u)) << 3u;
#pragma unroll
    for (u32 s = 0u; s < BN / CSTEP; s++) {
        u32 cl = s * CSTEP + wr;
        u32 sw = bf16_swizzle<BK>(cl);
        *reinterpret_cast<uint4*>(&s_w[cl][wc ^ sw]) = rw[s];
    }
}

// Loads one 16-element BF16 WMMA fragment from swizzled LDS.
template <u32 BK>
TESSERA_FN bf16x16 load_bf16_frag(const short row_p[BK], u32 sw, u32 kk) {
    uint4 lo = *reinterpret_cast<const uint4*>(&row_p[kk ^ sw]);
    uint4 hi = *reinterpret_cast<const uint4*>(&row_p[(kk + 8u) ^ sw]);
    u32 v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(bf16x16, v);
}

template <u32 WM, u32 WN, u32 BM, u32 BN, u32 BK>
TESSERA_FN void wmma_bf16_k(const short s_x[BM][BK], const short s_w[BN][BK], u32 wm_id, u32 wn_id,
                            u32 lane16, u32 sw, v8f (&acc)[WM][WN]) {
#pragma clang loop unroll(disable)
    for (u32 kk = 0u; kk < BK; kk += 16u) {
        bf16x16 wf[WN];
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 lc = (wn_id * WN + ni) * 16u + lane16;
            wf[ni] = load_bf16_frag<BK>(s_w[lc], sw, kk);
        }
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 lr = (wm_id * WM + mi) * 16u + lane16;
            bf16x16 xh = load_bf16_frag<BK>(s_x[lr], sw, kk);
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(xh, wf[ni], acc[mi][ni]);
            }
        }
    }
}

// Loads INT4_G32, Q4_0, or MXFP8 weights into FP16 LDS.
template <bool IS_MXFP8, u32 BN, u32 NT, bool Q4_0 = false>
TESSERA_FN void load_w_blk(const u8* w, _Float16 s_w[BN][40], float s_sc[IS_MXFP8 ? BN : 1u],
                           const _Float16* lut, u32 c0, u32 g, u32 ng, u32 n, u32 tid) {
    constexpr u32 TPC = NT / BN;
    constexpr u32 ELEMS = 32u / TPC;
    constexpr u32 BLK_BYTES = IS_MXFP8 ? 33u : 18u;
    u32 cl = tid / TPC;
    u32 part = tid % TPC;
    u32 col = c0 + cl;
    _Float16* wd = &s_w[cl][part * ELEMS];
    if (col < n) {
        const u8* bp = w + (u64(col) * ng + g) * BLK_BYTES;
        if constexpr (IS_MXFP8) {
            if (part == 0u) s_sc[cl] = __uint_as_float(u32(bp[0]) << 23u);
            const u8* qp = bp + 1u + part * ELEMS;
#pragma unroll
            for (u32 i = 0u; i < ELEMS; i++) wd[i] = lut[qp[i]];
        } else {
            const u16* b16 = reinterpret_cast<const u16*>(bp);
            _Float16 hsc = __builtin_bit_cast(_Float16, b16[0]);
            const u16* qp = b16 + 1u + part * (ELEMS / 4u);
            u32 base = part * (ELEMS / 2u);
#pragma unroll
            for (u32 q = 0u; q < ELEMS / 4u; q++) {
                u32 w2 = qp[q];
                if constexpr (Q4_0) {
                    s_w[cl][base + q * 2u] = hsc * static_cast<_Float16>(int(w2 & 15u) - 8);
                    s_w[cl][base + q * 2u + 1u] =
                        hsc * static_cast<_Float16>(int((w2 >> 8u) & 15u) - 8);
                    s_w[cl][16u + base + q * 2u] =
                        hsc * static_cast<_Float16>(int((w2 >> 4u) & 15u) - 8);
                    s_w[cl][16u + base + q * 2u + 1u] =
                        hsc * static_cast<_Float16>(int((w2 >> 12u) & 15u) - 8);
                } else {
                    wd[q * 4u] = hsc * static_cast<_Float16>(int(w2 & 15u) - 8);
                    wd[q * 4u + 1u] = hsc * static_cast<_Float16>(int((w2 >> 4u) & 15u) - 8);
                    wd[q * 4u + 2u] = hsc * static_cast<_Float16>(int((w2 >> 8u) & 15u) - 8);
                    wd[q * 4u + 3u] = hsc * static_cast<_Float16>(int((w2 >> 12u) & 15u) - 8);
                }
            }
        }
    } else {
        if constexpr (IS_MXFP8) {
            if (part == 0u) s_sc[cl] = 0.0f;
        }
#pragma unroll
        for (u32 i = 0u; i < ELEMS; i++) wd[i] = static_cast<_Float16>(0.0f);
    }
}

TESSERA_FN void lds_sync() {
    asm volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
}

template <u32 BM, u32 BN, u32 BK, u32 NT, bool SPLIT, bool DBUF>
TESSERA_FN void rocm_mm_bf16_run(const float* x, const u16* w, const float* other,
                                 const u8* bias_p, float* y, u32 m, u32 n, u32 k, u32 mode,
                                 u32 ks) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 bx = blockIdx.x;
    u32 bn = SPLIT ? bx / ks : bx;
    u32 bm = blockIdx.y;
    u32 split = SPLIT ? bx - bn * ks : 0u;
    if constexpr (!SPLIT && BM >= 64u) {
        u32 tm = gridDim.y, tn = gridDim.x;
        if (tm >= 4u && tn >= 4u) {
            constexpr u32 GRP = 3u;
            u32 lin = bm * tn + bn;
            u32 gt = GRP * tm;
            u32 g = lin / gt, rem = lin % gt;
            u32 gw = (g * GRP + GRP <= tn) ? GRP : (tn - g * GRP);
            bm = rem / gw;
            if (g & 1u) bm = (tm - 1u) - bm;
            bn = g * GRP + (rem % gw);
        }
    }
    u32 r0 = bm * BM;
    u32 c0 = bn * BN;
    u32 k_chunks = (k + BK - 1u) / BK;
    u32 step0 = SPLIT ? (split * k_chunks) / ks : 0u;
    u32 step1 = SPLIT ? ((split + 1u) * k_chunks) / ks : k_chunks;

    constexpr u32 WARPS = NT / 32u;
    constexpr u32 WN_W = (BM <= 32u || BN == 128u) ? 4u : 2u;
    constexpr u32 WM_W = WARPS / WN_W;
    constexpr u32 WM = BM / (WM_W * 16u);
    constexpr u32 WN = BN / (WN_W * 16u);
    u32 wm_id = warp / WN_W;
    u32 wn_id = warp % WN_W;

    v8f acc[WM][WN] = {};

    u32 lane16 = lane & 15u;
    u32 sw = bf16_swizzle<BK>(lane16);
    constexpr u32 BUFS = DBUF ? 2u : 1u;
    __shared__ alignas(16) short s_x[BUFS][BM][BK];
    __shared__ alignas(16) short s_w[BUFS][BN][BK];

    if (step0 < step1) {
        float4 rx[BM / (NT / (BK / 4u))];
        uint4 rw[BN / (NT / (BK / 8u))];
        u32 kb0 = step0 * BK;
        fetch_x_bf16<BM, BK, NT>(x, rx, r0, kb0, m, k, tid);
        fetch_w_bf16<BN, BK, NT>(w, rw, c0, kb0, n, k, tid);
        store_x_bf16<BM, BK, NT>(rx, s_x[0], tid);
        store_w_bf16<BN, BK, NT>(rw, s_w[0], tid);
        lds_sync();
        u32 cur = 0u;
        for (u32 st = step0; st < step1; st++) {
            u32 nxt = DBUF ? (cur ^ 1u) : 0u;
            if (st + 1u < step1) {
                u32 kb = (st + 1u) * BK;
                fetch_x_bf16<BM, BK, NT>(x, rx, r0, kb, m, k, tid);
                fetch_w_bf16<BN, BK, NT>(w, rw, c0, kb, n, k, tid);
            }
            wmma_bf16_k<WM, WN, BM, BN, BK>(s_x[cur], s_w[cur], wm_id, wn_id, lane16, sw, acc);
            if (st + 1u < step1) {
                if constexpr (!DBUF) lds_sync();
                store_x_bf16<BM, BK, NT>(rx, s_x[nxt], tid);
                store_w_bf16<BN, BK, NT>(rw, s_w[nxt], tid);
                lds_sync();
            }
            cur = nxt;
        }
    }

    store_wmma_grid<WM, WN, SPLIT>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode, split,
                                   lane);
}

template <u32 WM, u32 WN, u32 BM, u32 BN, bool HI_LO>
TESSERA_FN void wmma_blk_k32(const _Float16 (&s_xh)[BM][40],
                             const _Float16 (&s_xl)[HI_LO ? BM : 1u][40],
                             const _Float16 (&s_w)[BN][40], u32 wm_id, u32 wn_id, u32 lane16,
                             v8f (&dst)[WM][WN]) {
#pragma unroll
    for (u32 kk = 0u; kk < 32u; kk += 16u) {
        f16x16 xh[WM], wf[WN];
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 lr = (wm_id * WM + mi) * 16u + lane16;
            xh[mi] = *reinterpret_cast<const f16x16*>(&s_xh[lr][kk]);
        }
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 lc = (wn_id * WN + ni) * 16u + lane16;
            wf[ni] = *reinterpret_cast<const f16x16*>(&s_w[lc][kk]);
        }
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                dst[mi][ni] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xh[mi], wf[ni], dst[mi][ni]);
            }
        }
        if constexpr (HI_LO) {
            f16x16 xl = *reinterpret_cast<const f16x16*>(&s_xl[lane16][kk]);
            dst[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xl, wf[0], dst[0][0]);
        }
    }
}

template <bool IS_MXFP8, u32 BM, u32 BN, u32 NT, bool SPLIT, bool Q4_0 = false>
TESSERA_FN void rocm_mm_blk_run(const float* x, const u8* w, const float* other, const u8* bias_p,
                                float* y, u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 bx = blockIdx.x;
    u32 bn = SPLIT ? bx / ks : bx;
    u32 split = SPLIT ? bx - bn * ks : 0u;
    u32 r0 = blockIdx.y * BM;
    u32 c0 = bn * BN;
    u32 ng = k >> 5u;
    u32 g0 = SPLIT ? (split * ng) / ks : 0u;
    u32 g1 = SPLIT ? ((split + 1u) * ng) / ks : ng;

    constexpr bool HI_LO = (BM == 16u);
    __shared__ alignas(16) _Float16 s_xh[BM][40];
    __shared__ alignas(16) _Float16 s_xl[HI_LO ? BM : 1u][40];
    __shared__ alignas(16) _Float16 s_w[BN][40];
    __shared__ float s_sc[IS_MXFP8 ? BN : 1u];
    __shared__ _Float16 lut[IS_MXFP8 ? 256u : 1u];

    if constexpr (IS_MXFP8) {
        for (u32 i = tid; i < 256u; i += NT) {
            lut[i] = static_cast<_Float16>(prim::from_e4m3(static_cast<u8>(i)));
        }
        prim::block_sync();
    }

    constexpr u32 WARPS_N = (BM == 16u) ? 4u : (BN == 128u ? 4u : 2u);
    constexpr u32 WARPS_M = (NT / 32u) / WARPS_N;
    constexpr u32 WM = BM / (WARPS_M * 16u);
    constexpr u32 WN = BN / (WARPS_N * 16u);
    u32 wm_id = warp / WARPS_N;
    u32 wn_id = warp % WARPS_N;

    v8f acc[WM][WN] = {};

    u32 lane16 = lane & 15u;
    for (u32 g = g0; g < g1; g++) {
        load_x_tile<BM, NT, HI_LO>(x, s_xh, s_xl, r0, g << 5u, m, k, tid);
        load_w_blk<IS_MXFP8, BN, NT, Q4_0>(w, s_w, s_sc, lut, c0, g, ng, n, tid);
        prim::block_sync();
        if constexpr (!IS_MXFP8) {
            wmma_blk_k32<WM, WN, BM, BN, HI_LO>(s_xh, s_xl, s_w, wm_id, wn_id, lane16, acc);
        } else {
            v8f tmp[WM][WN] = {};
            wmma_blk_k32<WM, WN, BM, BN, HI_LO>(s_xh, s_xl, s_w, wm_id, wn_id, lane16, tmp);
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                float sc = s_sc[(wn_id * WN + ni) * 16u + lane16];
#pragma unroll
                for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
                    for (u32 e = 0u; e < 8u; e++) acc[mi][ni][e] += sc * tmp[mi][ni][e];
                }
            }
        }
        prim::block_sync();
    }

    store_wmma_grid<WM, WN, SPLIT>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode, split,
                                   lane);
}

template <bool Q4_0 = false>
TESSERA_FN float dot_int4_blk(const u8* bp, const float* xp) {
    float sc = f16_to_f32(u16(bp[0]) | (u16(bp[1]) << 8u));
    float part = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        u32 w4 = u32(bp[2u + q * 4u]) | (u32(bp[3u + q * 4u]) << 8u) |
                 (u32(bp[4u + q * 4u]) << 16u) | (u32(bp[5u + q * 4u]) << 24u);
        if constexpr (Q4_0) {
            float4 x0 = *reinterpret_cast<const float4*>(xp + q * 4u);
            float4 x1 = *reinterpret_cast<const float4*>(xp + 16u + q * 4u);
            part += float(int(w4 & 15u) - 8) * x0.x + float(int((w4 >> 8u) & 15u) - 8) * x0.y +
                    float(int((w4 >> 16u) & 15u) - 8) * x0.z +
                    float(int((w4 >> 24u) & 15u) - 8) * x0.w;
            part += float(int((w4 >> 4u) & 15u) - 8) * x1.x +
                    float(int((w4 >> 12u) & 15u) - 8) * x1.y +
                    float(int((w4 >> 20u) & 15u) - 8) * x1.z +
                    float(int((w4 >> 28u) & 15u) - 8) * x1.w;
        } else {
            float4 x0 = *reinterpret_cast<const float4*>(xp + q * 8u);
            float4 x1 = *reinterpret_cast<const float4*>(xp + q * 8u + 4u);
            part += float(int(w4 & 15u) - 8) * x0.x + float(int((w4 >> 4u) & 15u) - 8) * x0.y +
                    float(int((w4 >> 8u) & 15u) - 8) * x0.z +
                    float(int((w4 >> 12u) & 15u) - 8) * x0.w;
            part += float(int((w4 >> 16u) & 15u) - 8) * x1.x +
                    float(int((w4 >> 20u) & 15u) - 8) * x1.y +
                    float(int((w4 >> 24u) & 15u) - 8) * x1.z +
                    float(int((w4 >> 28u) & 15u) - 8) * x1.w;
        }
    }
    return sc * part;
}

TESSERA_FN float dot_mxfp8_blk(const u8* bp, const float* xp, const float* lut) {
    float sc = __uint_as_float(u32(bp[0]) << 23u);
    float part = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 8u; q++) {
        float4 xv = *reinterpret_cast<const float4*>(xp + q * 4u);
        part += lut[bp[1u + q * 4u]] * xv.x;
        part += lut[bp[2u + q * 4u]] * xv.y;
        part += lut[bp[3u + q * 4u]] * xv.z;
        part += lut[bp[4u + q * 4u]] * xv.w;
    }
    return sc * part;
}

template <bool Q4_0 = false>
TESSERA_FN float gemv_int4_row(const float* x, const u8* wr, u32 ng, u32 lane, u32* dst) {
    float sum = 0.0f;
    u32 g = 0u;
    for (; g + 32u <= ng; g += 32u) {
        const u32* src = reinterpret_cast<const u32*>(wr + u64(g) * 18u);
        for (u32 idx = lane; idx < 144u; idx += 32u) dst[idx] = src[idx];
        asm volatile("" ::: "memory");
        const u8* bp = reinterpret_cast<const u8*>(dst) + lane * 18u;
        sum += dot_int4_blk<Q4_0>(bp, x + ((g + lane) << 5u));
    }
    if (g + lane < ng) {
        sum += dot_int4_blk<Q4_0>(wr + u64(g + lane) * 18u, x + ((g + lane) << 5u));
    }
    return wave_sum(sum);
}

TESSERA_FN float gemv_mxfp8_row(const float* x, const u8* wr, u32 ng, u32 lane, u32* dst,
                                const float* lut) {
    float sum = 0.0f;
    u32 g = 0u;
    for (; g + 32u <= ng; g += 32u) {
        const u32* src = reinterpret_cast<const u32*>(wr + u64(g) * 33u);
        for (u32 idx = lane; idx < 264u; idx += 32u) dst[idx] = src[idx];
        asm volatile("" ::: "memory");
        const u8* bp = reinterpret_cast<const u8*>(dst) + lane * 33u;
        sum += dot_mxfp8_blk(bp, x + ((g + lane) << 5u), lut);
    }
    if (g + lane < ng) {
        sum += dot_mxfp8_blk(wr + u64(g + lane) * 33u, x + ((g + lane) << 5u), lut);
    }
    return wave_sum(sum);
}

template <u32 NT>
TESSERA_FN void gemv_bf16_narrow_run(const float* x, const u16* w, const float* other, float* y,
                                     u32 n, u32 k, u32 mode, float a, float b) {
    constexpr u32 NW = NT / 32u;
    u32 row = blockIdx.x;
    if (row >= n) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    const u16* wr = w + u64(row) * k;
    float sum = 0.0f;
    for (u32 kk = tid * 8u; kk < k; kk += NT * 8u) {
        uint4 wv = *reinterpret_cast<const uint4*>(wr + kk);
        sum += dot8_bf16(wv, x + kk);
    }
    sum = wave_sum(sum);
    __shared__ float partial[NW];
    if (lane == 0u) partial[warp] = sum;
    prim::block_sync();
    if (tid == 0u) {
        float total = 0.0f;
#pragma unroll
        for (u32 i = 0u; i < NW; i++) total += partial[i];
        y[row] = apply_gemv_act(total, mode, a, b, other, row);
    }
}

template <u32 M_TILE, u32 RN, bool SPLIT>
TESSERA_FN void rocm_mm_bf16_mv_run(const float* x, const u16* w, const float* other,
                                    const u8* bias_p, float* y, u32 m, u32 n, u32 k, u32 mode,
                                    u32 ks) {
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u, bx = blockIdx.x;
    u32 bn0 = SPLIT ? bx / ks : bx, split = SPLIT ? bx - bn0 * ks : 0u;
    u32 bn_step = SPLIT ? (gridDim.x / ks) : gridDim.x;
    u32 k8 = k >> 3u;
    u32 s0 = SPLIT ? (split * k8) / ks : 0u, s1 = SPLIT ? ((split + 1u) * k8) / ks : k8;
    for (u32 bn = bn0; bn * (2u * RN) < n; bn += bn_step) {
        u32 c0 = bn * (2u * RN) + warp * RN;
        if (c0 >= n) return;
        u32 cnt = (n - c0 > RN) ? RN : (n - c0);
        float acc[M_TILE][RN] = {};
        for (u32 idx = s0 + lane; idx < s1; idx += 32u) {
            u32 kk = idx << 3u;
            float4 x0[M_TILE], x1[M_TILE];
#pragma unroll
            for (u32 mi = 0u; mi < M_TILE; mi++) {
                const float* xp = x + u64(mi) * k + kk;
                x0[mi] = *reinterpret_cast<const float4*>(xp);
                x1[mi] = *reinterpret_cast<const float4*>(xp + 4u);
            }
            uint4 wv[RN];
#pragma unroll
            for (u32 r = 0u; r < RN; r++) {
                if (r < cnt) wv[r] = *reinterpret_cast<const uint4*>(w + u64(c0 + r) * k + kk);
            }
#pragma unroll
            for (u32 r = 0u; r < RN; r++) {
                if (r < cnt) {
                    float wf[8];
                    unpack8_bf16(wv[r], wf);
#pragma unroll
                    for (u32 mi = 0u; mi < M_TILE; mi++) {
                        acc[mi][r] = fma8(acc[mi][r], wf, x0[mi], x1[mi]);
                    }
                }
            }
        }
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            if (r >= cnt) continue;
            u32 col = c0 + r;
            float bv =
                (!SPLIT && lane == 0u && mode != 0u) ? load_mm_bias(mode, other, bias_p, col) : 0.0f;
#pragma unroll
            for (u32 mi = 0u; mi < M_TILE; mi++) {
                if (mi >= m) continue;
                float v = wave_sum(acc[mi][r]);
                if (lane != 0u) continue;
                u64 idx = u64(mi) * n + col;
                if constexpr (SPLIT) {
                    y[(u64(split) * m + mi) * n + col] = v;
                } else {
                    y[idx] = (mode == 0u) ? v : mm_act_val(v, mode & 15u, bv, other, idx);
                }
            }
        }
    }
}

template <u32 RN>
TESSERA_FN void gemv_bf16_run(const float* x, const u16* w, const float* other, float* y, u32 n,
                              u32 k, u32 mode, float a, float b) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    constexpr u32 WG_ROWS = 2u * RN;
    for (u32 r0 = blockIdx.x * WG_ROWS + warp * RN; r0 < n; r0 += gridDim.x * WG_ROWS) {
        u32 cnt = (n - r0 > RN) ? RN : (n - r0);
        float s[RN] = {};
        if constexpr (RN == 1u) {
            const u16* wr = w + u64(r0) * k;
            u32 kk = lane * 8u;
            for (; kk + 256u < k; kk += 512u) {
                uint4 w0 = *reinterpret_cast<const uint4*>(wr + kk);
                uint4 w1 = *reinterpret_cast<const uint4*>(wr + kk + 256u);
                s[0] += dot8_bf16(w0, x + kk) + dot8_bf16(w1, x + kk + 256u);
            }
            if (kk < k) {
                uint4 w0 = *reinterpret_cast<const uint4*>(wr + kk);
                s[0] += dot8_bf16(w0, x + kk);
            }
        } else {
            for (u32 kk = lane * 8u; kk < k; kk += 256u) {
                const float* xp = x + kk;
                float4 x0 = *reinterpret_cast<const float4*>(xp);
                float4 x1 = *reinterpret_cast<const float4*>(xp + 4u);
                uint4 wv[RN];
#pragma unroll
                for (u32 r = 0u; r < RN; r++) {
                    if (r < cnt) wv[r] = *reinterpret_cast<const uint4*>(w + u64(r0 + r) * k + kk);
                }
#pragma unroll
                for (u32 r = 0u; r < RN; r++) {
                    if (r < cnt) {
                        float wf[8];
                        unpack8_bf16(wv[r], wf);
                        s[r] = fma8(s[r], wf, x0, x1);
                    }
                }
            }
        }
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            float v = wave_sum(s[r]);
            if (lane == 0u && r < cnt) y[r0 + r] = apply_gemv_act(v, mode, a, b, other, r0 + r);
        }
    }
}

// 4-warp cooperative BF16 GEMV (2 rows/block, 2x K-unroll).
TESSERA_FN void gemv_bf16_coop_run(const float* x, const u16* w, const float* other, float* y,
                                   u32 n, u32 k, u32 mode, float a, float b) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = warp >> 2u, w_in = warp & 3u, row = blockIdx.x * 2u + g;
    __shared__ float sm[2][4];
    if (row < n) {
        const u16* wr = w + u64(row) * k;
        float s0 = 0.0f, s1 = 0.0f;
        u32 kk = (w_in * 32u + lane) * 8u;
        for (; kk + 1024u < k; kk += 2048u) {
            s0 += dot8_bf16(*reinterpret_cast<const uint4*>(wr + kk), x + kk);
            s1 += dot8_bf16(*reinterpret_cast<const uint4*>(wr + kk + 1024u), x + kk + 1024u);
        }
        if (kk < k) s0 += dot8_bf16(*reinterpret_cast<const uint4*>(wr + kk), x + kk);
        float v = wave_sum(s0 + s1);
        if (lane == 0u) sm[g][w_in] = v;
    }
    prim::block_sync();
    if (row < n && w_in == 0u && lane == 0u) {
        float tot = sm[g][0] + sm[g][1] + sm[g][2] + sm[g][3];
        y[row] = apply_gemv_act(tot, mode, a, b, other, row);
    }
}

}  // namespace

#define ROCM_GEMV_BF16_DEF(NAME, RN)                                                      \
    extern "C" __global__ __launch_bounds__(64) void NAME(                                \
        const float* x, const u16* w, const float* other, float* y, u32 n, u32 k,         \
        u32 mode, float a, float b) {                                                     \
        gemv_bf16_run<RN>(x, w, other, y, n, k, mode, a, b);                              \
    }

ROCM_GEMV_BF16_DEF(rocm_gemv_bf16, 4u)
ROCM_GEMV_BF16_DEF(rocm_gemv_bf16_r2, 1u)
#undef ROCM_GEMV_BF16_DEF

extern "C" __global__ __launch_bounds__(256) void rocm_gemv_bf16_r4(
    const float* x, const u16* w, const float* other, float* y, u32 n, u32 k, u32 mode, float a,
    float b) {
    gemv_bf16_coop_run(x, w, other, y, n, k, mode, a, b);
}

extern "C" __global__ __launch_bounds__(256) void rocm_gemv_bf16_narrow(
    const float* x, const u16* w, const float* other, float* y, u32 n, u32 k, u32 mode, float a,
    float b) {
    gemv_bf16_narrow_run<256u>(x, w, other, y, n, k, mode, a, b);
}

extern "C" __global__ __launch_bounds__(128) void rocm_gemv_bf16_narrow4(
    const float* x, const u16* w, const float* other, float* y, u32 n, u32 k, u32 mode, float a,
    float b) {
    gemv_bf16_narrow_run<128u>(x, w, other, y, n, k, mode, a, b);
}

extern "C" __global__ __launch_bounds__(64) void rocm_gemv_int4(
    const float* x, const u8* w, const float* other, float* y, u32 n, u32 k, u32 mode, float a,
    float b) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 base = blockIdx.x * 16u + warp * 8u;
    u32 ng = k >> 5u;
    __shared__ alignas(16) u32 sb[2][144];
    for (u32 off = 0u; off < 8u; off++) {
        u32 row = base + off;
        if (row >= n) return;
        float s = gemv_int4_row(x, w + u64(row) * ng * 18u, ng, lane, sb[warp]);
        if (lane == 0u) y[row] = apply_gemv_act(s, mode, a, b, other, row);
    }
}

extern "C" __global__ __launch_bounds__(64) void rocm_gemv_mxfp8(
    const float* x, const u8* w, float* y, u32 n, u32 k) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 base = blockIdx.x * 16u + warp * 8u;
    u32 ng = k >> 5u;
    __shared__ alignas(16) u32 sb[2][264];
    __shared__ float lut[256];
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        lut[i * 64u + tid] = prim::from_e4m3(static_cast<u8>(i * 64u + tid));
    }
    prim::block_sync();
    for (u32 off = 0u; off < 8u; off++) {
        u32 row = base + off;
        if (row >= n) return;
        float s = gemv_mxfp8_row(x, w + u64(row) * ng * 33u, ng, lane, sb[warp], lut);
        if (lane == 0u) y[row] = s;
    }
}

#define ROCM_MM_BF16_MV_PAIR(NAME, SK_NAME, MT, RN)                                          \
    extern "C" __global__ __launch_bounds__(64) void NAME(                                   \
        const float* x, const u16* w, const float* other, const u8* bias_p, float* y, u32 m, \
        u32 n, u32 k, u32 mode, u32 ks) {                                                    \
        rocm_mm_bf16_mv_run<MT, RN, false>(x, w, other, bias_p, y, m, n, k, mode, ks);       \
    }                                                                                        \
    extern "C" __global__ __launch_bounds__(64) void SK_NAME(                                \
        const float* x, const u16* w, const float* other, const u8* bias_p, float* y, u32 m, \
        u32 n, u32 k, u32 mode, u32 ks) {                                                    \
        rocm_mm_bf16_mv_run<MT, RN, true>(x, w, other, bias_p, y, m, n, k, mode, ks);        \
    }

ROCM_MM_BF16_MV_PAIR(rocm_mm_bf16_mv2, rocm_mm_bf16_mv2_sk, 2u, 2u)
ROCM_MM_BF16_MV_PAIR(rocm_mm_bf16_mv3, rocm_mm_bf16_mv3_sk, 3u, 2u)
ROCM_MM_BF16_MV_PAIR(rocm_mm_bf16_mv4, rocm_mm_bf16_mv4_sk, 4u, 2u)
#undef ROCM_MM_BF16_MV_PAIR

#define ROCM_MM_BF16_DEF(NAME, BM, BN, BK, NT, SPLIT, DBUF, MINW)                             \
    extern "C" __global__ __launch_bounds__(NT)                                               \
        __attribute__((amdgpu_waves_per_eu(MINW, 16))) void NAME(                             \
            const float* x, const u16* w, const float* other, const u8* bias_p, float* y,     \
            u32 m, u32 n, u32 k, u32 mode, u32 ks) {                                          \
        rocm_mm_bf16_run<BM, BN, BK, NT, SPLIT, DBUF>(x, w, other, bias_p, y, m, n, k, mode,  \
                                                      ks);                                    \
    }

ROCM_MM_BF16_DEF(rocm_mm_bf16_r16, 16u, 64u, 128u, 128u, false, false, 3)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r16_sk, 16u, 64u, 128u, 128u, true, false, 3)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r32, 32u, 64u, 128u, 128u, false, false, 2)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r32_sk, 32u, 64u, 128u, 128u, true, false, 2)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64, 64u, 64u, 64u, 128u, false, false, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64_sk, 64u, 64u, 64u, 128u, true, false, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64x128, 64u, 128u, 64u, 256u, false, false, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64x128_sk, 64u, 128u, 64u, 256u, true, false, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r128, 128u, 128u, 64u, 256u, false, false, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r128_sk, 128u, 128u, 64u, 256u, true, false, 4)
#undef ROCM_MM_BF16_DEF

#define ROCM_MM_BLK_DEF(NAME, MX8, BM, BN, NT, SPLIT, Q4_0)                               \
    extern "C" __global__ __launch_bounds__(NT) void NAME(                                \
        const float* x, const u8* w, const float* other, const u8* bias_p, float* y,      \
        u32 m, u32 n, u32 k, u32 mode, u32 ks) {                                          \
        rocm_mm_blk_run<MX8, BM, BN, NT, SPLIT, Q4_0>(x, w, other, bias_p, y, m, n, k,    \
                                                      mode, ks);                          \
    }

ROCM_MM_BLK_DEF(rocm_mm_int4_r64, false, 64u, 64u, 128u, false, false)
ROCM_MM_BLK_DEF(rocm_mm_int4_r64_sk, false, 64u, 64u, 128u, true, false)
ROCM_MM_BLK_DEF(rocm_mm_int4_r128, false, 128u, 128u, 256u, false, false)
ROCM_MM_BLK_DEF(rocm_mm_int4_r128_sk, false, 128u, 128u, 256u, true, false)
ROCM_MM_BLK_DEF(rocm_mm_q4_0_r64, false, 64u, 64u, 128u, false, true)
ROCM_MM_BLK_DEF(rocm_mm_q4_0_r64_sk, false, 64u, 64u, 128u, true, true)
ROCM_MM_BLK_DEF(rocm_mm_q4_0_r128, false, 128u, 128u, 256u, false, true)
ROCM_MM_BLK_DEF(rocm_mm_q4_0_r128_sk, false, 128u, 128u, 256u, true, true)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r16, true, 16u, 64u, 128u, false, false)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r16_sk, true, 16u, 64u, 128u, true, false)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r64, true, 64u, 64u, 128u, false, false)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r64_sk, true, 64u, 64u, 128u, true, false)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r128, true, 128u, 64u, 256u, false, false)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r128_sk, true, 128u, 64u, 256u, true, false)
#undef ROCM_MM_BLK_DEF

extern "C" __global__ __launch_bounds__(256) void rocm_mm_reduce(
    const float* part, const float* other, const u8* bias_p, float* y, u32 m, u32 n, u32 ks,
    u32 mode) {
    u64 idx = u64(blockIdx.x) * 256u + threadIdx.x;
    u64 total = u64(m) * n;
    if (idx >= total) return;
    float sum = 0.0f;
    for (u32 s = 0u; s < ks; s++) sum += part[u64(s) * total + idx];
    u32 col = static_cast<u32>(idx % n);
    y[idx] = apply_mm_act(sum, mode, other, bias_p, idx, col);
}

#endif
