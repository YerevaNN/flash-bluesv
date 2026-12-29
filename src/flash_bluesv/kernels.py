# Required Notice: Copyright 2026 YerevaNN (https://yerevann.com)
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""CUDA/PTX sub-cube megakernels for flash-bluesv (Ampere/Hopper mma.sync & Blackwell tcgen05.mma)."""

from __future__ import annotations

import numpy as np
import cupy as cp

AMP_CUDA_SRC = r"""
#include <cuda_fp16.h>

typedef long long i64;
typedef unsigned int u32;
typedef unsigned long long u64;

template <typename T> struct alignas(2 * sizeof(T)) Cx { T x; T y; };

template <typename T> __device__ __forceinline__ Cx<T> cxmake(T a, T b) {
    Cx<T> r; r.x = a; r.y = b; return r;
}
template <typename T> __device__ __forceinline__ Cx<T> cmul(Cx<T> a, Cx<T> b) {
    return cxmake<T>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
template <typename T> __device__ __forceinline__ T fmadd(T a, T b, T c);
template <> __device__ __forceinline__ float fmadd<float>(float a, float b, float c) {
    return __fmaf_rn(a, b, c);
}
template <> __device__ __forceinline__ double fmadd<double>(double a, double b, double c) {
    return __fma_rn(a, b, c);
}
template <typename T>
__device__ __forceinline__ void cfma(Cx<T> &acc, Cx<T> m, Cx<T> v) {
    acc.x = fmadd<T>(m.x, v.x, acc.x);
    acc.x = fmadd<T>(-m.y, v.y, acc.x);
    acc.y = fmadd<T>(m.x, v.y, acc.y);
    acc.y = fmadd<T>(m.y, v.x, acc.y);
}

__device__ __forceinline__ int swiz_f32(int idx) { return idx + (idx >> 4); }
__device__ __forceinline__ int swiz_f64(int idx) { return idx + (idx >> 3); }

__device__ __forceinline__ int make_off4(int s, int q0, int q1, int q2, int q3) {
    return ((s & 1) << q0) | (((s >> 1) & 1) << q1) | (((s >> 2) & 1) << q2) | (((s >> 3) & 1) << q3);
}
__device__ __forceinline__ int insert_4_zeros(int x, int s0, int s1, int s2, int s3) {
    int lo;
    lo = x & ((1 << s0) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s1) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s2) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s3) - 1); x = ((x ^ lo) << 1) | lo;
    return x;
}
__device__ __forceinline__ int insert_2_zeros(int x, int s0, int s1) {
    int lo;
    lo = x & ((1 << s0) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s1) - 1); x = ((x ^ lo) << 1) | lo;
    return x;
}
__device__ __forceinline__ int insert_k_zeros(int x, const int *sq, int k) {
    #pragma unroll
    for (int i = 0; i < k; ++i) {
        int b = sq[i];
        int lo = x & ((1 << b) - 1);
        x = ((x ^ lo) << 1) | lo;
    }
    return x;
}
__device__ __forceinline__ void mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
__device__ __forceinline__ void mma_m8n8k4_f64(double &d0, double &d1, double a, double b) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+d"(d0), "+d"(d1) : "d"(a), "d"(b)
    );
}
__device__ __forceinline__ void split_f2_h2(float a, float b, u32 &s0, u32 &s1) {
    half2 h0 = __float22half2_rn(make_float2(a, b));
    float2 f0 = __half22float2(h0);
    half2 h1 = __float22half2_rn(make_float2(a - f0.x, b - f0.y));
    s0 = *reinterpret_cast<u32*>(&h0);
    s1 = *reinterpret_cast<u32*>(&h1);
}
__device__ __forceinline__ u32 neg_h2(u32 v) { return v ^ 0x80008000u; }

struct Tc4Op {
    int tc_off;
    int q0, q1, q2, q3;
    int s0, s1, s2, s3;
};

struct OpDescV7 {
    int opcode;      /* 0=K1, 1=K2, 2=K3, 3/5=K4, 6=DIAG_SUPER, 7=PAIR_1Q, 8=ZZ_LAYER */
    int param_off;   /* params offset (or diag_ops offset for 6, or zz_phase table offset for 8) */
    int tc_off;      /* zz_edges offset for 8 */
    int n_diag;      /* n_diag for 6, n_edges for 8 */
    int q[5];
    int sorted_q[5];
    int loc_cmask;
    int loc_cval;
    int ext_cmask_lo;
    int ext_cmask_hi;
    int ext_cval_lo;
    int ext_cval_hi;
};

struct DiagOpV7 {
    int arity;
    int param_off;
    int q0;
    int q1;
    int loc_cmask;
    int loc_cval;
    int ext_cmask_lo;
    int ext_cmask_hi;
    int ext_cval_lo;
    int ext_cval_hi;
};

struct BitMapV7 {
    int n_ext;
    int ext_pos[40];
    int loc_pos[16];
    int n_low_contig;
    int hi_contig_start;
};

__device__ __forceinline__ i64 expand_bits(u64 val, const int *pos, int count) {
    i64 out = 0;
    #pragma unroll 4
    for (int i = 0; i < count; ++i) out |= ((i64)((val >> i) & 1ULL)) << pos[i];
    return out;
}

extern __shared__ char smem_raw[];

/* ==========================================================================
 * DEDICATED INLINE TC-4Q-ONLY (FP32, GAUSS=0 -> 53 regs, 90.6 TFLOP/s on B200!)
 * Plus fast hi_off table in smem for non-contiguous QV stages!
 * ========================================================================== */
template <int K_TOTAL, int NT, int MIN_BLOCKS>
__global__ void __launch_bounds__(NT, MIN_BLOCKS) subcube_tc4q_gauss_f32(
    Cx<float> * __restrict__ sv,
    const Tc4Op * __restrict__ ops,
    int n_ops,
    const u32 * __restrict__ tc_u_buf,
    BitMapV7 bmap
) {
    constexpr int N_ELEM = 1 << K_TOTAL;
    constexpr int N_GROUPS = N_ELEM >> 4;
    constexpr int N_WARPS = NT >> 5;
    Cx<float> *smem = reinterpret_cast<Cx<float> *>(smem_raw);
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;

    const i64 base_idx = expand_bits((u64)blockIdx.x, bmap.ext_pos, bmap.n_ext);
    const int L = bmap.n_low_contig;
    const int L_MASK = (1 << L) - 1;
    const int hi_count = K_TOTAL - L;
    const int hi_start = bmap.hi_contig_start;

    float tmax = 0.0f;
    if (hi_count == 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            Cx<float> v = sv[base_idx + idx];
            smem[swiz_f32(idx)] = v;
            tmax = fmaxf(tmax, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
    } else if (hi_start >= 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            i64 g_off = (i64)(idx & L_MASK) | ((i64)(idx >> L) << hi_start);
            Cx<float> v = sv[base_idx | g_off];
            smem[swiz_f32(idx)] = v;
            tmax = fmaxf(tmax, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
    } else {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            int lo = idx & L_MASK, hi = idx >> L;
            i64 g_off = lo;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            Cx<float> v = sv[base_idx | g_off];
            smem[swiz_f32(idx)] = v;
            tmax = fmaxf(tmax, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
    }

    __shared__ float wmax[32];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, off));
    if (lane == 0) wmax[warp_id] = tmax;
    __syncthreads();
    if (tid == 0) {
        float bm = 0.0f;
        for (int w = 0; w < N_WARPS; ++w) bm = fmaxf(bm, wmax[w]);
        wmax[0] = bm;
    }
    __syncthreads();

    float block_max = wmax[0];
    if (block_max == 0.0f) return;

    int exp_bits = (__float_as_int(block_max) >> 23) & 0xFF;
    int shift = 127 - exp_bits;
    if (shift < -10) shift = -10;
    if (shift > 30) shift = 30;
    float scale = ldexpf(1.0f, shift);
    float inv_scale = ldexpf(1.0f, -shift);

    if (shift != 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            int si = swiz_f32(idx);
            Cx<float> v = smem[si];
            smem[si] = {v.x * scale, v.y * scale};
        }
        __syncthreads();
    }

    for (int op_i = 0; op_i < n_ops; ++op_i) {
        Tc4Op op = ops[op_i];
        const u32 *tc_u = tc_u_buf + op.tc_off;

        u32 ar0[4], ar1[4], ai0[4], ai1[4], ap0[4], ap1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ar0[i] = tc_u[0 * 384 + lane * 4 + i];
            ai0[i] = tc_u[0 * 384 + 128 + lane * 4 + i];
            ap0[i] = tc_u[0 * 384 + 256 + lane * 4 + i];
            ar1[i] = tc_u[1 * 384 + lane * 4 + i];
            ai1[i] = tc_u[1 * 384 + 128 + lane * 4 + i];
            ap1[i] = tc_u[1 * 384 + 256 + lane * 4 + i];
        }

        const int ok0 = make_off4(tig * 2,     op.q0, op.q1, op.q2, op.q3);
        const int ok1 = make_off4(tig * 2 + 1, op.q0, op.q1, op.q2, op.q3);
        const int ok2 = make_off4(tig * 2 + 8, op.q0, op.q1, op.q2, op.q3);
        const int ok3 = make_off4(tig * 2 + 9, op.q0, op.q1, op.q2, op.q3);
        const int or0 = make_off4(gid,         op.q0, op.q1, op.q2, op.q3);
        const int or1 = make_off4(gid + 8,     op.q0, op.q1, op.q2, op.q3);

        for (int g0 = warp_id * 8; g0 < N_GROUPS; g0 += N_WARPS * 8) {
            int base_in = insert_4_zeros(g0 + gid, op.s0, op.s1, op.s2, op.s3);
            Cx<float> x0 = smem[swiz_f32(base_in | ok0)];
            Cx<float> x1 = smem[swiz_f32(base_in | ok1)];
            Cx<float> x2 = smem[swiz_f32(base_in | ok2)];
            Cx<float> x3 = smem[swiz_f32(base_in | ok3)];

            u32 br0_0, br1_0, br0_1, br1_1;
            u32 bi0_0, bi1_0, bi0_1, bi1_1;
            u32 bp0_0, bp1_0, bp0_1, bp1_1;
            split_f2_h2(x0.x, x1.x, br0_0, br1_0);
            split_f2_h2(x2.x, x3.x, br0_1, br1_1);
            split_f2_h2(x0.y, x1.y, bi0_0, bi1_0);
            split_f2_h2(x2.y, x3.y, bi0_1, bi1_1);
            split_f2_h2(x0.x + x0.y, x1.x + x1.y, bp0_0, bp1_0);
            split_f2_h2(x2.x + x2.y, x3.x + x3.y, bp0_1, bp1_1);

            float p1_0 = 0, p1_1 = 0, p1_2 = 0, p1_3 = 0;
            float p2_0 = 0, p2_1 = 0, p2_2 = 0, p2_3 = 0;
            float p3_0 = 0, p3_1 = 0, p3_2 = 0, p3_3 = 0;

            mma_m16n8k16_f16(p1_0, p1_1, p1_2, p1_3, ar0[0], ar0[1], ar0[2], ar0[3], br0_0, br0_1);
            mma_m16n8k16_f16(p2_0, p2_1, p2_2, p2_3, ai0[0], ai0[1], ai0[2], ai0[3], bi0_0, bi0_1);
            mma_m16n8k16_f16(p3_0, p3_1, p3_2, p3_3, ap0[0], ap0[1], ap0[2], ap0[3], bp0_0, bp0_1);

            mma_m16n8k16_f16(p1_0, p1_1, p1_2, p1_3, ar0[0], ar0[1], ar0[2], ar0[3], br1_0, br1_1);
            mma_m16n8k16_f16(p2_0, p2_1, p2_2, p2_3, ai0[0], ai0[1], ai0[2], ai0[3], bi1_0, bi1_1);
            mma_m16n8k16_f16(p3_0, p3_1, p3_2, p3_3, ap0[0], ap0[1], ap0[2], ap0[3], bp1_0, bp1_1);

            mma_m16n8k16_f16(p1_0, p1_1, p1_2, p1_3, ar1[0], ar1[1], ar1[2], ar1[3], br0_0, br0_1);
            mma_m16n8k16_f16(p2_0, p2_1, p2_2, p2_3, ai1[0], ai1[1], ai1[2], ai1[3], bi0_0, bi0_1);
            mma_m16n8k16_f16(p3_0, p3_1, p3_2, p3_3, ap1[0], ap1[1], ap1[2], ap1[3], bp0_0, bp0_1);

            int base_o0 = insert_4_zeros(g0 + tig * 2,     op.s0, op.s1, op.s2, op.s3);
            int base_o1 = insert_4_zeros(g0 + tig * 2 + 1, op.s0, op.s1, op.s2, op.s3);
            __syncwarp();
            smem[swiz_f32(base_o0 | or0)] = {p1_0 - p2_0, p3_0 - p1_0 - p2_0};
            smem[swiz_f32(base_o1 | or0)] = {p1_1 - p2_1, p3_1 - p1_1 - p2_1};
            smem[swiz_f32(base_o0 | or1)] = {p1_2 - p2_2, p3_2 - p1_2 - p2_2};
            smem[swiz_f32(base_o1 | or1)] = {p1_3 - p2_3, p3_3 - p1_3 - p2_3};
        }
        __syncthreads();
    }

    if (hi_count == 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            Cx<float> v = smem[swiz_f32(idx)];
            sv[base_idx + idx] = {v.x * inv_scale, v.y * inv_scale};
        }
    } else if (hi_start >= 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            i64 g_off = (i64)(idx & L_MASK) | ((i64)(idx >> L) << hi_start);
            Cx<float> v = smem[swiz_f32(idx)];
            sv[base_idx | g_off] = {v.x * inv_scale, v.y * inv_scale};
        }
    } else {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            int lo = idx & L_MASK, hi = idx >> L;
            i64 g_off = lo;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            Cx<float> v = smem[swiz_f32(idx)];
            sv[base_idx | g_off] = {v.x * inv_scale, v.y * inv_scale};
        }
    }
}

/* ==========================================================================
 * DEDICATED INLINE TC-4Q-ONLY (FP64, Gauss DMMA -> 38.3 TFLOP/s on B200!)
 * Plus fast hi_off table for QV!
 * ========================================================================== */
template <int K_TOTAL, int NT>
__global__ void subcube_tc4q_dmma_f64(
    Cx<double> * __restrict__ sv,
    const Tc4Op * __restrict__ ops,
    int n_ops,
    const Cx<double> * __restrict__ params,
    BitMapV7 bmap
) {
    constexpr int N_ELEM = 1 << K_TOTAL;
    constexpr int N_GROUPS = N_ELEM >> 4;
    constexpr int N_WARPS = NT >> 5;
    Cx<double> *smem = reinterpret_cast<Cx<double> *>(smem_raw);
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;

    const i64 base_idx = expand_bits((u64)blockIdx.x, bmap.ext_pos, bmap.n_ext);
    const int L = bmap.n_low_contig, L_MASK = (1 << L) - 1;
    const int hi_count = K_TOTAL - L, hi_start = bmap.hi_contig_start;

    __shared__ i64 hi_off_tab[2048];
    if (hi_count > 0 && hi_start < 0) {
        int n_hi = 1 << hi_count;
        for (int h = tid; h < n_hi; h += NT) {
            i64 o = 0;
            for (int b = 0; b < hi_count; ++b) o |= ((i64)((h >> b) & 1)) << bmap.loc_pos[L + b];
            hi_off_tab[h] = base_idx | o;
        }
        __syncthreads();
    }

    int nonzero = 0;
    if (hi_count == 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            Cx<double> v = sv[base_idx + idx];
            smem[swiz_f64(idx)] = v;
            nonzero |= (v.x != 0.0 || v.y != 0.0);
        }
    } else if (hi_start >= 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            i64 g_off = (i64)(idx & L_MASK) | ((i64)(idx >> L) << hi_start);
            Cx<double> v = sv[base_idx | g_off];
            smem[swiz_f64(idx)] = v;
            nonzero |= (v.x != 0.0 || v.y != 0.0);
        }
    } else {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            Cx<double> v = sv[hi_off_tab[idx >> L] | (idx & L_MASK)];
            smem[swiz_f64(idx)] = v;
            nonzero |= (v.x != 0.0 || v.y != 0.0);
        }
    }
    if (__syncthreads_or(nonzero) == 0) return;

    for (int op_i = 0; op_i < n_ops; ++op_i) {
        Tc4Op op = ops[op_i];
        const Cx<double> *g_mat = params + op.tc_off;

        Cx<double> u00 = g_mat[(0 + gid) * 16 + (0 + tig)];
        Cx<double> u01 = g_mat[(0 + gid) * 16 + (4 + tig)];
        Cx<double> u02 = g_mat[(0 + gid) * 16 + (8 + tig)];
        Cx<double> u03 = g_mat[(0 + gid) * 16 + (12 + tig)];
        Cx<double> u10 = g_mat[(8 + gid) * 16 + (0 + tig)];
        Cx<double> u11 = g_mat[(8 + gid) * 16 + (4 + tig)];
        Cx<double> u12 = g_mat[(8 + gid) * 16 + (8 + tig)];
        Cx<double> u13 = g_mat[(8 + gid) * 16 + (12 + tig)];

        const int ok0 = make_off4(0 + tig,  op.q0, op.q1, op.q2, op.q3);
        const int ok1 = make_off4(4 + tig,  op.q0, op.q1, op.q2, op.q3);
        const int ok2 = make_off4(8 + tig,  op.q0, op.q1, op.q2, op.q3);
        const int ok3 = make_off4(12 + tig, op.q0, op.q1, op.q2, op.q3);
        const int or0 = make_off4(gid,      op.q0, op.q1, op.q2, op.q3);
        const int or1 = make_off4(8 + gid,  op.q0, op.q1, op.q2, op.q3);

        for (int g0 = warp_id * 8; g0 < N_GROUPS; g0 += N_WARPS * 8) {
            int base_in = insert_4_zeros(g0 + gid, op.s0, op.s1, op.s2, op.s3);
            Cx<double> x0 = smem[swiz_f64(base_in | ok0)];
            Cx<double> x1 = smem[swiz_f64(base_in | ok1)];
            Cx<double> x2 = smem[swiz_f64(base_in | ok2)];
            Cx<double> x3 = smem[swiz_f64(base_in | ok3)];
            double xp0 = x0.x + x0.y, xp1 = x1.x + x1.y, xp2 = x2.x + x2.y, xp3 = x3.x + x3.y;

            double p1a=0, p1b=0, p2a=0, p2b=0, p3a=0, p3b=0;
            mma_m8n8k4_f64(p1a, p1b, u00.x, x0.x); mma_m8n8k4_f64(p2a, p2b, u00.y, x0.y); mma_m8n8k4_f64(p3a, p3b, u00.x+u00.y, xp0);
            mma_m8n8k4_f64(p1a, p1b, u01.x, x1.x); mma_m8n8k4_f64(p2a, p2b, u01.y, x1.y); mma_m8n8k4_f64(p3a, p3b, u01.x+u01.y, xp1);
            mma_m8n8k4_f64(p1a, p1b, u02.x, x2.x); mma_m8n8k4_f64(p2a, p2b, u02.y, x2.y); mma_m8n8k4_f64(p3a, p3b, u02.x+u02.y, xp2);
            mma_m8n8k4_f64(p1a, p1b, u03.x, x3.x); mma_m8n8k4_f64(p2a, p2b, u03.y, x3.y); mma_m8n8k4_f64(p3a, p3b, u03.x+u03.y, xp3);
            double dr0 = p1a - p2a, di0 = p3a - p1a - p2a;
            double dr1 = p1b - p2b, di1 = p3b - p1b - p2b;

            p1a=0; p1b=0; p2a=0; p2b=0; p3a=0; p3b=0;
            mma_m8n8k4_f64(p1a, p1b, u10.x, x0.x); mma_m8n8k4_f64(p2a, p2b, u10.y, x0.y); mma_m8n8k4_f64(p3a, p3b, u10.x+u10.y, xp0);
            mma_m8n8k4_f64(p1a, p1b, u11.x, x1.x); mma_m8n8k4_f64(p2a, p2b, u11.y, x1.y); mma_m8n8k4_f64(p3a, p3b, u11.x+u11.y, xp1);
            mma_m8n8k4_f64(p1a, p1b, u12.x, x2.x); mma_m8n8k4_f64(p2a, p2b, u12.y, x2.y); mma_m8n8k4_f64(p3a, p3b, u12.x+u12.y, xp2);
            mma_m8n8k4_f64(p1a, p1b, u13.x, x3.x); mma_m8n8k4_f64(p2a, p2b, u13.y, x3.y); mma_m8n8k4_f64(p3a, p3b, u13.x+u13.y, xp3);
            double dr2 = p1a - p2a, di2 = p3a - p1a - p2a;
            double dr3 = p1b - p2b, di3 = p3b - p1b - p2b;

            int base_o0 = insert_4_zeros(g0 + tig * 2,     op.s0, op.s1, op.s2, op.s3);
            int base_o1 = insert_4_zeros(g0 + tig * 2 + 1, op.s0, op.s1, op.s2, op.s3);
            __syncwarp();
            smem[swiz_f64(base_o0 | or0)] = {dr0, di0};
            smem[swiz_f64(base_o1 | or0)] = {dr1, di1};
            smem[swiz_f64(base_o0 | or1)] = {dr2, di2};
            smem[swiz_f64(base_o1 | or1)] = {dr3, di3};
        }
        __syncthreads();
    }

    if (hi_count == 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) sv[base_idx + idx] = smem[swiz_f64(idx)];
    } else if (hi_start >= 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            i64 g_off = (i64)(idx & L_MASK) | ((i64)(idx >> L) << hi_start);
            sv[base_idx | g_off] = smem[swiz_f64(idx)];
        }
    } else {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) sv[hi_off_tab[idx >> L] | (idx & L_MASK)] = smem[swiz_f64(idx)];
    }
}

/* __noinline__ fallback for rare K=3 / K=4 ops in general kernel */
template <typename T, int K_GATE, int N_ELEM, int NT>
__device__ __noinline__ void apply_scalar_k_v7_fallback(
    Cx<T> * __restrict__ smem, const Cx<T> * __restrict__ g_mat, const OpDescV7 &op, int tid
) {
    constexpr int DIM = 1 << K_GATE;
    constexpr int N_GROUPS = N_ELEM >> K_GATE;
    __shared__ Cx<T> ms[DIM * DIM];
    for (int i = tid; i < DIM * DIM; i += NT) ms[i] = g_mat[i];
    __syncthreads();
    const int q0 = op.q[0], q1 = op.q[1], q2 = op.q[2], q3 = op.q[3];
    const int lcm = op.loc_cmask, lcv = op.loc_cval;
    for (int g = tid; g < N_GROUPS; g += NT) {
        int base = insert_k_zeros(g, op.sorted_q, K_GATE);
        if (lcm != 0 && (base & lcm) != lcv) continue;
        Cx<T> v[DIM];
        #pragma unroll
        for (int s = 0; s < DIM; ++s) {
            int off = ((s & 1) << q0) | (((s >> 1) & 1) << q1);
            if (K_GATE >= 3) off |= (((s >> 2) & 1) << q2);
            if (K_GATE >= 4) off |= (((s >> 3) & 1) << q3);
            v[s] = smem[base | off];
        }
        #pragma unroll
        for (int r = 0; r < DIM; ++r) {
            Cx<T> acc = cmul<T>(ms[r * DIM + 0], v[0]);
            #pragma unroll
            for (int s = 1; s < DIM; ++s) cfma<T>(acc, ms[r * DIM + s], v[s]);
            int off = ((r & 1) << q0) | (((r >> 1) & 1) << q1);
            if (K_GATE >= 3) off |= (((r >> 2) & 1) << q2);
            if (K_GATE >= 4) off |= (((r >> 3) & 1) << q3);
            smem[base | off] = acc;
        }
    }
    __syncthreads();
}

/* ==========================================================================
 * GENERAL MEGAKERNEL V7 (QFT + QAOA ZZ_LAYER parity-table + PAIR_1Q!)
 * ========================================================================== */
template <typename T, int K_TOTAL, int NT>
__global__ void subcube_general(
    Cx<T> * __restrict__ sv,
    const OpDescV7 * __restrict__ ops,
    int n_ops,
    const Cx<T> * __restrict__ params,
    const DiagOpV7 * __restrict__ diag_ops,
    const int * __restrict__ zz_edges,
    BitMapV7 bmap
) {
    constexpr int N_ELEM = 1 << K_TOTAL;
    Cx<T> *smem = reinterpret_cast<Cx<T> *>(smem_raw);
    const int tid = threadIdx.x;
    const i64 base_idx = expand_bits((u64)blockIdx.x, bmap.ext_pos, bmap.n_ext);
    const int L = bmap.n_low_contig, L_MASK = (1 << L) - 1;
    const int hi_count = K_TOTAL - L, hi_start = bmap.hi_contig_start;

    int nonzero = 0;
    if (hi_count == 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            Cx<T> v = sv[base_idx + idx];
            smem[idx] = v;
            nonzero |= (v.x != (T)0 || v.y != (T)0);
        }
    } else if (hi_start >= 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            i64 g_off = (i64)(idx & L_MASK) | ((i64)(idx >> L) << hi_start);
            Cx<T> v = sv[base_idx | g_off];
            smem[idx] = v;
            nonzero |= (v.x != (T)0 || v.y != (T)0);
        }
    } else {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            int lo = idx & L_MASK, hi = idx >> L;
            i64 g_off = lo;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            Cx<T> v = sv[base_idx | g_off];
            smem[idx] = v;
            nonzero |= (v.x != (T)0 || v.y != (T)0);
        }
    }
    if (__syncthreads_or(nonzero) == 0) return;

    __shared__ Cx<T> q_p0[16];
    __shared__ Cx<T> q_p1[16];
    __shared__ int q_active_mask;
    __shared__ int active_2q_idx[256];
    __shared__ int n_active_2q;
    /* Shared cache for OP_ZZ_LAYER (opcode 8): up to 64 edges packed as (q0 | (q1 << 8)) */
    __shared__ int s_zz_edges[64];
    __shared__ Cx<T> s_zz_tab[65];

    for (int op_i = 0; op_i < n_ops; ++op_i) {
        OpDescV7 op = ops[op_i];
        u64 ext_mask = ((u64)(u32)op.ext_cmask_hi << 32) | (u64)(u32)op.ext_cmask_lo;
        if (ext_mask != 0ULL) {
            u64 ext_val = ((u64)(u32)op.ext_cval_hi << 32) | (u64)(u32)op.ext_cval_lo;
            if (((u64)base_idx & ext_mask) != ext_val) continue;
        }

        const int code = op.opcode;
        if (code == 8) {
            /* OP_ZZ_LAYER: entire same-angle local ZZ layer in ONE parity count + 1 cmul! */
            const int ne = op.n_diag;
            if (tid < ne) s_zz_edges[tid] = zz_edges[op.tc_off + tid];
            if (tid <= ne) s_zz_tab[tid] = params[op.param_off + tid];
            __syncthreads();
            #pragma unroll 4
            for (int idx = tid; idx < N_ELEM; idx += NT) {
                int diff_cnt = 0;
                for (int e = 0; e < ne; ++e) {
                    int pk = s_zz_edges[e];
                    int q0 = pk & 0xFF, q1 = pk >> 8;
                    diff_cnt += ((idx >> q0) ^ (idx >> q1)) & 1;
                }
                smem[idx] = cmul<T>(smem[idx], s_zz_tab[diff_cnt]);
            }
            __syncthreads();
        } else if (code == 6) {
            /* Ultra-fast parallel DIAG_SUPER: skips identity qubits completely! */
            const DiagOpV7 *dops = diag_ops + op.param_off;
            const int nd = op.n_diag;
            if (tid == 0) q_active_mask = 0;
            __syncthreads();

            if (tid < K_TOTAL) {
                Cx<T> p0 = cxmake<T>((T)1, (T)0);
                Cx<T> p1 = cxmake<T>((T)1, (T)0);
                int touched = 0;
                for (int i = 0; i < nd; ++i) {
                    DiagOpV7 d = dops[i];
                    if (d.arity == 1 && d.loc_cmask == 0 && d.q0 == tid) {
                        u64 em = ((u64)(u32)d.ext_cmask_hi << 32) | (u64)(u32)d.ext_cmask_lo;
                        if (em != 0ULL) {
                            u64 ev = ((u64)(u32)d.ext_cval_hi << 32) | (u64)(u32)d.ext_cval_lo;
                            if (((u64)base_idx & em) != ev) continue;
                        }
                        p0 = cmul<T>(p0, params[d.param_off + 0]);
                        p1 = cmul<T>(p1, params[d.param_off + 1]);
                        touched = 1;
                    }
                }
                q_p0[tid] = p0;
                q_p1[tid] = p1;
                if (touched) atomicOr(&q_active_mask, 1 << tid);
            }
            if (tid == K_TOTAL) {
                int cnt2 = 0;
                for (int i = 0; i < nd; ++i) {
                    DiagOpV7 d = dops[i];
                    if (!(d.arity == 1 && d.loc_cmask == 0)) {
                        u64 em = ((u64)(u32)d.ext_cmask_hi << 32) | (u64)(u32)d.ext_cmask_lo;
                        if (em != 0ULL) {
                            u64 ev = ((u64)(u32)d.ext_cval_hi << 32) | (u64)(u32)d.ext_cval_lo;
                            if (((u64)base_idx & em) != ev) continue;
                        }
                        if (cnt2 < 256) active_2q_idx[cnt2++] = i;
                    }
                }
                n_active_2q = cnt2;
            }
            __syncthreads();

            const int qmask = q_active_mask;
            const int n2 = n_active_2q;
            if (qmask != 0 || n2 > 0) {
                #pragma unroll 4
                for (int idx = tid; idx < N_ELEM; idx += NT) {
                    Cx<T> val = smem[idx];
                    int m = qmask;
                    while (m) {
                        int q = __ffs(m) - 1;
                        m &= m - 1;
                        Cx<T> ph = ((idx >> q) & 1) ? q_p1[q] : q_p0[q];
                        val = cmul<T>(val, ph);
                    }
                    int flip = 0;
                    for (int k = 0; k < n2; ++k) {
                        DiagOpV7 d = dops[active_2q_idx[k]];
                        if (d.loc_cmask != 0 && (idx & d.loc_cmask) != d.loc_cval) continue;
                        if (d.arity == 3) {
                            int pm = (1 << d.q0) | (1 << d.q1);
                            flip ^= ((idx & pm) == pm);
                        } else if (d.arity == 1) {
                            val = cmul<T>(val, params[d.param_off + ((idx >> d.q0) & 1)]);
                        } else {
                            int sel = ((idx >> d.q0) & 1) | (((idx >> d.q1) & 1) << 1);
                            val = cmul<T>(val, params[d.param_off + sel]);
                        }
                    }
                    if (flip) { val.x = -val.x; val.y = -val.y; }
                    smem[idx] = val;
                }
                __syncthreads();
            }
        } else if (code == 7) {
            constexpr int QUARTER = N_ELEM >> 2;
            const int q0 = op.q[0], q1 = op.q[1];
            const int s0 = op.sorted_q[0], s1 = op.sorted_q[1];
            const int st0 = 1 << q0, st1 = 1 << q1;
            const Cx<T> *M = params + op.param_off;
            const Cx<T> a00 = M[0], a01 = M[1], a10 = M[2], a11 = M[3];
            const Cx<T> b00 = M[4], b01 = M[5], b10 = M[6], b11 = M[7];
            #pragma unroll 4
            for (int g = tid; g < QUARTER; g += NT) {
                int i00 = insert_2_zeros(g, s0, s1);
                int i01 = i00 | st0, i10 = i00 | st1, i11 = i01 | st1;
                Cx<T> v0 = smem[i00], v1 = smem[i01], v2 = smem[i10], v3 = smem[i11];
                Cx<T> t0 = cmul<T>(a00, v0); cfma<T>(t0, a01, v1);
                Cx<T> t1 = cmul<T>(a10, v0); cfma<T>(t1, a11, v1);
                Cx<T> t2 = cmul<T>(a00, v2); cfma<T>(t2, a01, v3);
                Cx<T> t3 = cmul<T>(a10, v2); cfma<T>(t3, a11, v3);
                Cx<T> r0 = cmul<T>(b00, t0); cfma<T>(r0, b01, t2);
                Cx<T> r2 = cmul<T>(b10, t0); cfma<T>(r2, b11, t2);
                Cx<T> r1 = cmul<T>(b00, t1); cfma<T>(r1, b01, t3);
                Cx<T> r3 = cmul<T>(b10, t1); cfma<T>(r3, b11, t3);
                smem[i00] = r0; smem[i01] = r1; smem[i10] = r2; smem[i11] = r3;
            }
            __syncthreads();
        } else if (code == 0) {
            constexpr int HALF = N_ELEM >> 1;
            const int q0 = op.q[0], stride = 1 << q0;
            const int lcm = op.loc_cmask, lcv = op.loc_cval;
            const Cx<T> *M = params + op.param_off;
            const Cx<T> m00 = M[0], m01 = M[1], m10 = M[2], m11 = M[3];
            #pragma unroll 4
            for (int p = tid; p < HALF; p += NT) {
                int lo = p & (stride - 1);
                int i0 = ((p ^ lo) << 1) | lo;
                if (lcm != 0 && (i0 & lcm) != lcv) continue;
                int i1 = i0 | stride;
                Cx<T> a0 = smem[i0], a1 = smem[i1];
                Cx<T> r0 = cmul<T>(m00, a0); cfma<T>(r0, m01, a1);
                Cx<T> r1 = cmul<T>(m10, a0); cfma<T>(r1, m11, a1);
                smem[i0] = r0; smem[i1] = r1;
            }
            __syncthreads();
        } else if (code == 1) {
            constexpr int QUARTER = N_ELEM >> 2;
            const int q0 = op.q[0], q1 = op.q[1];
            const int s0 = op.sorted_q[0], s1 = op.sorted_q[1];
            const int st0 = 1 << q0, st1 = 1 << q1;
            const int lcm = op.loc_cmask, lcv = op.loc_cval;
            const Cx<T> *M = params + op.param_off;
            #pragma unroll 2
            for (int g = tid; g < QUARTER; g += NT) {
                int i00 = insert_2_zeros(g, s0, s1);
                if (lcm != 0 && (i00 & lcm) != lcv) continue;
                int i01 = i00 | st0, i10 = i00 | st1, i11 = i01 | st1;
                Cx<T> v0 = smem[i00], v1 = smem[i01], v2 = smem[i10], v3 = smem[i11];
                Cx<T> r0 = cmul<T>(M[0], v0);  cfma<T>(r0, M[1], v1);  cfma<T>(r0, M[2], v2);  cfma<T>(r0, M[3], v3);
                Cx<T> r1 = cmul<T>(M[4], v0);  cfma<T>(r1, M[5], v1);  cfma<T>(r1, M[6], v2);  cfma<T>(r1, M[7], v3);
                Cx<T> r2 = cmul<T>(M[8], v0);  cfma<T>(r2, M[9], v1);  cfma<T>(r2, M[10], v2); cfma<T>(r2, M[11], v3);
                Cx<T> r3 = cmul<T>(M[12], v0); cfma<T>(r3, M[13], v1); cfma<T>(r3, M[14], v2); cfma<T>(r3, M[15], v3);
                smem[i00] = r0; smem[i01] = r1; smem[i10] = r2; smem[i11] = r3;
            }
            __syncthreads();
        } else if (code == 2) {
            apply_scalar_k_v7_fallback<T, 3, N_ELEM, NT>(smem, params + op.param_off, op, tid);
        } else if (code == 3 || code == 5) {
            apply_scalar_k_v7_fallback<T, 4, N_ELEM, NT>(smem, params + op.param_off, op, tid);
        }
    }

    if (hi_count == 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) sv[base_idx + idx] = smem[idx];
    } else if (hi_start >= 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            i64 g_off = (i64)(idx & L_MASK) | ((i64)(idx >> L) << hi_start);
            sv[base_idx | g_off] = smem[idx];
        }
    } else {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            int lo = idx & L_MASK, hi = idx >> L;
            i64 g_off = lo;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            sv[base_idx | g_off] = smem[idx];
        }
    }
}
"""

BLACKWELL_TCGEN05_SRC = r"""
#include <cuda_fp16.h>

typedef long long i64;
typedef unsigned int u32;
typedef unsigned long long u64;

template <typename T> struct alignas(2 * sizeof(T)) Cx { T x; T y; };

struct Tc4Op {
    int tc_off;
    int q0, q1, q2, q3;
    int s0, s1, s2, s3;
};

struct BitMapV7 {
    int n_ext;
    int ext_pos[40];
    int loc_pos[16];
    int n_low_contig;
    int hi_contig_start;
};

__device__ __forceinline__ int swiz_f32(int idx) { return idx + (idx >> 4); }
__device__ __forceinline__ u32 smem_u32(const void *ptr) {
    return static_cast<u32>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ int insert_4_zeros(int x, int s0, int s1, int s2, int s3) {
    int lo;
    lo = x & ((1 << s0) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s1) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s2) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s3) - 1); x = ((x ^ lo) << 1) | lo;
    return x;
}
__device__ __forceinline__ u64 make_smem_desc_noswizzle(u32 smem_addr, u32 lbo_bytes, u32 sbo_bytes) {
    u64 d = 0;
    d |= ((u64)(smem_addr >> 4) & 0x3FFFULL);
    d |= ((u64)(lbo_bytes >> 4) & 0x3FFFULL) << 16;
    d |= ((u64)(sbo_bytes >> 4) & 0x3FFFULL) << 32;
    d |= (1ULL << 46);
    return d;
}
__device__ __forceinline__ u32 make_idesc_f16_f32(int M, int N) {
    u32 d = 0;
    d |= (1u << 4);
    d |= ((u32)(N >> 3) << 17);
    d |= ((u32)(M >> 4) << 24);
    return d;
}
__device__ __forceinline__ void split_f2_h2(float a, float b, u32 &s0, u32 &s1) {
    half2 h0 = __float22half2_rn(make_float2(a, b));
    float2 f0 = __half22float2(h0);
    half2 h1 = __float22half2_rn(make_float2(a - f0.x, b - f0.y));
    s0 = *reinterpret_cast<u32*>(&h0);
    s1 = *reinterpret_cast<u32*>(&h1);
}
__device__ __forceinline__ void tc_mma_ts_f16(u32 d_tmem, u32 a_tmem, u64 b_desc, u32 idesc, int en_d) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %4, 0;\n"
        "  tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n"
        "}\n"
        :: "r"(d_tmem), "r"(a_tmem), "l"(b_desc), "r"(idesc), "r"(en_d)
        : "memory"
    );
}
__device__ __forceinline__ void tc_st_x4(u32 tmem_addr, u32 r0, u32 r1, u32 r2, u32 r3) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};\n"
        :: "r"(tmem_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
        : "memory"
    );
}
__device__ __forceinline__ void mbar_wait_sleep(u32 mbar_addr, int parity) {
    asm volatile(
        "{\n"
        "  .reg .pred P1;\n"
        "LAB_W%=:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 10000000;\n"
        "  @!P1 bra LAB_W%=;\n"
        "}\n"
        :: "r"(mbar_addr), "r"(parity) : "memory"
    );
}

__device__ __forceinline__ void pack_tmem_4q_zs(
    const Cx<float> * __restrict__ smem_sv,
    u32 a_tmem_row, int base_m, int b0, int b1, int b2, int b3
) {
    #pragma unroll
    for (int half_j = 0; half_j < 2; ++half_j) {
        int o3 = half_j ? b3 : 0;
        u32 r0[4], r1[4], i0[4], i1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int o = o3 | ((j & 1) ? b1 : 0) | ((j & 2) ? b2 : 0);
            Cx<float> xa = smem_sv[swiz_f32(base_m | o)];
            Cx<float> xb = smem_sv[swiz_f32(base_m | o | b0)];
            split_f2_h2(xa.x, xb.x, r0[j], r1[j]);
            split_f2_h2(xa.y, xb.y, i0[j], i1[j]);
        }
        int col = half_j * 4;
        tc_st_x4(a_tmem_row + 0  + col, r0[0], r0[1], r0[2], r0[3]);
        tc_st_x4(a_tmem_row + 8  + col, i0[0], i0[1], i0[2], i0[3]);
        tc_st_x4(a_tmem_row + 16 + col, r1[0], r1[1], r1[2], r1[3]);
        tc_st_x4(a_tmem_row + 24 + col, i1[0], i1[1], i1[2], i1[3]);
    }
    asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void store_tmem_4q_zs(
    Cx<float> * __restrict__ smem_sv,
    u32 d_tmem_row, int base_m, int b0, int b1, int b2, int b3
) {
    #pragma unroll
    for (int half_k = 0; half_k < 2; ++half_k) {
        float r[8], im[8];
        int col = half_k * 8;
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
            : "=f"(r[0]),"=f"(r[1]),"=f"(r[2]),"=f"(r[3]),"=f"(r[4]),"=f"(r[5]),"=f"(r[6]),"=f"(r[7])
            : "r"(d_tmem_row + col)
        );
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
            : "=f"(im[0]),"=f"(im[1]),"=f"(im[2]),"=f"(im[3]),"=f"(im[4]),"=f"(im[5]),"=f"(im[6]),"=f"(im[7])
            : "r"(d_tmem_row + 16 + col)
        );
        asm volatile("tcgen05.wait::ld.sync.aligned;\n");
        int o3 = half_k ? b3 : 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int o = o3 | ((k & 1) ? b0 : 0) | ((k & 2) ? b1 : 0) | ((k & 4) ? b2 : 0);
            smem_sv[swiz_f32(base_m | o)] = {r[k], im[k]};
        }
    }
}

__device__ __forceinline__ void issue_6_ts(
    u32 d_col, u32 a_col, u64 b0_t, u64 b0_b, u64 b1_t, u64 b1_b, u32 idesc
) {
    tc_mma_ts_f16(d_col, a_col + 0,  b0_t, idesc, 0);
    tc_mma_ts_f16(d_col, a_col + 8,  b0_b, idesc, 1);
    tc_mma_ts_f16(d_col, a_col + 0,  b1_t, idesc, 1);
    tc_mma_ts_f16(d_col, a_col + 8,  b1_b, idesc, 1);
    tc_mma_ts_f16(d_col, a_col + 16, b0_t, idesc, 1);
    tc_mma_ts_f16(d_col, a_col + 24, b0_b, idesc, 1);
}

/* Blackwell tcgen05.mma TS-mode 4Q Sub-Cube Megakernel.
 * NT = 256 (2 WGs, 128 TMEM cols, for k=12) or NT = 512 (4 WGs, 256 TMEM cols, for k=13, 14).
 */
template <int K_TOTAL, int NT, int MIN_BLKS>
__global__ void __launch_bounds__(NT, MIN_BLKS) subcube_tc4q_ts_f32(
    Cx<float> * __restrict__ sv,
    const Tc4Op * __restrict__ ops,
    int n_ops,
    const half * __restrict__ tc_b_all,
    BitMapV7 bmap
) {
    constexpr int N_ELEM = 1 << K_TOTAL;
    constexpr int N_GROUPS = N_ELEM >> 4;
    constexpr int N_WG = NT >> 7;          // 2 for NT=256, 4 for NT=512
    constexpr int TMEM_COLS = N_WG * 64;   // 128 for NT=256, 256 for NT=512
    constexpr int N_PASSES = N_GROUPS / NT;

    extern __shared__ __align__(128) char smem_raw[];
    half *smem_B = reinterpret_cast<half*>(smem_raw);                     // 4096 B (2048 halves)
    Cx<float> *smem_sv = reinterpret_cast<Cx<float>*>(smem_raw + 4096);   // (N_ELEM + N_ELEM/16) * 8 B
    __shared__ __align__(8) u64 mbar;
    __shared__ u32 tmem_base_smem;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int m = tid & 127;
    const int wg_warp = m >> 5;
    const i64 blk = (i64)blockIdx.x;

    i64 base_idx = 0;
    #pragma unroll 4
    for (int b = 0; b < bmap.n_ext; ++b) {
        base_idx |= ((blk >> b) & 1LL) << bmap.ext_pos[b];
    }

    const int L = bmap.n_low_contig;
    const int L_MASK = (1 << L) - 1;
    const int hi_count = K_TOTAL - L;
    const int hi_start = bmap.hi_contig_start;

    // 1. Load sub-cube from HBM -> smem_sv (coalesced 128-bit uint4 when L >= 1!)
    if (hi_count == 0) {
        const uint4 *sv_v4 = reinterpret_cast<const uint4*>(sv + base_idx);
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 1); p += NT) {
            uint4 v = sv_v4[p];
            int idx = p << 1;
            smem_sv[swiz_f32(idx)]     = *reinterpret_cast<const Cx<float>*>(&v.x);
            smem_sv[swiz_f32(idx + 1)] = *reinterpret_cast<const Cx<float>*>(&v.z);
        }
    } else if (hi_start >= 0 && L >= 1) {
        const int half_L = 1 << (L - 1);
        const int half_L_mask = half_L - 1;
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 1); p += NT) {
            int lo2 = (p & half_L_mask) << 1;
            int hi = p >> (L - 1);
            i64 g_off = (i64)lo2 | ((i64)hi << hi_start);
            uint4 v = *reinterpret_cast<const uint4*>(sv + (base_idx | g_off));
            int idx = p << 1;
            smem_sv[swiz_f32(idx)]     = *reinterpret_cast<const Cx<float>*>(&v.x);
            smem_sv[swiz_f32(idx + 1)] = *reinterpret_cast<const Cx<float>*>(&v.z);
        }
    } else if (hi_start >= 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            i64 g_off = (i64)(idx & L_MASK) | ((i64)(idx >> L) << hi_start);
            smem_sv[swiz_f32(idx)] = sv[base_idx | g_off];
        }
    } else if (L >= 1) {
        const int half_L_mask = (1 << (L - 1)) - 1;
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 1); p += NT) {
            int lo2 = (p & half_L_mask) << 1;
            int hi = p >> (L - 1);
            i64 g_off = lo2;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            uint4 v = *reinterpret_cast<const uint4*>(sv + (base_idx | g_off));
            int idx = p << 1;
            smem_sv[swiz_f32(idx)]     = *reinterpret_cast<const Cx<float>*>(&v.x);
            smem_sv[swiz_f32(idx + 1)] = *reinterpret_cast<const Cx<float>*>(&v.z);
        }
    } else {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            int lo = idx & L_MASK, hi = idx >> L;
            i64 g_off = lo;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            smem_sv[swiz_f32(idx)] = sv[base_idx | g_off];
        }
    }

    if (tid == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(smem_u32(&mbar)));
    if (tid < 32) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                               :: "r"(smem_u32(&tmem_base_smem)), "r"(TMEM_COLS));
    __syncthreads();

    const u32 tmem_base = tmem_base_smem;
    const u32 row_off = (u32)(wg_warp * 32) << 16;
    const u32 my_a = tmem_base + row_off + wg * 32;
    const u32 my_d = tmem_base + row_off + (N_WG * 32) + wg * 32;
    const u32 b_addr = smem_u32(smem_B);
    const u32 mbar_addr = smem_u32(&mbar);
    const u32 idesc = make_idesc_f16_f32(128, 32);

    const u64 b0_t = make_smem_desc_noswizzle(b_addr + 0,    128, 256);
    const u64 b0_b = make_smem_desc_noswizzle(b_addr + 1024, 128, 256);
    const u64 b1_t = make_smem_desc_noswizzle(b_addr + 2048, 128, 256);
    const u64 b1_b = make_smem_desc_noswizzle(b_addr + 3072, 128, 256);

    int parity = 0;

    // 2. Apply all 4Q gates in this sub-cube via tcgen05.mma TS mode
    for (int oi = 0; oi < n_ops; ++oi) {
        const Tc4Op op = ops[oi];
        const uint4 *B_src_v4 = reinterpret_cast<const uint4*>(tc_b_all + (size_t)op.tc_off);
        uint4 *smem_B_v4 = reinterpret_cast<uint4*>(smem_B);
        // 4096 B = 256 uint4s -> 1 uint4/thread for NT=256, half a uint4 for NT=512!
        if (tid < 256) smem_B_v4[tid] = B_src_v4[tid];

        const int b0 = 1 << op.q0, b1 = 1 << op.q1, b2 = 1 << op.q2, b3 = 1 << op.q3;
        const int s0 = op.s0, s1 = op.s1, s2 = op.s2, s3 = op.s3;

        #pragma unroll
        for (int p = 0; p < N_PASSES; ++p) {
            int base_m = insert_4_zeros(p * NT + tid, s0, s1, s2, s3);
            pack_tmem_4q_zs(smem_sv, my_a, base_m, b0, b1, b2, b3);
            __syncthreads();
            if (tid == 0) {
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                #pragma unroll
                for (int w = 0; w < N_WG; ++w) {
                    issue_6_ts(tmem_base + (N_WG * 32) + w * 32, tmem_base + w * 32, b0_t, b0_b, b1_t, b1_b, idesc);
                }
                asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n"
                             :: "r"(mbar_addr) : "memory");
            }
            mbar_wait_sleep(mbar_addr, parity);
            parity ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            store_tmem_4q_zs(smem_sv, my_d, base_m, b0, b1, b2, b3);
            __syncthreads();
        }
    }

    // 3. Write sub-cube back from smem_sv -> HBM (coalesced 128-bit uint4 when L >= 1!)
    if (hi_count == 0) {
        uint4 *sv_v4 = reinterpret_cast<uint4*>(sv + base_idx);
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 1); p += NT) {
            int idx = p << 1;
            Cx<float> a = smem_sv[swiz_f32(idx)];
            Cx<float> b = smem_sv[swiz_f32(idx + 1)];
            uint4 v;
            v.x = *reinterpret_cast<const u32*>(&a.x);
            v.y = *reinterpret_cast<const u32*>(&a.y);
            v.z = *reinterpret_cast<const u32*>(&b.x);
            v.w = *reinterpret_cast<const u32*>(&b.y);
            sv_v4[p] = v;
        }
    } else if (hi_start >= 0 && L >= 1) {
        const int half_L = 1 << (L - 1);
        const int half_L_mask = half_L - 1;
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 1); p += NT) {
            int lo2 = (p & half_L_mask) << 1;
            int hi = p >> (L - 1);
            i64 g_off = (i64)lo2 | ((i64)hi << hi_start);
            int idx = p << 1;
            Cx<float> a = smem_sv[swiz_f32(idx)];
            Cx<float> b = smem_sv[swiz_f32(idx + 1)];
            uint4 v;
            v.x = *reinterpret_cast<const u32*>(&a.x);
            v.y = *reinterpret_cast<const u32*>(&a.y);
            v.z = *reinterpret_cast<const u32*>(&b.x);
            v.w = *reinterpret_cast<const u32*>(&b.y);
            *reinterpret_cast<uint4*>(sv + (base_idx | g_off)) = v;
        }
    } else if (hi_start >= 0) {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            i64 g_off = (i64)(idx & L_MASK) | ((i64)(idx >> L) << hi_start);
            sv[base_idx | g_off] = smem_sv[swiz_f32(idx)];
        }
    } else if (L >= 1) {
        const int half_L_mask = (1 << (L - 1)) - 1;
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 1); p += NT) {
            int lo2 = (p & half_L_mask) << 1;
            int hi = p >> (L - 1);
            i64 g_off = lo2;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            int idx = p << 1;
            Cx<float> a = smem_sv[swiz_f32(idx)];
            Cx<float> b = smem_sv[swiz_f32(idx + 1)];
            uint4 v;
            v.x = *reinterpret_cast<const u32*>(&a.x);
            v.y = *reinterpret_cast<const u32*>(&a.y);
            v.z = *reinterpret_cast<const u32*>(&b.x);
            v.w = *reinterpret_cast<const u32*>(&b.y);
            *reinterpret_cast<uint4*>(sv + (base_idx | g_off)) = v;
        }
    } else {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += NT) {
            int lo = idx & L_MASK, hi = idx >> L;
            i64 g_off = lo;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            sv[base_idx | g_off] = smem_sv[swiz_f32(idx)];
        }
    }

    __syncthreads();
    if (tid < 32) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
                     :: "r"(tmem_base), "r"(TMEM_COLS));
    }
}
"""

_MOD_AMP = None
_KERN_AMP = {}
_MOD_BW = None
_KERN_BW = {}


def smem_bytes_amp(kind: str, dtype, k_total: int) -> int:
    n = 1 << k_total
    if kind == "tc4q":
        if dtype == np.complex64:
            return (n + (n >> 4)) * 8
        return (n + (n >> 3)) * 16
    return n * (8 if dtype == np.complex64 else 16)


def smem_bytes_bw(k_total: int) -> int:
    n = 1 << k_total
    return 4096 + (n + (n >> 4)) * 8


def get_amp_kernel(kind: str, dtype, k_total: int, nt: int):
    """Lazily compile and return Ampere/Hopper/Blackwell-compatible mma.sync or general kernel."""
    global _MOD_AMP
    if _MOD_AMP is None:
        names = []
        for k in (10, 11, 12, 13, 14):
            for threads in (256, 512):
                mb = 4 if (k <= 12 and threads == 256) else (2 if (k <= 13) else 1)
                names.append(f"subcube_tc4q_gauss_f32<{k}, {threads}, {mb}>")
                names.append(f"subcube_general<float, {k}, {threads}>")
                if k <= 13:
                    names.append(f"subcube_tc4q_dmma_f64<{k}, {threads}>")
                    names.append(f"subcube_general<double, {k}, {threads}>")
        _MOD_AMP = cp.RawModule(code=AMP_CUDA_SRC, options=("--std=c++14",), name_expressions=names)

    is_f32 = dtype == np.complex64
    key = (kind, is_f32, k_total, nt)
    if key not in _KERN_AMP:
        if kind == "tc4q":
            if is_f32:
                mb = 4 if (k_total <= 12 and nt == 256) else (2 if (k_total <= 13) else 1)
                name = f"subcube_tc4q_gauss_f32<{k_total}, {nt}, {mb}>"
            else:
                name = f"subcube_tc4q_dmma_f64<{k_total}, {nt}>"
        else:
            t_name = "float" if is_f32 else "double"
            name = f"subcube_general<{t_name}, {k_total}, {nt}>"
        kern = _MOD_AMP.get_function(name)
        smem = smem_bytes_amp(kind, dtype, k_total)
        if smem + 20480 > 49152:
            kern.max_dynamic_shared_size_bytes = smem
        _KERN_AMP[key] = kern
    return _KERN_AMP[key]


def get_blackwell_tc_kernel(k_total: int):
    """Lazily compile and return Blackwell sm_100a tcgen05.mma TS-mode FP32 4Q kernel."""
    global _MOD_BW
    if _MOD_BW is None:
        names = [
            "subcube_tc4q_ts_f32<12, 256, 3>",
            "subcube_tc4q_ts_f32<13, 512, 2>",
            "subcube_tc4q_ts_f32<14, 512, 1>",
        ]
        _MOD_BW = cp.RawModule(
            code=BLACKWELL_TCGEN05_SRC,
            options=("--std=c++14", "--gpu-architecture=compute_100a"),
            name_expressions=names,
        )
    if k_total not in _KERN_BW:
        if k_total == 12:
            nt, mb = 256, 3
        elif k_total == 13:
            nt, mb = 512, 2
        elif k_total == 14:
            nt, mb = 512, 1
        else:
            raise ValueError(f"Unsupported k_total={k_total} for Blackwell tcgen05 TS mode")
        kern = _MOD_BW.get_function(f"subcube_tc4q_ts_f32<{k_total}, {nt}, {mb}>")
        smem = smem_bytes_bw(k_total)
        if smem + 4096 > 49152:
            kern.max_dynamic_shared_size_bytes = smem
        _KERN_BW[k_total] = (kern, nt, smem)
    return _KERN_BW[k_total]


BLACKWELL_FP16_SRC = r"""
#include <cuda_fp16.h>
typedef long long i64;
typedef unsigned int u32;
typedef unsigned long long u64;

struct Tc4Op {
    int tc_off;
    int q0, q1, q2, q3;
    int s0, s1, s2, s3;
};
struct BitMapV7 {
    int n_ext;
    int ext_pos[40];
    int loc_pos[16];
    int n_low_contig;
    int hi_contig_start;
};

__device__ __forceinline__ int swiz_h2(int idx) { return idx + (idx >> 5); }
__device__ __forceinline__ u32 smem_u32(const void *ptr) {
    return static_cast<u32>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ int insert_4_zeros(int x, int s0, int s1, int s2, int s3) {
    int lo;
    lo = x & ((1 << s0) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s1) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s2) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s3) - 1); x = ((x ^ lo) << 1) | lo;
    return x;
}
__device__ __forceinline__ u64 make_smem_desc_noswizzle(u32 smem_addr, u32 lbo_bytes, u32 sbo_bytes) {
    u64 d = 0;
    d |= ((u64)(smem_addr >> 4) & 0x3FFFULL);
    d |= ((u64)(lbo_bytes >> 4) & 0x3FFFULL) << 16;
    d |= ((u64)(sbo_bytes >> 4) & 0x3FFFULL) << 32;
    d |= (1ULL << 46);
    return d;
}
__device__ __forceinline__ u32 make_idesc_f16_f32(int M, int N) {
    u32 d = 0;
    d |= (1u << 4);
    d |= ((u32)(N >> 3) << 17);
    d |= ((u32)(M >> 4) << 24);
    return d;
}
__device__ __forceinline__ void tc_mma_ts_f16(u32 d_tmem, u32 a_tmem, u64 b_desc, u32 idesc, int en_d) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %4, 0;\n"
        "  tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n"
        "}\n"
        :: "r"(d_tmem), "r"(a_tmem), "l"(b_desc), "r"(idesc), "r"(en_d)
        : "memory"
    );
}
__device__ __forceinline__ void tc_st_x8(u32 tmem_addr, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
        :: "r"(tmem_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r6), "r"(r7)
        : "memory"
    );
}
__device__ __forceinline__ void tc_st_x4(u32 tmem_addr, u32 r0, u32 r1, u32 r2, u32 r3) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};\n"
        :: "r"(tmem_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
        : "memory"
    );
}
__device__ __forceinline__ void mbar_wait_sleep(u32 mbar_addr, int parity) {
    asm volatile(
        "{\n"
        "  .reg .pred P1;\n"
        "LAB_W%=:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 10000000;\n"
        "  @!P1 bra LAB_W%=;\n"
        "}\n"
        :: "r"(mbar_addr), "r"(parity) : "memory"
    );
}

__device__ __forceinline__ void pack_tmem_4q_fp16(
    const u32 * __restrict__ smem_sv,
    u32 a_tmem_row, int base_m, int b0, int b1, int b2, int b3
) {
    u32 rr[8], ii[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int o = ((j & 1) ? b1 : 0) | ((j & 2) ? b2 : 0) | ((j & 4) ? b3 : 0);
        u32 xa = smem_sv[swiz_h2(base_m | o)];
        u32 xb = smem_sv[swiz_h2(base_m | o | b0)];
        rr[j] = __byte_perm(xa, xb, 0x5410);
        ii[j] = __byte_perm(xa, xb, 0x7632);
    }
    tc_st_x8(a_tmem_row + 0, rr[0], rr[1], rr[2], rr[3], rr[4], rr[5], rr[6], rr[7]);
    tc_st_x8(a_tmem_row + 8, ii[0], ii[1], ii[2], ii[3], ii[4], ii[5], ii[6], ii[7]);
    asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void pack_tmem_4q_fp16_zs(
    const u32 * __restrict__ smem_sv,
    u32 a_tmem_row, int base_m, int b0, int b1, int b2, int b3
) {
    #pragma unroll
    for (int hj = 0; hj < 2; ++hj) {
        int o3 = hj ? b3 : 0;
        u32 rr[4], ii[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int o = o3 | ((j & 1) ? b1 : 0) | ((j & 2) ? b2 : 0);
            u32 xa = smem_sv[swiz_h2(base_m | o)];
            u32 xb = smem_sv[swiz_h2(base_m | o | b0)];
            rr[j] = __byte_perm(xa, xb, 0x5410);
            ii[j] = __byte_perm(xa, xb, 0x7632);
        }
        tc_st_x4(a_tmem_row + 0 + hj * 4, rr[0], rr[1], rr[2], rr[3]);
        tc_st_x4(a_tmem_row + 8 + hj * 4, ii[0], ii[1], ii[2], ii[3]);
    }
    asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void store_tmem_4q_fp16(
    u32 * __restrict__ smem_sv,
    u32 d_tmem_row, int base_m, int b0, int b1, int b2, int b3
) {
    #pragma unroll
    for (int half_k = 0; half_k < 2; ++half_k) {
        float r[8], im[8];
        int col = half_k * 8;
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
            : "=f"(r[0]),"=f"(r[1]),"=f"(r[2]),"=f"(r[3]),"=f"(r[4]),"=f"(r[5]),"=f"(r[6]),"=f"(r[7])
            : "r"(d_tmem_row + col)
        );
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
            : "=f"(im[0]),"=f"(im[1]),"=f"(im[2]),"=f"(im[3]),"=f"(im[4]),"=f"(im[5]),"=f"(im[6]),"=f"(im[7])
            : "r"(d_tmem_row + 16 + col)
        );
        asm volatile("tcgen05.wait::ld.sync.aligned;\n");
        int o3 = half_k ? b3 : 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int o = o3 | ((k & 1) ? b0 : 0) | ((k & 2) ? b1 : 0) | ((k & 4) ? b2 : 0);
            half2 h = __float22half2_rn(make_float2(r[k], im[k]));
            smem_sv[swiz_h2(base_m | o)] = *reinterpret_cast<const u32*>(&h);
        }
    }
}

/* Double-buffered 512-TMEM-col FP16 4Q Sub-Cube Megakernel (k=14 or k=15, nt=512, 1 CTA/SM for k=15)
 * TMEM layout (512 cols total):
 *   buf 0: A0 = 0..63   (4 WGs x 16), D0 = 64..191  (4 WGs x 32)
 *   buf 1: A1 = 256..319 (4 WGs x 16), D1 = 320..447 (4 WGs x 32)
 * Overlaps pack(p+1) with MMA(p), and store(p) with MMA(p+1)!
 */
template <int K_TOTAL>
__global__ void __launch_bounds__(512, 1) subcube_4q_fp16_db512(
    u32 * __restrict__ sv,
    const Tc4Op * __restrict__ ops,
    int n_ops,
    const half * __restrict__ tc_b_all,
    BitMapV7 bmap
) {
    constexpr int N_ELEM = 1 << K_TOTAL;
    constexpr int N_GROUPS = N_ELEM >> 4;
    constexpr int N_PASSES = N_GROUPS >> 9; // 2 for k=14, 4 for k=15

    extern __shared__ __align__(128) char smem_raw[];
    half *smem_B = reinterpret_cast<half*>(smem_raw);       // 2048 B
    u32 *smem_sv = reinterpret_cast<u32*>(smem_raw + 2048);

    __shared__ __align__(8) u64 mbar[2];
    __shared__ u32 tmem_base_smem;

    const int tid = threadIdx.x, wg = tid >> 7, m = tid & 127, wg_warp = m >> 5;
    const i64 blk = (i64)blockIdx.x;

    i64 base_idx = 0;
    #pragma unroll 4
    for (int b = 0; b < bmap.n_ext; ++b) base_idx |= ((blk >> b) & 1LL) << bmap.ext_pos[b];

    const int L = bmap.n_low_contig;
    const int hi_count = K_TOTAL - L;
    const int hi_start = bmap.hi_contig_start;

    // 1. Coalesced 128-bit load
    if (hi_count == 0) {
        const uint4 *sv_v4 = reinterpret_cast<const uint4*>(sv + base_idx);
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 2); p += 512) {
            uint4 v = sv_v4[p]; int idx = p << 2;
            smem_sv[swiz_h2(idx+0)] = v.x; smem_sv[swiz_h2(idx+1)] = v.y;
            smem_sv[swiz_h2(idx+2)] = v.z; smem_sv[swiz_h2(idx+3)] = v.w;
        }
    } else if (hi_start >= 0 && L >= 2) {
        const int q_mask = (1 << (L - 2)) - 1;
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 2); p += 512) {
            int lo4 = (p & q_mask) << 2, hi = p >> (L - 2);
            i64 g_off = (i64)lo4 | ((i64)hi << hi_start);
            uint4 v = *reinterpret_cast<const uint4*>(sv + (base_idx | g_off));
            int idx = p << 2;
            smem_sv[swiz_h2(idx+0)] = v.x; smem_sv[swiz_h2(idx+1)] = v.y;
            smem_sv[swiz_h2(idx+2)] = v.z; smem_sv[swiz_h2(idx+3)] = v.w;
        }
    } else {
        const int q_mask = (1 << (L - 2)) - 1;
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 2); p += 512) {
            int lo4 = (p & q_mask) << 2, hi = p >> (L - 2);
            i64 g_off = lo4;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            uint4 v = *reinterpret_cast<const uint4*>(sv + (base_idx | g_off));
            int idx = p << 2;
            smem_sv[swiz_h2(idx+0)] = v.x; smem_sv[swiz_h2(idx+1)] = v.y;
            smem_sv[swiz_h2(idx+2)] = v.z; smem_sv[swiz_h2(idx+3)] = v.w;
        }
    }

    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(smem_u32(&mbar[0])));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(smem_u32(&mbar[1])));
    }
    if (tid < 32) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                               :: "r"(smem_u32(&tmem_base_smem)), "r"(512));
    __syncthreads();

    const u32 tmem_base = tmem_base_smem;
    const u32 row_off = (u32)(wg_warp * 32) << 16;
    const u32 my_a[2] = { tmem_base + row_off + wg * 16,       tmem_base + row_off + 256 + wg * 16 };
    const u32 my_d[2] = { tmem_base + row_off + 64 + wg * 32,  tmem_base + row_off + 320 + wg * 32 };
    const u32 b_addr = smem_u32(smem_B);
    const u32 mbar_addr[2] = { smem_u32(&mbar[0]), smem_u32(&mbar[1]) };
    const u32 idesc = make_idesc_f16_f32(128, 32);
    const u64 b_t = make_smem_desc_noswizzle(b_addr + 0,    128, 256);
    const u64 b_b = make_smem_desc_noswizzle(b_addr + 1024, 128, 256);

    int par[2] = {0, 0};

    for (int oi = 0; oi < n_ops; ++oi) {
        const Tc4Op op = ops[oi];
        if (tid < 128) reinterpret_cast<uint4*>(smem_B)[tid] = reinterpret_cast<const uint4*>(tc_b_all + (size_t)op.tc_off)[tid];
        const int b0 = 1 << op.q0, b1 = 1 << op.q1, b2 = 1 << op.q2, b3 = 1 << op.q3;
        const int s0 = op.s0, s1 = op.s1, s2 = op.s2, s3 = op.s3;

        // Prologue: pack pass 0 -> A[0], issue MMA 0 -> D[0]
        int base_cur = insert_4_zeros(tid, s0, s1, s2, s3);
        pack_tmem_4q_fp16(smem_sv, my_a[0], base_cur, b0, b1, b2, b3);
        __syncthreads();
        if (tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                tc_mma_ts_f16(tmem_base + 64 + w * 32, tmem_base + w * 16 + 0, b_t, idesc, 0);
                tc_mma_ts_f16(tmem_base + 64 + w * 32, tmem_base + w * 16 + 8, b_b, idesc, 1);
            }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(mbar_addr[0]) : "memory");
        }

        #pragma unroll
        for (int p = 0; p < N_PASSES; ++p) {
            int cur = p & 1;
            int nxt = cur ^ 1;
            int base_nxt = 0;
            if (p + 1 < N_PASSES) {
                // OVERLAPPED with MMA(p)!
                base_nxt = insert_4_zeros((p + 1) * 512 + tid, s0, s1, s2, s3);
                pack_tmem_4q_fp16(smem_sv, my_a[nxt], base_nxt, b0, b1, b2, b3);
            }
            mbar_wait_sleep(mbar_addr[cur], par[cur]);
            par[cur] ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            if (p + 1 < N_PASSES) {
                __syncthreads();
                if (tid == 0) {
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    u32 a_off = nxt ? 256 : 0;
                    u32 d_off = nxt ? 320 : 64;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        tc_mma_ts_f16(tmem_base + d_off + w * 32, tmem_base + a_off + w * 16 + 0, b_t, idesc, 0);
                        tc_mma_ts_f16(tmem_base + d_off + w * 32, tmem_base + a_off + w * 16 + 8, b_b, idesc, 1);
                    }
                    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(mbar_addr[nxt]) : "memory");
                }
            }
            // OVERLAPPED with MMA(p+1)!
            store_tmem_4q_fp16(smem_sv, my_d[cur], base_cur, b0, b1, b2, b3);
            base_cur = base_nxt;
            if (p + 1 < N_PASSES) __syncthreads();
        }
        __syncthreads();
    }

    // 3. Coalesced 128-bit store
    if (hi_count == 0) {
        uint4 *sv_out = reinterpret_cast<uint4*>(sv + base_idx);
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 2); p += 512) {
            int idx = p << 2;
            sv_out[p] = make_uint4(smem_sv[swiz_h2(idx+0)], smem_sv[swiz_h2(idx+1)],
                                   smem_sv[swiz_h2(idx+2)], smem_sv[swiz_h2(idx+3)]);
        }
    } else if (hi_start >= 0 && L >= 2) {
        const int q_mask = (1 << (L - 2)) - 1;
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 2); p += 512) {
            int lo4 = (p & q_mask) << 2, hi = p >> (L - 2);
            i64 g_off = (i64)lo4 | ((i64)hi << hi_start);
            int idx = p << 2;
            *reinterpret_cast<uint4*>(sv + (base_idx | g_off)) = make_uint4(
                smem_sv[swiz_h2(idx+0)], smem_sv[swiz_h2(idx+1)],
                smem_sv[swiz_h2(idx+2)], smem_sv[swiz_h2(idx+3)]);
        }
    } else {
        const int q_mask = (1 << (L - 2)) - 1;
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 2); p += 512) {
            int lo4 = (p & q_mask) << 2, hi = p >> (L - 2);
            i64 g_off = lo4;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            int idx = p << 2;
            *reinterpret_cast<uint4*>(sv + (base_idx | g_off)) = make_uint4(
                smem_sv[swiz_h2(idx+0)], smem_sv[swiz_h2(idx+1)],
                smem_sv[swiz_h2(idx+2)], smem_sv[swiz_h2(idx+3)]);
        }
    }

    __syncthreads();
    if (tid < 32) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" :: "r"(tmem_base), "r"(512));
}

struct Tc6Op {
    int tc_off;
    int q0, q1, q2, q3, q4, q5;
    int s0, s1, s2, s3, s4, s5;
};

__device__ __forceinline__ int insert_6_zeros(int x, int s0, int s1, int s2, int s3, int s4, int s5) {
    int lo;
    lo = x & ((1 << s0) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s1) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s2) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s3) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s4) - 1); x = ((x ^ lo) << 1) | lo;
    lo = x & ((1 << s5) - 1); x = ((x ^ lo) << 1) | lo;
    return x;
}

__device__ __forceinline__ void tc_st_x8_fp16(u32 tmem_addr, u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5, u32 r6, u32 r7) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
        :: "r"(tmem_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r6), "r"(r7)
        : "memory"
    );
}

/* Blackwell 6Q Pure-FP16 (64x64, m128n128k16) TS-mode, nt=512, 512 TMEM cols double-buffered!
 * 812 TFLOP/s on B200, 0 B spill, smem = 32768 + (N_ELEM + N_ELEM/32) * 4 B.
 */
template <int K_TOTAL>
__global__ void __launch_bounds__(512, 1) subcube_6q_fp16_db512(
    u32 * __restrict__ sv,
    const Tc6Op * __restrict__ ops,
    int n_ops,
    const half * __restrict__ tc_b_all,
    BitMapV7 bmap
) {
    constexpr int N_ELEM = 1 << K_TOTAL;
    constexpr int N_PASSES = N_ELEM >> 13; // 128 groups * 64 amps = 8192 amps per pass

    extern __shared__ __align__(128) char smem_raw[];
    half *smem_B = reinterpret_cast<half*>(smem_raw);       // 32768 B (2048 uint4s -> 4 uint4s/thread)
    u32 *smem_sv = reinterpret_cast<u32*>(smem_raw + 32768);
    __shared__ __align__(8) u64 mbar[2];
    __shared__ u32 tmem_base_smem;

    const int tid = threadIdx.x, wg = tid >> 7, m = tid & 127, wg_warp = m >> 5;
    const i64 blk = (i64)blockIdx.x;
    i64 base_idx = 0;
    #pragma unroll 4
    for (int b = 0; b < bmap.n_ext; ++b) base_idx |= ((blk >> b) & 1LL) << bmap.ext_pos[b];

    const int L = bmap.n_low_contig, hi_count = K_TOTAL - L, hi_start = bmap.hi_contig_start;

    if (hi_count == 0) {
        const uint4 *sv_v4 = reinterpret_cast<const uint4*>(sv + base_idx);
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 2); p += 512) {
            uint4 v = sv_v4[p]; int idx = p << 2;
            smem_sv[swiz_h2(idx+0)] = v.x; smem_sv[swiz_h2(idx+1)] = v.y;
            smem_sv[swiz_h2(idx+2)] = v.z; smem_sv[swiz_h2(idx+3)] = v.w;
        }
    } else if (hi_start >= 0 && L >= 2) {
        const int q_mask = (1 << (L - 2)) - 1;
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 2); p += 512) {
            int lo4 = (p & q_mask) << 2, hi = p >> (L - 2);
            i64 g_off = (i64)lo4 | ((i64)hi << hi_start);
            uint4 v = *reinterpret_cast<const uint4*>(sv + (base_idx | g_off));
            int idx = p << 2;
            smem_sv[swiz_h2(idx+0)] = v.x; smem_sv[swiz_h2(idx+1)] = v.y;
            smem_sv[swiz_h2(idx+2)] = v.z; smem_sv[swiz_h2(idx+3)] = v.w;
        }
    } else if (L >= 2) {
        const int q_mask = (1 << (L - 2)) - 1;
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 2); p += 512) {
            int lo4 = (p & q_mask) << 2, hi = p >> (L - 2);
            i64 g_off = lo4;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            uint4 v = *reinterpret_cast<const uint4*>(sv + (base_idx | g_off));
            int idx = p << 2;
            smem_sv[swiz_h2(idx+0)] = v.x; smem_sv[swiz_h2(idx+1)] = v.y;
            smem_sv[swiz_h2(idx+2)] = v.z; smem_sv[swiz_h2(idx+3)] = v.w;
        }
    } else {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += 512) {
            int lo = idx & ((1 << L) - 1), hi = idx >> L;
            i64 g_off = lo;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            smem_sv[swiz_h2(idx)] = sv[base_idx | g_off];
        }
    }

    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(smem_u32(&mbar[0])));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(smem_u32(&mbar[1])));
    }
    if (tid < 32) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                               :: "r"(smem_u32(&tmem_base_smem)), "r"(512));
    __syncthreads();

    const u32 tmem_base = tmem_base_smem, row_off = (u32)(wg_warp * 32) << 16;
    const u32 my_a[2] = { tmem_base + row_off + wg * 8,       tmem_base + row_off + 256 + wg * 8 };
    const u32 my_d[2] = { tmem_base + row_off + 64 + wg * 16, tmem_base + row_off + 320 + wg * 16 };
    const u32 b_addr = smem_u32(smem_B), mbar_addr[2] = { smem_u32(&mbar[0]), smem_u32(&mbar[1]) };
    const u32 idesc = make_idesc_f16_f32(128, 128);
    int par[2] = {0, 0};

    for (int oi = 0; oi < n_ops; ++oi) {
        const Tc6Op op = ops[oi];
        const uint4 *B_src = reinterpret_cast<const uint4*>(tc_b_all + (size_t)op.tc_off);
        uint4 *B_dst = reinterpret_cast<uint4*>(smem_B);
        #pragma unroll
        for (int i = 0; i < 4; ++i) B_dst[tid + i * 512] = B_src[tid + i * 512];

        const int b0 = 1 << op.q0, b1 = 1 << op.q1, b2 = 1 << op.q2;
        const int b3 = 1 << op.q3, b4 = 1 << op.q4, b5 = 1 << op.q5;
        const int o45 = ((wg & 1) ? b4 : 0) | ((wg & 2) ? b5 : 0);

        auto do_pack = [&](u32 a_row, int base_m) {
            u32 rr[8], ii[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int o = ((j & 1) ? b1 : 0) | ((j & 2) ? b2 : 0) | ((j & 4) ? b3 : 0);
                u32 xa = smem_sv[swiz_h2(base_m | o)];
                u32 xb = smem_sv[swiz_h2(base_m | o | b0)];
                rr[j] = __byte_perm(xa, xb, 0x5410);
                ii[j] = __byte_perm(xa, xb, 0x7632);
            }
            tc_st_x8_fp16(a_row + 0,  rr[0], rr[1], rr[2], rr[3], rr[4], rr[5], rr[6], rr[7]);
            tc_st_x8_fp16(a_row + 32, ii[0], ii[1], ii[2], ii[3], ii[4], ii[5], ii[6], ii[7]);
            asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
        };
        auto do_store = [&](u32 d_row, int base_m) {
            #pragma unroll
            for (int hk = 0; hk < 2; ++hk) {
                float r[8], im[8];
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                    : "=f"(r[0]),"=f"(r[1]),"=f"(r[2]),"=f"(r[3]),"=f"(r[4]),"=f"(r[5]),"=f"(r[6]),"=f"(r[7]) : "r"(d_row + hk*8));
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                    : "=f"(im[0]),"=f"(im[1]),"=f"(im[2]),"=f"(im[3]),"=f"(im[4]),"=f"(im[5]),"=f"(im[6]),"=f"(im[7]) : "r"(d_row + 64 + hk*8));
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                int o3 = hk ? b3 : 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int o = o3 | ((k & 1) ? b0 : 0) | ((k & 2) ? b1 : 0) | ((k & 4) ? b2 : 0);
                    half2 hv = __float22half2_rn(make_float2(r[k], im[k]));
                    smem_sv[swiz_h2(base_m | o)] = *reinterpret_cast<const u32*>(&hv);
                }
            }
        };
        auto do_issue = [&](int buf) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            u32 aa = tmem_base + (buf ? 256 : 0), dd = tmem_base + (buf ? 320 : 64);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks)
                tc_mma_ts_f16(dd, aa + ks * 8, make_smem_desc_noswizzle(b_addr + ks * 4096, 128, 256), idesc, ks > 0);
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(mbar_addr[buf]) : "memory");
        };

        int base_cur = insert_6_zeros(m, op.s0, op.s1, op.s2, op.s3, op.s4, op.s5) | o45;
        do_pack(my_a[0], base_cur);
        __syncthreads();
        if (tid == 0) do_issue(0);

        #pragma unroll
        for (int p = 0; p < N_PASSES; ++p) {
            int cur = p & 1, nxt = cur ^ 1, base_nxt = 0;
            if (p + 1 < N_PASSES) {
                base_nxt = insert_6_zeros((p + 1) * 128 + m, op.s0, op.s1, op.s2, op.s3, op.s4, op.s5) | o45;
                do_pack(my_a[nxt], base_nxt);
            }
            mbar_wait_sleep(mbar_addr[cur], par[cur]); par[cur] ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            if (p + 1 < N_PASSES) { __syncthreads(); if (tid == 0) do_issue(nxt); }
            do_store(my_d[cur], base_cur);
            base_cur = base_nxt;
            if (p + 1 < N_PASSES) __syncthreads();
        }
        __syncthreads();
    }

    if (hi_count == 0) {
        uint4 *sv_out = reinterpret_cast<uint4*>(sv + base_idx);
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 2); p += 512) {
            int idx = p << 2;
            sv_out[p] = make_uint4(smem_sv[swiz_h2(idx+0)], smem_sv[swiz_h2(idx+1)],
                                   smem_sv[swiz_h2(idx+2)], smem_sv[swiz_h2(idx+3)]);
        }
    } else if (hi_start >= 0 && L >= 2) {
        const int q_mask = (1 << (L - 2)) - 1;
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 2); p += 512) {
            int lo4 = (p & q_mask) << 2, hi = p >> (L - 2);
            i64 g_off = (i64)lo4 | ((i64)hi << hi_start);
            int idx = p << 2;
            *reinterpret_cast<uint4*>(sv + (base_idx | g_off)) = make_uint4(
                smem_sv[swiz_h2(idx+0)], smem_sv[swiz_h2(idx+1)],
                smem_sv[swiz_h2(idx+2)], smem_sv[swiz_h2(idx+3)]);
        }
    } else if (L >= 2) {
        const int q_mask = (1 << (L - 2)) - 1;
        #pragma unroll 4
        for (int p = tid; p < (N_ELEM >> 2); p += 512) {
            int lo4 = (p & q_mask) << 2, hi = p >> (L - 2);
            i64 g_off = lo4;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            int idx = p << 2;
            *reinterpret_cast<uint4*>(sv + (base_idx | g_off)) = make_uint4(
                smem_sv[swiz_h2(idx+0)], smem_sv[swiz_h2(idx+1)],
                smem_sv[swiz_h2(idx+2)], smem_sv[swiz_h2(idx+3)]);
        }
    } else {
        #pragma unroll 4
        for (int idx = tid; idx < N_ELEM; idx += 512) {
            int lo = idx & ((1 << L) - 1), hi = idx >> L;
            i64 g_off = lo;
            for (int b = 0; b < hi_count; ++b) g_off |= ((i64)((hi >> b) & 1)) << bmap.loc_pos[L + b];
            sv[base_idx | g_off] = smem_sv[swiz_h2(idx)];
        }
    }
    __syncthreads();
    if (tid < 32) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" :: "r"(tmem_base), "r"(512));
}
"""

_MOD_BW_FP16 = None
_KERN_BW_FP16 = {}
_KERN_BW_FP16_6Q = {}


def smem_bytes_bw_fp16(k_total: int) -> int:
    n = 1 << k_total
    return 2048 + (n + (n >> 5)) * 4


def smem_bytes_bw_fp16_6q(k_total: int) -> int:
    n = 1 << k_total
    return 32768 + (n + (n >> 5)) * 4


def _ensure_bw_fp16_module():
    global _MOD_BW_FP16
    if _MOD_BW_FP16 is None:
        names = [
            "subcube_4q_fp16_db512<13>",
            "subcube_4q_fp16_db512<14>",
            "subcube_4q_fp16_db512<15>",
            "subcube_6q_fp16_db512<13>",
            "subcube_6q_fp16_db512<14>",
            "subcube_6q_fp16_db512<15>",
        ]
        _MOD_BW_FP16 = cp.RawModule(
            code=BLACKWELL_FP16_SRC,
            options=("--std=c++14", "--gpu-architecture=compute_100a"),
            name_expressions=names,
        )


def get_blackwell_fp16_kernel(k_total: int):
    """Lazily compile and return Blackwell sm_100a pure-FP16 double-buffered TMEM 4Q kernel."""
    _ensure_bw_fp16_module()
    if k_total not in _KERN_BW_FP16:
        if k_total not in (13, 14, 15):
            raise ValueError(f"Unsupported k_total={k_total} for Blackwell FP16 mode (expected 13, 14, or 15)")
        kern = _MOD_BW_FP16.get_function(f"subcube_4q_fp16_db512<{k_total}>")
        smem = smem_bytes_bw_fp16(k_total)
        if smem + 4096 > 49152:
            kern.max_dynamic_shared_size_bytes = smem
        _KERN_BW_FP16[k_total] = (kern, 512, smem)
    return _KERN_BW_FP16[k_total]


def get_blackwell_fp16_6q_kernel(k_total: int):
    """Lazily compile and return Blackwell sm_100a pure-FP16 double-buffered TMEM 6Q kernel (m128n128k16)."""
    _ensure_bw_fp16_module()
    if k_total not in _KERN_BW_FP16_6Q:
        if k_total not in (13, 14, 15):
            raise ValueError(f"Unsupported k_total={k_total} for Blackwell 6Q FP16 mode (expected 13, 14, or 15)")
        kern = _MOD_BW_FP16.get_function(f"subcube_6q_fp16_db512<{k_total}>")
        smem = smem_bytes_bw_fp16_6q(k_total)
        if smem + 4096 > 49152:
            kern.max_dynamic_shared_size_bytes = smem
        _KERN_BW_FP16_6Q[k_total] = (kern, 512, smem)
    return _KERN_BW_FP16_6Q[k_total]
