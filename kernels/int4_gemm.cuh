/**
 * int4_gemm.cuh — weight-only INT4 projections (S6), namespace w4.
 *
 *     y[B, out] = x[B, in] · W^T      W in 4 bits, x / y in fp16, fp32 accumulate
 *
 * ── Quantization (tools/export_weights.py --int4) ────────────────────────────
 * Asymmetric, group 32 along `in`, (scale, min) chosen per group by an error
 * search (clip grid + least-squares refit) at export time:
 *     w ≈ q * scale + min,   q in [0, 15],   (scale, min) one half2 per group
 *   sm : half2 [out, in/32]
 *   q  : uint32 [out * in / 8], in the MMA-TILED order below
 * 5.0 bits / weight: Llama-3.2-3B goes 6.4 GB -> 2.0 GB, the size of llama.cpp
 * Q4_K_M. Group 128 (4.25 bits) was the first format: wikitext-2 PPL of 3B
 * went 10.90 -> 12.29 (+12.7%); group 32 + search gives 11.35 (+4.2%;
 * Q4_K_M: 11.22, +3.0%). The kernel takes any group of 16..64 (kGroup).
 *
 * ── Why a tiled layout (the design that failed first) ────────────────────────
 * Version 1 stored W row-major, dequantized 64x128 tiles into shared memory and
 * ran WMMA. Correct, but on Orin it moved only ~40 GB/s of the ~100 available:
 * every weight was written to and read back from shared memory (~13 GB of smem
 * traffic per 3B decode step), which on 8 SMs costs more than the DRAM read it
 * was supposed to save. So weights now never touch shared memory: each thread
 * loads exactly the 8 nibbles its mma.sync A-fragment needs, dequantizes them
 * in registers, and issues the MMA.
 *
 * mma.sync.m16n8k16 A fragment (row-major 16x16, f16), lane = 4*g + t:
 *     a0 = (row g,   k 2t..2t+1)     a1 = (row g+8, k 2t..2t+1)
 *     a2 = (row g,   k 2t+8..+9)     a3 = (row g+8, k 2t+8..+9)
 * Those 8 values are one uint32. For element (r, k):
 *     mtile = r/16, rr = r%16, g = rr%8, rowhalf = rr/8
 *     kq = k/64, kr = (k/16)%4, kk = k%16, khalf = kk/8, t = (kk%8)/2, e = kk%2
 *     word  = ((mtile*KQ + kq)*32 + 4g + t)*4 + kr          KQ = in/64
 *     slot  = (rowhalf + 2*khalf) + 4*e                     nibble at bits 4*slot
 * so a warp's 32 lanes x uint4 (4 k-tiles) = 512 contiguous bytes per load,
 * and register j = rowhalf + 2*khalf decodes as the half2 (slot j, slot j+4).
 *
 * ── Decoding: the fp16 magic number ──────────────────────────────────────────
 * OR-ing a nibble into the mantissa of 1024.0 (0x6400) gives exactly 1024 + q:
 *     half2(((v >> 4j) & 0x000F000F) | 0x64006400) - 1024 = (q_slot j, q_slot j+4)
 * then one HFMA2 applies (scale, min). Subtract BEFORE scaling: (1024+q)*s -
 * 1024*s cancels catastrophically in fp16 (error ~ s/2, half a quant step).
 *
 * ── Work split ───────────────────────────────────────────────────────────────
 * A warp owns MT m-tiles (16 rows each) and a K range; the B fragments of x
 * (loaded once per k-tile) are reused across all MT m-tiles. Split-K over K
 * keeps >= 16 warps per SM on small matrices (k/v projections); partials are
 * summed by a reduce kernel. B > 64 (prefill chunks) runs in 64-column slices:
 * prefill is compute-bound, and re-decoding the weights per slice is cheaper
 * than materializing an fp16 copy (an extra 2x weight-size write + read).
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace w4 {

constexpr int kGroup   = 32;    // weights per (scale, min); 16, 32 or 64
constexpr int kKQ      = 64;    // k per uint4 load (4 k-tiles of 16)
constexpr int kGPQ     = kKQ / kGroup;   // groups per k-quad
static_assert(kKQ % kGroup == 0 && kGroup % 16 == 0, "group must divide a k-quad");
constexpr int kWarps   = 4;     // warps per block
constexpr int kMaxB    = 64;    // columns per launch

/// Host/device: position of element (r, k) in the tiled layout.
__host__ __device__ inline void locate(int r, int k, int in, size_t& word, int& shift) {
    const int mtile = r / 16, rr = r % 16, g = rr % 8, rowhalf = rr / 8;
    const int kq = k / 64, kr = (k / 16) % 4, kk = k % 16;
    const int khalf = kk / 8, t = (kk % 8) / 2, e = kk % 2;
    word  = (((size_t)mtile * (in / 64) + kq) * 32 + 4 * g + t) * 4 + kr;
    shift = 4 * ((rowhalf + 2 * khalf) + 4 * e);
}

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

__device__ __forceinline__ void mma16816(float c[4], const uint32_t a[4],
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/// One packed word -> the 4 A-fragment registers. Registers 0,2 are row g,
/// registers 1,3 row g+8, so each row has its own (scale, min).
__device__ __forceinline__ void dequant_frag(uint32_t v, __half2 sc_lo, __half2 mn_lo,
                                             __half2 sc_hi, __half2 mn_hi, uint32_t a[4]) {
    const __half2 k1024 = __half2half2(__ushort_as_half(0x6400));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t bits = ((v >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
        const __half2 q = __hsub2(*reinterpret_cast<const __half2*>(&bits), k1024);
        a[j] = h2u(__hfma2(q, (j & 1) ? sc_hi : sc_lo, (j & 1) ? mn_hi : mn_lo));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// y[B, out] (or fp32 split-K partials) for B <= 8*NT8.
// Grid: ceil(n_mg * S / kWarps) blocks of kWarps warps; warp -> (m-group, split).
// ─────────────────────────────────────────────────────────────────────────────
template <int NT8, int MT>
__global__ void __launch_bounds__(kWarps * 32)
gemm_w4_mma(const uint4*   __restrict__ q,      // tiled, uint4 = one lane's k-quad
            const __half2* __restrict__ sm,     // [out, in/kGroup]
            const __half*  __restrict__ x,      // [B, in]
            __half*        __restrict__ y,      // [B, out]        (S == 1)
            float*         __restrict__ part,   // [S, B, out]     (S > 1)
            int out, int in, int B, int n_mg, int S, int kq_per_split) {
    const int lane = threadIdx.x & 31;
    const int gw   = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (gw >= n_mg * S) return;
    const int mg = gw % n_mg, split = gw / n_mg;

    const int KQ  = in / kKQ;
    const int G   = in / kGroup;
    const int kq0 = split * kq_per_split;
    const int kq1 = min(kq0 + kq_per_split, KQ);
    const int g = lane >> 2, t = lane & 3;
    const int n_mtiles = out / 16;

    int mtile[MT];
    bool live[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        mtile[i] = mg * MT + i;
        live[i]  = mtile[i] < n_mtiles;
    }

    float acc[MT][NT8][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int n = 0; n < NT8; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][n][c] = 0.f;

    // Weights AND their (scale, min) are prefetched one k-quad ahead: on Orin a
    // DRAM round trip is ~1 us, and an unprefetched scale load stalled every
    // iteration behind its own latency.
    const __half2* srow[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i)
        srow[i] = sm + (size_t)(live[i] ? mtile[i] * 16 + g : 0) * G;

    // (scale, min) of rows g and g+8 for the kGPQ groups of one k-quad.
    uint4 w[MT];
    __half2 lo_n[MT][kGPQ], hi_n[MT][kGPQ];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        w[i] = live[i] ? q[((size_t)mtile[i] * KQ + kq0) * 32 + lane] : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int j = 0; j < kGPQ; ++j) {
            lo_n[i][j] = srow[i][kq0 * kGPQ + j];
            hi_n[i][j] = srow[i][8 * G + kq0 * kGPQ + j];
        }
    }

    for (int kq = kq0; kq < kq1; ++kq) {
        uint4 cur[MT];
        __half2 lo[MT][kGPQ], hi[MT][kGPQ];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            cur[i] = w[i];
#pragma unroll
            for (int j = 0; j < kGPQ; ++j) { lo[i][j] = lo_n[i][j]; hi[i][j] = hi_n[i][j]; }
        }
        if (kq + 1 < kq1) {                                   // prefetch next quad
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                if (live[i]) w[i] = q[((size_t)mtile[i] * KQ + kq + 1) * 32 + lane];
#pragma unroll
                for (int j = 0; j < kGPQ; ++j) {
                    lo_n[i][j] = srow[i][(kq + 1) * kGPQ + j];
                    hi_n[i][j] = srow[i][8 * G + (kq + 1) * kGPQ + j];
                }
            }
        }

#pragma unroll
        for (int kr = 0; kr < 4; ++kr) {
            const int k0 = kq * kKQ + kr * 16;
            uint32_t b0[NT8], b1[NT8];
#pragma unroll
            for (int n = 0; n < NT8; ++n) {
                const int col = n * 8 + g;
                if (col < B) {
                    const __half* xp = x + (size_t)col * in + k0 + 2 * t;
                    b0[n] = __ldg(reinterpret_cast<const unsigned int*>(xp));
                    b1[n] = __ldg(reinterpret_cast<const unsigned int*>(xp + 8));
                } else {
                    b0[n] = b1[n] = 0u;
                }
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const uint32_t v = kr == 0 ? cur[i].x : kr == 1 ? cur[i].y
                                 : kr == 2 ? cur[i].z : cur[i].w;
                const int j = kr * 16 / kGroup;               // group within the quad
                uint32_t a[4];
                dequant_frag(v, __half2half2(__low2half(lo[i][j])), __half2half2(__high2half(lo[i][j])),
                             __half2half2(__low2half(hi[i][j])), __half2half2(__high2half(hi[i][j])), a);
#pragma unroll
                for (int n = 0; n < NT8; ++n) mma16816(acc[i][n], a, b0[n], b1[n]);
            }
        }
    }

    // C fragment: c0,c1 = (row g, cols 2t, 2t+1); c2,c3 = (row g+8, same cols).
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        if (!live[i]) continue;
        const int r0 = mtile[i] * 16 + g;
#pragma unroll
        for (int n = 0; n < NT8; ++n) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = n * 8 + 2 * t + (c & 1);
                const int row = r0 + (c >> 1) * 8;
                if (col >= B) continue;
                if (part) part[((size_t)split * B + col) * out + row] = acc[i][n][c];
                else      y[(size_t)col * out + row] = __float2half(acc[i][n][c]);
            }
        }
    }
}

/// y[i] = sum over S splits of part[s][i]   (i over B*out)
__global__ void splitk_reduce(const float* __restrict__ part, __half* __restrict__ y,
                              int n, int S) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float a = 0.f;
        for (int s = 0; s < S; ++s) a += part[(size_t)s * n + i];
        y[i] = __float2half(a);
    }
}

/// Dequantize the whole matrix to fp16 row-major [out, in]. Tests only: the
/// serving path never materializes fp16 weights.
__global__ void dequant_matrix(const uint32_t* __restrict__ q, const __half2* __restrict__ sm,
                               __half* __restrict__ w, int out, int in) {
    const size_t n = (size_t)out * in;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / in), k = (int)(i % in);
        size_t word; int shift;
        locate(r, k, in, word, shift);
        const float qv = (float)((q[word] >> shift) & 0xF);
        const __half2 s2 = sm[(size_t)r * (in / kGroup) + k / kGroup];
        w[i] = __hfma(__float2half(qv), __low2half(s2), __high2half(s2));
    }
}

/// Embedding gather from the int4 table: x[t, :] = dequant(W[ids[t], :]).
__global__ void embed_gather(const uint32_t* __restrict__ q, const __half2* __restrict__ sm,
                             const int* __restrict__ ids, __half* __restrict__ x, int hidden) {
    const int tok = blockIdx.x;
    const int r = ids[tok];
    for (int k = threadIdx.x; k < hidden; k += blockDim.x) {
        size_t word; int shift;
        locate(r, k, hidden, word, shift);
        const float qv = (float)((q[word] >> shift) & 0xF);
        const __half2 s2 = sm[(size_t)r * (hidden / kGroup) + k / kGroup];
        x[(size_t)tok * hidden + k] = __hfma(__float2half(qv), __low2half(s2), __high2half(s2));
    }
}

// ── Launch ───────────────────────────────────────────────────────────────────
inline int num_sms() {
    static int n = 0;
    if (!n) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        if (n <= 0) n = 8;
    }
    return n;
}

/// Grow-only fp32 workspace for split-K partials. Grows during warm-up (the
/// first steps hit the largest shapes) and then never allocates again. Shared
/// by every GEMM: they run one at a time on the stream.
inline float* splitk_workspace(size_t floats) {
    static float* ws = nullptr;
    static size_t cap = 0;
    if (floats > cap) {
        if (ws) { cudaDeviceSynchronize(); cudaFree(ws); }
        if (cudaMalloc(&ws, floats * sizeof(float)) != cudaSuccess)
            throw std::runtime_error("w4: split-K workspace allocation failed");
        cap = floats;
    }
    return ws;
}

template <int NT8, int MT>
inline void launch_t(const uint32_t* q, const __half2* sm, const __half* x, __half* y,
                     int out, int in, int B, cudaStream_t s) {
    const int n_mg = (out / 16 + MT - 1) / MT;
    const int KQ   = in / kKQ;
#ifndef W4_WARPS_PER_SM
#define W4_WARPS_PER_SM 32     // swept 16/32/48 on Orin: 32 best at B <= 3
#endif
    const int target = W4_WARPS_PER_SM * num_sms();        // warps in flight
    int S = n_mg >= target ? 1 : (target + n_mg - 1) / n_mg;
    S = std::min(std::min(S, KQ), 16);
    const int kps = (KQ + S - 1) / S;
    S = (KQ + kps - 1) / kps;                              // no empty splits
    float* part = S > 1 ? splitk_workspace((size_t)S * B * out) : nullptr;
    const int blocks = (n_mg * S + kWarps - 1) / kWarps;
    gemm_w4_mma<NT8, MT><<<blocks, kWarps * 32, 0, s>>>(
        reinterpret_cast<const uint4*>(q), sm, x, y, part, out, in, B, n_mg, S, kps);
    if (S > 1) {
        const int n = B * out;
        splitk_reduce<<<std::min((n + 255) / 256, 1024), 256, 0, s>>>(part, y, n, S);
    }
}

inline void launch(const uint32_t* q, const __half2* sm, const __half* x, __half* y,
                   int out, int in, int B, cudaStream_t s) {
    // Fewer m-tiles per warp as B grows: accumulators are MT*NT8*4 floats.
    switch ((B + 7) / 8) {
        case 1:  launch_t<1, 4>(q, sm, x, y, out, in, B, s); break;
        case 2:  launch_t<2, 4>(q, sm, x, y, out, in, B, s); break;
        case 3:  launch_t<3, 2>(q, sm, x, y, out, in, B, s); break;
        case 4:  launch_t<4, 2>(q, sm, x, y, out, in, B, s); break;
        case 5:
        case 6:  launch_t<6, 2>(q, sm, x, y, out, in, B, s); break;
        default: launch_t<8, 1>(q, sm, x, y, out, in, B, s); break;
    }
}

inline void check_shape(int out, int in) {
    if (out % 16 || in % kKQ)
        throw std::runtime_error("w4: out must be a multiple of 16, in of 64");
}

/// y[B, out] = x[B, in] · W^T on `s`. Any B: slices of 64 columns.
inline void gemm(const uint32_t* q, const __half2* sm, const __half* x, __half* y,
                 int out, int in, int B, cudaStream_t s) {
    if (B <= 0) return;
    check_shape(out, in);
    for (int b0 = 0; b0 < B; b0 += kMaxB)
        launch(q, sm, x + (size_t)b0 * in, y + (size_t)b0 * out, out, in,
               std::min(kMaxB, B - b0), s);
}

inline void embed(const uint32_t* q, const __half2* sm, const int* ids, __half* x,
                  int n, int hidden, cudaStream_t s) {
    if (n > 0) embed_gather<<<n, 256, 0, s>>>(q, sm, ids, x, hidden);
}

}  // namespace w4
