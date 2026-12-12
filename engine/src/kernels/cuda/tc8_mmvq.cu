// src/kernels/cuda/tc8_mmvq.cu - dense GEMV for a window of 2..8 tokens on INT8 tensor cores (qwen4-solo).
//
// One n8 tile is the whole window: mma.sync.m16n8k32.s8 with 16 weight rows as A and the window's q8_1 activations as B.
// A warp owns 16 rows; KW warps of a block split the row's K blocks and add their parts through shared memory.  The
// weights go straight from global memory into the A fragments (no shared memory): inside a 32-value block the k order
// is permuted the same way on both operands so that lane tig's values are contiguous bytes, which the dot ignores.
// Measured on an RTX 3060 at 1500 MHz (bench-perf/tc8_bench.cu), us for T = 2 / 4 / 8 against native_mmvq's best:
//   Q5_K 2048 -> 8192   41.7 / 43.8 / 50.7   (39.4 / 57.0 / 96.8)
//   Q8_0 2048 -> 8192   62.8 / -    / 71.9   (59.5 / 83.1 / 145)
// so the table (STRATA_TC8) hands it the windows past the crossing, per type and shape.
#include "strata/kernels/tc8_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::kernels {
namespace {

struct Tc8Q81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Tc8Q81) == 36, "q8_1 block");

__device__ __forceinline__ void tc8_mma(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
#else
    d[0] = d[1] = d[2] = d[3] = 0;
#endif
}

__device__ __forceinline__ void tc8_k4_scale_min(const uint8_t* q, int j, int& sc, int& m) {   // ggml get_scale_min_k4
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// The C fragment (rows g, g+8; tokens 2*tig, 2*tig+1) of every warp summed and written.
template <int KW>
__device__ __forceinline__ void tc8_store(const float (&acc)[4], float* y, int n_out, int T, int r_base, int g, int tig) {
    if constexpr (KW > 1) {
        __shared__ float red[KW][16][8];
        const int warp = threadIdx.x >> 5;
        red[warp][g][2 * tig] = acc[0]; red[warp][g][2 * tig + 1] = acc[1];
        red[warp][g + 8][2 * tig] = acc[2]; red[warp][g + 8][2 * tig + 1] = acc[3];
        __syncthreads();
        for (int i = threadIdx.x; i < 128; i += KW * 32) {
            const int r = i >> 3, t = i & 7;
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < KW; ++w) s += red[w][r][t];
            if (t < T && r_base + r < n_out) y[(size_t) t * n_out + r_base + r] = s;
        }
    } else {
        const int r0 = r_base + g, r1 = r0 + 8, t0 = 2 * tig, t1 = t0 + 1;
        if (r0 < n_out) { if (t0 < T) y[(size_t) t0 * n_out + r0] = acc[0]; if (t1 < T) y[(size_t) t1 * n_out + r0] = acc[1]; }
        if (r1 < n_out) { if (t0 < T) y[(size_t) t0 * n_out + r1] = acc[2]; if (t1 < T) y[(size_t) t1 * n_out + r1] = acc[3]; }
    }
}

// Q5_K: 176-byte superblocks of 256 (d, dmin, 12 scale bytes, qh[32], qs[128]); sub-block b of 32: qs group b/2, nibble
// b&1, high bit b of qh[l].  Lane tig takes values l = 8*tig..8*tig+7 of every sub-block: one 8-byte load per qs group
// and one for qh.  The min term uses the activation block's exact integer sum (the dp4a path's dot2).
template <int KW>
__global__ void __launch_bounds__(KW * 32) tc8_q5k_kernel(const uint8_t* __restrict__ W, const Tc8Q81* __restrict__ x,
                                                          float* __restrict__ y, int n_in, int n_out, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int r_base = blockIdx.x * 16;
    const int nsb = n_in >> 8, nb32 = n_in >> 5;
    const size_t rb = (size_t) nsb * 176;
    const uint8_t* w0 = W + (size_t) min(r_base + g, n_out - 1) * rb;
    const uint8_t* w1 = W + (size_t) min(r_base + g + 8, n_out - 1) * rb;
    const Tc8Q81* xg = x + (size_t) min(g, T - 1) * nb32;
    const Tc8Q81* xa = x + (size_t) min(2 * tig, T - 1) * nb32;
    const Tc8Q81* xb = x + (size_t) min(2 * tig + 1, T - 1) * nb32;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int sb = warp; sb < nsb; sb += KW) {
        const uint8_t* p0 = w0 + (size_t) sb * 176;
        const uint8_t* p1 = w1 + (size_t) sb * 176;
        const uint4 h0 = __ldg(reinterpret_cast<const uint4*>(p0));
        const uint4 h1 = __ldg(reinterpret_cast<const uint4*>(p1));
        const uint2 qh0 = __ldg(reinterpret_cast<const uint2*>(p0 + 16 + 8 * tig));
        const uint2 qh1 = __ldg(reinterpret_cast<const uint2*>(p1 + 16 + 8 * tig));
        uint2 q0[4], q1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q0[j] = __ldg(reinterpret_cast<const uint2*>(p0 + 48 + 32 * j + 8 * tig));
            q1[j] = __ldg(reinterpret_cast<const uint2*>(p1 + 48 + 32 * j + 8 * tig));
        }
        const float2 dm0 = __half22float2(*reinterpret_cast<const half2*>(&h0.x));
        const float2 dm1 = __half22float2(*reinterpret_cast<const half2*>(&h1.x));
        const uint8_t* s0 = reinterpret_cast<const uint8_t*>(&h0) + 4;
        const uint8_t* s1 = reinterpret_cast<const uint8_t*>(&h1) + 4;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int j = b >> 1, sh = 4 * (b & 1);
            const uint32_t a0 = ((q0[j].x >> sh) & 0x0F0F0F0Fu) | (((qh0.x >> b) & 0x01010101u) << 4);
            const uint32_t a2 = ((q0[j].y >> sh) & 0x0F0F0F0Fu) | (((qh0.y >> b) & 0x01010101u) << 4);
            const uint32_t a1 = ((q1[j].x >> sh) & 0x0F0F0F0Fu) | (((qh1.x >> b) & 0x01010101u) << 4);
            const uint32_t a3 = ((q1[j].y >> sh) & 0x0F0F0F0Fu) | (((qh1.y >> b) & 0x01010101u) << 4);
            const int kb = sb * 8 + b;
            const int* xq = reinterpret_cast<const int*>(xg[kb].qs + 8 * tig);
            const int xb0 = __ldg(xq), xb1 = __ldg(xq + 1);
            int d[4];
            tc8_mma(d, a0, a1, a2, a3, (uint32_t) xb0, (uint32_t) xb1);
            int ps = __dp4a(0x01010101, xb0, __dp4a(0x01010101, xb1, 0));   // token g's block sum (its 4 lanes)
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
            const float sa = (float) __shfl_sync(0xffffffffu, ps, 8 * tig);
            const float sbb = (float) __shfl_sync(0xffffffffu, ps, 8 * tig + 4);
            int sc0, m0, sc1, m1;
            tc8_k4_scale_min(s0, b, sc0, m0);
            tc8_k4_scale_min(s1, b, sc1, m1);
            const float da = __low2float(xa[kb].ds), db = __low2float(xb[kb].ds);
            const float ds0 = dm0.x * sc0, ms0 = dm0.y * m0, ds1 = dm1.x * sc1, ms1 = dm1.y * m1;
            acc[0] += da * (ds0 * (float) d[0] - ms0 * sa);
            acc[1] += db * (ds0 * (float) d[1] - ms0 * sbb);
            acc[2] += da * (ds1 * (float) d[2] - ms1 * sa);
            acc[3] += db * (ds1 * (float) d[3] - ms1 * sbb);
        }
    }
    tc8_store<KW>(acc, y, n_out, T, r_base, g, tig);
}

// Q8_0: 34-byte blocks (d, qs[32]).  A pair of blocks is 68 bytes at a 4-aligned offset: words w0 = (d_e, q_e0, q_e1),
// w1..w7 = q_e2..q_e29, w8 = (q_e30, q_e31, d_o), w9..w16 = q_o0..q_o31.  The odd block: lane tig takes q_o[8tig..+7]
// (w9+2tig, w10+2tig).  The even block in an order rotated by 2: lane tig takes q_e[8tig+2 .. 8tig+9 mod 32], words
// w1+2tig and w2+2tig (lane 3: w7 and (q_e30, q_e31, q_e0, q_e1) from w8 and w0); its activation words likewise.
template <int KW, int U>
__global__ void __launch_bounds__(KW * 32) tc8_q80_kernel(const uint8_t* __restrict__ W, const Tc8Q81* __restrict__ x,
                                                          float* __restrict__ y, int n_in, int n_out, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int r_base = blockIdx.x * 16;
    const int nb32 = n_in >> 5, np = nb32 >> 1;
    const size_t rb = (size_t) nb32 * 34;
    const uint8_t* w0p = W + (size_t) min(r_base + g, n_out - 1) * rb;
    const uint8_t* w1p = W + (size_t) min(r_base + g + 8, n_out - 1) * rb;
    const Tc8Q81* xg = x + (size_t) min(g, T - 1) * nb32;
    const Tc8Q81* xa = x + (size_t) min(2 * tig, T - 1) * nb32;
    const Tc8Q81* xb = x + (size_t) min(2 * tig + 1, T - 1) * nb32;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int p0 = warp * np / KW, p1 = (warp + 1) * np / KW;
    const bool l3 = tig == 3;
    for (int pp = p0; pp < p1; pp += U) {
        uint32_t r0[U][6], r1[U][6];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int p = min(pp + u, p1 - 1);
            const uint32_t* b0 = reinterpret_cast<const uint32_t*>(w0p + (size_t) p * 68);
            const uint32_t* b1 = reinterpret_cast<const uint32_t*>(w1p + (size_t) p * 68);
            r0[u][0] = __ldg(b0); r0[u][1] = __ldg(b0 + 8); r0[u][2] = __ldg(b0 + 1 + 2 * tig); r0[u][3] = __ldg(b0 + 2 + 2 * tig);
            r0[u][4] = __ldg(b0 + 9 + 2 * tig); r0[u][5] = __ldg(b0 + 10 + 2 * tig);
            r1[u][0] = __ldg(b1); r1[u][1] = __ldg(b1 + 8); r1[u][2] = __ldg(b1 + 1 + 2 * tig); r1[u][3] = __ldg(b1 + 2 + 2 * tig);
            r1[u][4] = __ldg(b1 + 9 + 2 * tig); r1[u][5] = __ldg(b1 + 10 + 2 * tig);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (pp + u >= p1) break;
            const int ke = 2 * (pp + u), ko = ke + 1;
            {   // even block
                const uint32_t a2 = l3 ? __byte_perm(r0[u][1], r0[u][0], 0x7610) : r0[u][3];
                const uint32_t a3 = l3 ? __byte_perm(r1[u][1], r1[u][0], 0x7610) : r1[u][3];
                const uint32_t* X = reinterpret_cast<const uint32_t*>(xg[ke].qs);
                const uint32_t x0 = __ldg(X + 2 * tig), x1 = __ldg(X + 2 * tig + 1), x2 = __ldg(X + ((2 * tig + 2) & 7));
                int d[4];
                tc8_mma(d, r0[u][2], r1[u][2], a2, a3, __byte_perm(x0, x1, 0x5432), __byte_perm(x1, x2, 0x5432));
                const float d0 = __half2float(__ushort_as_half((unsigned short) (r0[u][0] & 0xFFFFu)));
                const float d1 = __half2float(__ushort_as_half((unsigned short) (r1[u][0] & 0xFFFFu)));
                const float da = __low2float(xa[ke].ds), db = __low2float(xb[ke].ds);
                acc[0] += d0 * da * (float) d[0];
                acc[1] += d0 * db * (float) d[1];
                acc[2] += d1 * da * (float) d[2];
                acc[3] += d1 * db * (float) d[3];
            }
            {   // odd block
                const uint32_t* X = reinterpret_cast<const uint32_t*>(xg[ko].qs);
                int d[4];
                tc8_mma(d, r0[u][4], r1[u][4], r0[u][5], r1[u][5], __ldg(X + 2 * tig), __ldg(X + 2 * tig + 1));
                const float d0 = __half2float(__ushort_as_half((unsigned short) (r0[u][1] >> 16)));
                const float d1 = __half2float(__ushort_as_half((unsigned short) (r1[u][1] >> 16)));
                const float da = __low2float(xa[ko].ds), db = __low2float(xb[ko].ds);
                acc[0] += d0 * da * (float) d[0];
                acc[1] += d0 * db * (float) d[1];
                acc[2] += d1 * da * (float) d[2];
                acc[3] += d1 * db * (float) d[3];
            }
        }
    }
    tc8_store<KW>(acc, y, n_out, T, r_base, g, tig);
}

__device__ __forceinline__ void tc8_mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a0), "r"(a1), "r"(b0), "r"(0));
#else
    d[0] = d[1] = d[2] = d[3] = 0;
#endif
}
// 4 bytes at a 4-aligned address, or (MIS) at 2 mod 4 from the two aligned words around it
template <bool MIS>
__device__ __forceinline__ uint32_t tc8_ld32m(const uint8_t* p) {
    if constexpr (MIS) {
        const uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(p - 2)), hi = __ldg(reinterpret_cast<const uint32_t*>(p + 2));
        return __funnelshift_r(lo, hi, 16);
    } else {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
}
// Q6_K: 210-byte superblocks (ql[128], qh[64], int8 scales[16], d); a scale per 16 values, so two m16n8k16 per 32-value
// activation block.  Lane tig takes values 16h + 4tig .. +3 of each half h.  Odd superblocks start at 2 mod 4 (MIS).
template <bool MIS>
__device__ __forceinline__ void tc8_q6k_sb(const uint8_t* p0, const uint8_t* p1, const Tc8Q81* xg, const Tc8Q81* xa,
                                           const Tc8Q81* xb, int kb0, int tig, float (&acc)[4]) {
    uint32_t L0[2][4], L1[2][4], H0[2][2], H1[2][2];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            L0[n][m] = tc8_ld32m<MIS>(p0 + 64 * n + 16 * m + 4 * tig);
            L1[n][m] = tc8_ld32m<MIS>(p1 + 64 * n + 16 * m + 4 * tig);
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            H0[n][m] = tc8_ld32m<MIS>(p0 + 128 + 32 * n + 16 * m + 4 * tig);
            H1[n][m] = tc8_ld32m<MIS>(p1 + 128 + 32 * n + 16 * m + 4 * tig);
        }
    }
    uint32_t S0[4], S1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { S0[i] = tc8_ld32m<MIS>(p0 + 192 + 4 * i); S1[i] = tc8_ld32m<MIS>(p1 + 192 + 4 * i); }
    const float d0 = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(p0 + 208))));
    const float d1 = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(p1 + 208))));
    const int8_t* sc0 = reinterpret_cast<const int8_t*>(S0);
    const int8_t* sc1 = reinterpret_cast<const int8_t*>(S1);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {   // ggml's q1..q4 of the half: values 32j..32j+31 of it
            const int kb = kb0 + 4 * n + j;
            const float da = __low2float(xa[kb].ds), db = __low2float(xb[kb].ds);
            const int* xq = reinterpret_cast<const int*>(xg[kb].qs);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lm = (j & 1) * 2 + h;   // q1/q3 read ql[l] (word h), q2/q4 ql[l + 32] (word 2 + h)
                const int sh = (j >> 1) * 4;      // q3/q4: the high nibble
                const uint32_t lo0 = (L0[n][lm] >> sh) & 0x0F0F0F0Fu, lo1 = (L1[n][lm] >> sh) & 0x0F0F0F0Fu;
                const uint32_t hi0 = ((H0[n][h] >> (2 * j)) & 0x03030303u) << 4, hi1 = ((H1[n][h] >> (2 * j)) & 0x03030303u) << 4;
                int d[4];
                tc8_mma16(d, __vsubss4(lo0 | hi0, 0x20202020u), __vsubss4(lo1 | hi1, 0x20202020u), (uint32_t) __ldg(xq + 4 * h + tig));
                const int si = 8 * n + 2 * j + h;
                const float s0 = d0 * (float) sc0[si], s1 = d1 * (float) sc1[si];
                acc[0] += s0 * da * (float) d[0];
                acc[1] += s0 * db * (float) d[1];
                acc[2] += s1 * da * (float) d[2];
                acc[3] += s1 * db * (float) d[3];
            }
        }
    }
}
template <int KW>
__global__ void __launch_bounds__(KW * 32) tc8_q6k_kernel(const uint8_t* __restrict__ W, const Tc8Q81* __restrict__ x,
                                                          float* __restrict__ y, int n_in, int n_out, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int r_base = blockIdx.x * 16;
    const int nsb = n_in >> 8, nb32 = n_in >> 5;
    const size_t rb = (size_t) nsb * 210;
    const uint8_t* w0 = W + (size_t) min(r_base + g, n_out - 1) * rb;
    const uint8_t* w1 = W + (size_t) min(r_base + g + 8, n_out - 1) * rb;
    const Tc8Q81* xg = x + (size_t) min(g, T - 1) * nb32;
    const Tc8Q81* xa = x + (size_t) min(2 * tig, T - 1) * nb32;
    const Tc8Q81* xb = x + (size_t) min(2 * tig + 1, T - 1) * nb32;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int sb = warp; sb < nsb; sb += KW) {
        const uint8_t* p0 = w0 + (size_t) sb * 210;
        const uint8_t* p1 = w1 + (size_t) sb * 210;
        if ((((uintptr_t) p0) & 3) == 0) tc8_q6k_sb<false>(p0, p1, xg, xa, xb, sb * 8, tig, acc);
        else tc8_q6k_sb<true>(p0, p1, xg, xa, xb, sb * 8, tig, acc);   // (rows are 2-aligned at least: p0, p1 alike)
    }
    tc8_store<KW>(acc, y, n_out, T, r_base, g, tig);
}

struct Tc8Rule { int type, n_out, min_t; };

const std::vector<Tc8Rule>& tc8_rules() {
    static const std::vector<Tc8Rule> v = [] {
        std::vector<Tc8Rule> out;
        const char* e = std::getenv("STRATA_TC8");
        if (e == nullptr) return out;
        const char* p = e;
        while (*p) {
            Tc8Rule r{};
            int used = 0;
            if (std::sscanf(p, "%d:%d:%d%n", &r.type, &r.n_out, &r.min_t, &used) == 3) out.push_back(r);
            const char* semi = std::strchr(p, ';');
            if (semi == nullptr) break;
            p = semi + 1;
        }
        return out;
    }();
    return v;
}

bool tc8_arch_ok() {
    static const bool ok = [] {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return major >= 8;
    }();
    return ok;
}

}  // namespace

bool tc8_wants(int ggml_type, int ncols, int n_out) {
    if (ncols < 2 || ncols > 8 || (ggml_type != 13 && ggml_type != 8 && ggml_type != 14)) return false;
    const auto& rules = tc8_rules();
    if (rules.empty() || !tc8_arch_ok()) return false;
    for (const Tc8Rule& r : rules)
        if (r.type == ggml_type && (r.n_out == 0 || r.n_out == n_out)) return ncols >= r.min_t;
    return false;
}

bool tc8_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
              void* stream) {
    if (!tc8_wants(ggml_type, ncols, n_out) || n_out <= 0) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Tc8Q81*>(x_q8_1);
    const unsigned grid = (unsigned) ((n_out + 15) / 16);
    if (ggml_type == 13) {
        if (n_in % 256 != 0 || ((uintptr_t) w & 15) != 0 || ((uintptr_t) x & 3) != 0) return false;
        if (n_in >= 2048) tc8_q5k_kernel<8><<<grid, 256, 0, s>>>(w, x, y, n_in, n_out, ncols);
        else tc8_q5k_kernel<1><<<grid, 32, 0, s>>>(w, x, y, n_in, n_out, ncols);
    } else if (ggml_type == 14) {   // KW 4: 1.27-1.32 ms on the 2048 x 248320 head at 1..8 columns (dp4a: 1.41 at 2, 2.85 at 8)
        if (n_in % 256 != 0 || ((uintptr_t) w & 1) != 0 || ((uintptr_t) x & 3) != 0) return false;
        tc8_q6k_kernel<4><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out, ncols);
    } else {
        if (n_in % 64 != 0 || ((uintptr_t) w & 3) != 0 || ((uintptr_t) x & 3) != 0) return false;
        if (n_in >= 1024) tc8_q80_kernel<8, 4><<<grid, 256, 0, s>>>(w, x, y, n_in, n_out, ncols);
        else tc8_q80_kernel<4, 2><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out, ncols);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::kernels
