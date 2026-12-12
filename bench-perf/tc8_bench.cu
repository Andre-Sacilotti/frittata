// tc8_bench.cu - prototype: dense GEMV for a window of 1..8 tokens on INT8 tensor cores (mma.m16n8k32), the weights
// read straight into the A fragments (no shared memory), one n8 tile = the window.  A warp owns 16 rows; KW warps of a
// block split the row's K blocks and add their parts at the end.  The k order inside a 32-value block is permuted the
// same way on both sides (thread tig takes values 8*tig..8*tig+7: contiguous bytes), which the dot product ignores.
//     tc8_bench q5k|q8_0 n_in n_out T [L=40] [reps=30] [KW=4]
// Prints the time per call and the largest difference against native_mmvq's output (the engine's dp4a path).
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;

struct Q81 { half2 ds; int8_t qs[32]; };

__device__ __forceinline__ void mma16832(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void k4_scale_min(const uint8_t* q, int j, int& sc, int& m) {   // ggml get_scale_min_k4
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <int KW>
__device__ __forceinline__ void tc8_store(float (&acc)[4], float* y, int n_out, int T, int r_base, int g, int tig) {
    __shared__ float red[KW][16][8];
    const int warp = threadIdx.x >> 5;
    if constexpr (KW > 1) {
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

// Q5_K: 176-byte superblocks of 256 (d, dmin, 12 scale bytes, qh[32], qs[128]); sub-block b of 32 values: qs group b/2,
// nibble b&1, high bit b of qh[l].  Thread tig: values l = 8*tig..8*tig+7 of every sub-block (qs and qh: one 8-byte
// load each per group).
template <int KW>
__global__ void __launch_bounds__(KW * 32) tc8_q5k_kernel(const uint8_t* __restrict__ W, const Q81* __restrict__ x,
                                                          float* __restrict__ y, int n_in, int n_out, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int r_base = blockIdx.x * 16;
    const int nsb = n_in >> 8, nb32 = n_in >> 5;
    const size_t rb = (size_t) nsb * 176;
    const uint8_t* w0 = W + (size_t) min(r_base + g, n_out - 1) * rb;
    const uint8_t* w1 = W + (size_t) min(r_base + g + 8, n_out - 1) * rb;
    const Q81* xg = x + (size_t) min(g, T - 1) * nb32;
    const Q81* xa = x + (size_t) min(2 * tig, T - 1) * nb32;
    const Q81* xb = x + (size_t) min(2 * tig + 1, T - 1) * nb32;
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
            mma16832(d, a0, a1, a2, a3, xb0, xb1);
            // the block's integer sum for token g (4 lanes of a group), then for this lane's tokens 2*tig, 2*tig+1
            int ps = __dp4a(0x01010101, xb0, __dp4a(0x01010101, xb1, 0));
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
            const float sa = (float) __shfl_sync(0xffffffffu, ps, 8 * tig), sbb = (float) __shfl_sync(0xffffffffu, ps, 8 * tig + 4);
            int sc0, m0, sc1, m1;
            k4_scale_min(s0, b, sc0, m0);
            k4_scale_min(s1, b, sc1, m1);
            const float2 da = __half22float2(xa[kb].ds), db = __half22float2(xb[kb].ds);
            const float ds0 = dm0.x * sc0, ms0 = dm0.y * m0, ds1 = dm1.x * sc1, ms1 = dm1.y * m1;
            acc[0] += da.x * (ds0 * (float) d[0] - ms0 * sa);
            acc[1] += db.x * (ds0 * (float) d[1] - ms0 * sbb);
            acc[2] += da.x * (ds1 * (float) d[2] - ms1 * sa);
            acc[3] += db.x * (ds1 * (float) d[3] - ms1 * sbb);
        }
    }
    tc8_store<KW>(acc, y, n_out, T, r_base, g, tig);
}

// Q8_0: 34-byte blocks (d, qs[32]).  A pair of blocks is 68 bytes at a 4-aligned offset: words w0 = (d_e, q_e0, q_e1),
// w1..w7 = q_e2..q_e29, w8 = (q_e30, q_e31, d_o), w9..w16 = q_o0..q_o31.  The odd block: lane tig takes q_o[8tig..8tig+7]
// (w9+2tig, w10+2tig).  The even block in an order rotated by 2: lane tig takes q_e[8tig+2 .. 8tig+9 mod 32], words
// w1+2tig and w2+2tig (lane 3: w7 and (q_e30, q_e31, q_e0, q_e1) from w8 and w0); its activation words likewise.
template <int KW, int U>
__global__ void __launch_bounds__(KW * 32) tc8_q80_kernel(const uint8_t* __restrict__ W, const Q81* __restrict__ x,
                                                          float* __restrict__ y, int n_in, int n_out, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int r_base = blockIdx.x * 16;
    const int nb32 = n_in >> 5, np = nb32 >> 1;
    const size_t rb = (size_t) nb32 * 34;
    const uint8_t* w0p = W + (size_t) min(r_base + g, n_out - 1) * rb;
    const uint8_t* w1p = W + (size_t) min(r_base + g + 8, n_out - 1) * rb;
    const Q81* xg = x + (size_t) min(g, T - 1) * nb32;
    const Q81* xa = x + (size_t) min(2 * tig, T - 1) * nb32;
    const Q81* xb = x + (size_t) min(2 * tig + 1, T - 1) * nb32;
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
            // even block
            {
                const uint32_t a0 = r0[u][2], a1 = r1[u][2];
                const uint32_t a2 = l3 ? __byte_perm(r0[u][1], r0[u][0], 0x7610) : r0[u][3];
                const uint32_t a3 = l3 ? __byte_perm(r1[u][1], r1[u][0], 0x7610) : r1[u][3];
                const uint32_t* X = reinterpret_cast<const uint32_t*>(xg[ke].qs);
                const uint32_t x0 = __ldg(X + 2 * tig), x1 = __ldg(X + 2 * tig + 1), x2 = __ldg(X + ((2 * tig + 2) & 7));
                int d[4];
                mma16832(d, a0, a1, a2, a3, __byte_perm(x0, x1, 0x5432), __byte_perm(x1, x2, 0x5432));
                const float d0 = __half2float(__ushort_as_half((unsigned short) (r0[u][0] & 0xFFFFu)));
                const float d1 = __half2float(__ushort_as_half((unsigned short) (r1[u][0] & 0xFFFFu)));
                const float da = __low2float(xa[ke].ds), db = __low2float(xb[ke].ds);
                acc[0] += d0 * da * (float) d[0];
                acc[1] += d0 * db * (float) d[1];
                acc[2] += d1 * da * (float) d[2];
                acc[3] += d1 * db * (float) d[3];
            }
            // odd block
            {
                const uint32_t* X = reinterpret_cast<const uint32_t*>(xg[ko].qs);
                int d[4];
                mma16832(d, r0[u][4], r1[u][4], r0[u][5], r1[u][5], __ldg(X + 2 * tig), __ldg(X + 2 * tig + 1));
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

__device__ __forceinline__ void mma16816(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}
// 4 bytes at a 2- or 4-aligned address (MIS: the superblock starts at 2 mod 4)
template <bool MIS>
__device__ __forceinline__ uint32_t ld32m(const uint8_t* p) {
    if constexpr (MIS) {
        const uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(p - 2)), hi = __ldg(reinterpret_cast<const uint32_t*>(p + 2));
        return __funnelshift_r(lo, hi, 16);
    } else {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
}
// Q6_K: 210-byte superblocks (ql[128], qh[64], int8 scales[16], d); scales per 16 values, so two m16n8k16 per 32-value
// activation block.  Lane tig takes values 16h + 4tig .. +3 of each half h.  Odd superblocks start at 2 mod 4.
template <bool MIS>
__device__ __forceinline__ void q6k_sb(const uint8_t* p0, const uint8_t* p1, const Q81* xg, const Q81* xa, const Q81* xb,
                                       int kb0, int tig, float (&acc)[4]) {
    uint32_t L0[2][4], L1[2][4], H0[2][2], H1[2][2];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int m = 0; m < 4; ++m) { L0[n][m] = ld32m<MIS>(p0 + 64 * n + 16 * m + 4 * tig); L1[n][m] = ld32m<MIS>(p1 + 64 * n + 16 * m + 4 * tig); }
#pragma unroll
        for (int m = 0; m < 2; ++m) { H0[n][m] = ld32m<MIS>(p0 + 128 + 32 * n + 16 * m + 4 * tig); H1[n][m] = ld32m<MIS>(p1 + 128 + 32 * n + 16 * m + 4 * tig); }
    }
    uint32_t S0[4], S1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { S0[i] = ld32m<MIS>(p0 + 192 + 4 * i); S1[i] = ld32m<MIS>(p1 + 192 + 4 * i); }
    const float d0 = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(p0 + 208))));
    const float d1 = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(p1 + 208))));
    const int8_t* sc0 = reinterpret_cast<const int8_t*>(S0);
    const int8_t* sc1 = reinterpret_cast<const int8_t*>(S1);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kb = kb0 + 4 * n + j;
            const float da = __low2float(xa[kb].ds), db = __low2float(xb[kb].ds);
            const int* xq = reinterpret_cast<const int*>(xg[kb].qs);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lm = (j & 1) * 2 + h;          // ql word: q1/q3 read ql[l] (m = h), q2/q4 ql[l + 32] (m = 2 + h)
                const int sh = (j >> 1) * 4;             // q3/q4 the high nibble
                const uint32_t lo0 = (L0[n][lm] >> sh) & 0x0F0F0F0Fu, lo1 = (L1[n][lm] >> sh) & 0x0F0F0F0Fu;
                const uint32_t hi0 = ((H0[n][h] >> (2 * j)) & 0x03030303u) << 4, hi1 = ((H1[n][h] >> (2 * j)) & 0x03030303u) << 4;
                const uint32_t a0 = __vsubss4(lo0 | hi0, 0x20202020u), a1 = __vsubss4(lo1 | hi1, 0x20202020u);
                int d[4];
                mma16816(d, a0, a1, (uint32_t) __ldg(xq + 4 * h + tig));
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
__global__ void __launch_bounds__(KW * 32) tc8_q6k_kernel(const uint8_t* __restrict__ W, const Q81* __restrict__ x,
                                                          float* __restrict__ y, int n_in, int n_out, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int r_base = blockIdx.x * 16;
    const int nsb = n_in >> 8, nb32 = n_in >> 5;
    const size_t rb = (size_t) nsb * 210;
    const uint8_t* w0 = W + (size_t) min(r_base + g, n_out - 1) * rb;
    const uint8_t* w1 = W + (size_t) min(r_base + g + 8, n_out - 1) * rb;
    const Q81* xg = x + (size_t) min(g, T - 1) * nb32;
    const Q81* xa = x + (size_t) min(2 * tig, T - 1) * nb32;
    const Q81* xb = x + (size_t) min(2 * tig + 1, T - 1) * nb32;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int sb = warp; sb < nsb; sb += KW) {
        const uint8_t* p0 = w0 + (size_t) sb * 210;
        const uint8_t* p1 = w1 + (size_t) sb * 210;
        if ((((uintptr_t) p0) & 3) == 0) q6k_sb<false>(p0, p1, xg, xa, xb, sb * 8, tig, acc);
        else q6k_sb<true>(p0, p1, xg, xa, xb, sb * 8, tig, acc);
    }
    tc8_store<KW>(acc, y, n_out, T, r_base, g, tig);
}

int main(int argc, char** argv) {
    if (argc < 5) { std::printf("usage: tc8_bench q5k|q8_0 n_in n_out T [L] [reps] [KW] [U]\n"); return 1; }
    const std::string ty = argv[1];
    const int NI = std::atoi(argv[2]), NO = std::atoi(argv[3]), T = std::atoi(argv[4]);
    const int L = argc > 5 ? std::atoi(argv[5]) : 40, reps = argc > 6 ? std::atoi(argv[6]) : 30;
    const int KW = argc > 7 ? std::atoi(argv[7]) : 4, U = argc > 8 ? std::atoi(argv[8]) : 4;
    const bool q5 = ty == "q5k", q6 = ty == "q6k";
    const size_t bb = q6 ? 210 : q5 ? 176 : 34, be = (q5 || q6) ? 256 : 32, W = (size_t) NI / be * bb * NO;
    std::vector<uint8_t> h(W);
    uint64_t s = 0x9e3779b97f4a7c15ull;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (size_t i = 0; i + 8 <= h.size(); i += 8) { const uint64_t r = rnd(); std::memcpy(&h[i], &r, 8); }
    for (size_t b = 0; b < W / bb; ++b) {
        const __half d = __float2half(0.0005f + 0.001f * (float) (rnd() % 1000) / 1000.f);
        if (q6) { std::memcpy(&h[b * bb + 208], &d, 2); continue; }
        std::memcpy(&h[b * bb], &d, 2);
        if (q5) std::memcpy(&h[b * bb + 2], &d, 2);
    }
    uint8_t* dw;
    if (cudaMalloc(&dw, W * L) != cudaSuccess) { std::printf("alloc\n"); return 1; }
    for (int c = 0; c < L; ++c) cudaMemcpy(dw + W * c, h.data(), W, cudaMemcpyHostToDevice);
    std::vector<float> xv((size_t) T * NI);
    std::mt19937 rng(5); std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : xv) v = nd(rng);
    float *dx, *dy, *dr; void* xq;
    cudaMalloc(&dx, xv.size() * 4); cudaMalloc(&dy, (size_t) T * NO * 4); cudaMalloc(&dr, (size_t) T * NO * 4);
    cudaMalloc(&xq, (size_t) T * NI / 32 * 36 + 1024);
    cudaMemcpy(dx, xv.data(), xv.size() * 4, cudaMemcpyHostToDevice);
    cudaStream_t st; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    K::native_mmvq_set_multi_exact(true);
    K::native_mmvq_set_b6_rows(1);
    K::native_quantize_q8_1(dx, xq, NI, T, st);
    if (q6) K::native_q6_k_mmvq(dw, xq, dr, NI, NO, T, st); else if (q5) K::native_q5_k_mmvq(dw, xq, dr, NI, NO, T, st); else K::native_q8_0_mmvq(dw, xq, dr, NI, NO, T, st);
    const unsigned grid = (unsigned) ((NO + 15) / 16);
    auto call = [&](const uint8_t* w) {
        const Q81* xx = static_cast<const Q81*>(xq);
        if (q6) {
            switch (KW) {
                case 1: tc8_q6k_kernel<1><<<grid, 32, 0, st>>>(w, xx, dy, NI, NO, T); break;
                case 2: tc8_q6k_kernel<2><<<grid, 64, 0, st>>>(w, xx, dy, NI, NO, T); break;
                case 4: tc8_q6k_kernel<4><<<grid, 128, 0, st>>>(w, xx, dy, NI, NO, T); break;
                default: tc8_q6k_kernel<8><<<grid, 256, 0, st>>>(w, xx, dy, NI, NO, T); break;
            }
        } else if (q5) {
            switch (KW) {
                case 1: tc8_q5k_kernel<1><<<grid, 32, 0, st>>>(w, xx, dy, NI, NO, T); break;
                case 2: tc8_q5k_kernel<2><<<grid, 64, 0, st>>>(w, xx, dy, NI, NO, T); break;
                case 4: tc8_q5k_kernel<4><<<grid, 128, 0, st>>>(w, xx, dy, NI, NO, T); break;
                default: tc8_q5k_kernel<8><<<grid, 256, 0, st>>>(w, xx, dy, NI, NO, T); break;
            }
        } else {
#define Q80(KW_, U_) tc8_q80_kernel<KW_, U_><<<grid, KW_ * 32, 0, st>>>(w, xx, dy, NI, NO, T)
            if (U == 2) { switch (KW) { case 1: Q80(1, 2); break; case 2: Q80(2, 2); break; case 4: Q80(4, 2); break; default: Q80(8, 2); } }
            else if (U == 8) { switch (KW) { case 1: Q80(1, 8); break; case 2: Q80(2, 8); break; case 4: Q80(4, 8); break; default: Q80(8, 8); } }
            else { switch (KW) { case 1: Q80(1, 4); break; case 2: Q80(2, 4); break; case 4: Q80(4, 4); break; default: Q80(8, 4); } }
#undef Q80
        }
    };
    call(dw);
    if (cudaStreamSynchronize(st) != cudaSuccess) { std::printf("error %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
    std::vector<float> a((size_t) T * NO), b((size_t) T * NO);
    cudaMemcpy(a.data(), dr, a.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), dy, b.size() * 4, cudaMemcpyDeviceToHost);
    double amax = 0, dmax = 0;
    for (size_t i = 0; i < a.size(); ++i) { amax = std::fmax(amax, std::fabs(a[i])); dmax = std::fmax(dmax, std::fabs((double) a[i] - b[i])); }
    cudaGraph_t gr; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    for (int c = 0; c < L; ++c) call(dw + W * c);
    cudaStreamEndCapture(st, &gr); cudaGraphInstantiate(&ge, gr, 0);
    cudaGraphLaunch(ge, st); cudaStreamSynchronize(st);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e30f;
    for (int r = 0; r < reps; ++r) { cudaEventRecord(e0, st); cudaGraphLaunch(ge, st); cudaEventRecord(e1, st); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms; }
    const double per = best * 1000.0 / L;
    std::printf("tc8 %s %d -> %d T=%d KW=%d U=%d: %.2f us per call, %.0f GB/s; max |diff| / max |ref| = %.1e\n", ty.c_str(), NI, NO, T, KW,
                U, per, W / (per * 1e3), dmax / (amax > 0 ? amax : 1));
    return 0;
}
