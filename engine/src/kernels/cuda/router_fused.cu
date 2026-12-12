// src/kernels/cuda/router_fused.cu - see include/strata/kernels/router_fused.hpp.
#include "strata/kernels/router_fused.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstdint>

namespace strata::kernels {
namespace {

constexpr int RF_ROWS = 8;           // router rows a block; the block's NK warps split the reduction axis (256 values each)
constexpr int RF_SITES = 256;        // completion counters
__device__ unsigned g_rf_cnt[RF_SITES];

__device__ __forceinline__ float rf_bf16(uint32_t bits16) { return __uint_as_float(bits16 << 16); }
// an unsigned key in the floats' order (a NaN logit is never chosen: it becomes -inf before this)
__device__ __forceinline__ uint32_t rf_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float rf_unkey(uint32_t k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }
// the warp sum of 8 values at once (fused_gr.cu's warp_sum8): value r's total ends in the lanes with (lane >> 2) & 7 == r
__device__ __forceinline__ float rf_sum8(const float (&a)[8], int lane) {
    const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
    float b[4], c[2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float send = h4 ? a[j] : a[j + 4], keep = h4 ? a[j + 4] : a[j];
        b[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float send = h3 ? b[j] : b[j + 2], keep = h3 ? b[j + 2] : b[j];
        c[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    const float send = h2 ? c[0] : c[1], keep = h2 ? c[1] : c[0];
    float d = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    d += __shfl_xor_sync(0xffffffffu, d, 2);
    d += __shfl_xor_sync(0xffffffffu, d, 1);
    return d;
}

// NE32 = n_expert / 32 (logits a lane in the selection), NK = n_embd / 256 (the block's warps: warp kw takes values
// 256 kw .. 256 kw + 255, lane l values 8 l .. 8 l + 7 of that slice)
template <int NT, int NK, int NE32>
__global__ void __launch_bounds__(NK * 32) router_fused_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                              float* logits, int n_tok, int k, int32_t* __restrict__ ids,
                                                              float* __restrict__ weights, int site) {
    constexpr int N_EMBD = NK * 256, N_EXP = NE32 * 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * RF_ROWS;
    const int col = 256 * warp + 8 * lane;
    __shared__ float part[NK][NT][RF_ROWS];
    __shared__ bool s_last;
    {
        uint4 wv[RF_ROWS];
#pragma unroll
        for (int r = 0; r < RF_ROWS; ++r) wv[r] = __ldg(reinterpret_cast<const uint4*>(w + (size_t) (row0 + r) * N_EMBD + col));
        float4 xa[NT], xb[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < n_tok) {
                const float4* xp = reinterpret_cast<const float4*>(x + (size_t) t * N_EMBD + col);
                xa[t] = __ldg(xp); xb[t] = __ldg(xp + 1);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= n_tok) break;
            float acc[RF_ROWS];
#pragma unroll
            for (int r = 0; r < RF_ROWS; ++r) {
                const uint4 q = wv[r];
                float s = 0.0f;
                s = fmaf(rf_bf16(q.x & 0xffffu), xa[t].x, s); s = fmaf(rf_bf16(q.x >> 16), xa[t].y, s);
                s = fmaf(rf_bf16(q.y & 0xffffu), xa[t].z, s); s = fmaf(rf_bf16(q.y >> 16), xa[t].w, s);
                s = fmaf(rf_bf16(q.z & 0xffffu), xb[t].x, s); s = fmaf(rf_bf16(q.z >> 16), xb[t].y, s);
                s = fmaf(rf_bf16(q.w & 0xffffu), xb[t].z, s); s = fmaf(rf_bf16(q.w >> 16), xb[t].w, s);
                acc[r] = s;
            }
            const float v = rf_sum8(acc, lane);
            if ((lane & 3) == 0) part[warp][t][(lane >> 2) & 7] = v;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < NT * RF_ROWS; i += NK * 32) {
        const int t = i / RF_ROWS, r = i % RF_ROWS;
        if (t < n_tok) {
            float v = 0.0f;
#pragma unroll
            for (int kw = 0; kw < NK; ++kw) v += part[kw][t][r];
            logits[(size_t) t * N_EXP + row0 + r] = v;
        }
    }
    // the last block to finish picks every token's top k
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned prev = atomicAdd(&g_rf_cnt[site], 1u);
        s_last = prev == gridDim.x - 1;
        if (s_last) g_rf_cnt[site] = 0u;   // the next launch on this site starts from 0 (it runs after this one on the stream)
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int t = warp; t < n_tok; t += NK) {
        uint32_t key[NE32];
#pragma unroll
        for (int j = 0; j < NE32; ++j) {
            const float l = __ldcg(logits + (size_t) t * N_EXP + lane + 32 * j);
            key[j] = rf_key(l == l ? l : -INFINITY);
        }
        // this lane's best (ascending j: the lowest index on ties), kept up to date as values are taken
        uint32_t bk = 0u;
        int bj = 0;
#pragma unroll
        for (int j = 0; j < NE32; ++j)
            if (key[j] > bk) { bk = key[j]; bj = j; }
        float sel_e = 0.0f, top = 0.0f, sum = 0.0f;
        int sel_i = 0;
        for (int r = 0; r < k; ++r) {
            const uint32_t mk = __reduce_max_sync(0xffffffffu, bk);
            const uint32_t wi = __reduce_min_sync(0xffffffffu, bk == mk ? (uint32_t) (lane + 32 * bj) : 0xffffffffu);
            if ((int) (wi & 31u) == lane) {   // the winner takes its value out and finds its next best
#pragma unroll
                for (int j = 0; j < NE32; ++j)
                    if (j == bj) key[j] = 0u;
                bk = 0u; bj = 0;
#pragma unroll
                for (int j = 0; j < NE32; ++j)
                    if (key[j] > bk) { bk = key[j]; bj = j; }
            }
            const float bv = rf_unkey(mk);
            if (r == 0) top = bv;
            const float e = __expf(bv - top);
            sum += e;
            if (lane == r) { sel_e = e; sel_i = (int) wi; }
        }
        if (lane < k) {
            ids[(size_t) t * k + lane] = sel_i;
            weights[(size_t) t * k + lane] = sel_e / sum;
        }
    }
}

template <int NT, int NK>
bool launch_ne(const float* x, const uint16_t* w, float* logits, int n_expert, int n_tok, int k, int32_t* ids, float* weights,
               int site, cudaStream_t st) {
    const int blocks = n_expert / RF_ROWS;
    switch (n_expert / 32) {
        case 8: router_fused_kernel<NT, NK, 8><<<blocks, NK * 32, 0, st>>>(x, w, logits, n_tok, k, ids, weights, site); return true;
        case 16: router_fused_kernel<NT, NK, 16><<<blocks, NK * 32, 0, st>>>(x, w, logits, n_tok, k, ids, weights, site); return true;
        default: return false;
    }
}

template <int NK>
bool launch_nt(const float* x, const uint16_t* w, float* logits, int n_expert, int n_tok, int k, int32_t* ids, float* weights,
               int site, cudaStream_t st) {
    if (n_tok <= 2) return launch_ne<2, NK>(x, w, logits, n_expert, n_tok, k, ids, weights, site, st);
    if (n_tok <= 4) return launch_ne<4, NK>(x, w, logits, n_expert, n_tok, k, ids, weights, site, st);
    return launch_ne<8, NK>(x, w, logits, n_expert, n_tok, k, ids, weights, site, st);
}

}  // namespace

bool router_fused_supported(int n_embd, int n_expert, int n_tok, int k) {
#if defined(__HIPCC__)
    (void) n_embd; (void) n_expert; (void) n_tok; (void) k;
    return false;
#else
    return n_tok >= 1 && n_tok <= 8 && (n_expert == 256 || n_expert == 512) && k >= 1 && k <= 16 && k <= n_expert &&
           (n_embd == 2048 || n_embd == 2560 || n_embd == 3072 || n_embd == 4096);
#endif
}

bool router_fused_window(const float* x, const uint16_t* w, float* logits, int n_embd, int n_expert, int n_tok, int k,
                         int32_t* ids, float* weights, int site, void* stream) {
    if (!router_fused_supported(n_embd, n_expert, n_tok, k)) return false;
    if ((((uintptr_t) x) & 15) != 0 || (((uintptr_t) w) & 15) != 0) return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int s = ((site % RF_SITES) + RF_SITES) % RF_SITES;
    static const int diag = [] { const char* e = std::getenv("STRATA_ROUTER_FUSED_DIAG"); return e ? std::atoi(e) : 0; }();
    if (diag == 1) k = 0;   // bench only: the projection and the counter, no selection
    bool ok = false;
    switch (n_embd / 256) {
        case 8: ok = launch_nt<8>(x, w, logits, n_expert, n_tok, k, ids, weights, s, st); break;
        case 10: ok = launch_nt<10>(x, w, logits, n_expert, n_tok, k, ids, weights, s, st); break;
        case 12: ok = launch_nt<12>(x, w, logits, n_expert, n_tok, k, ids, weights, s, st); break;
        case 16: ok = launch_nt<16>(x, w, logits, n_expert, n_tok, k, ids, weights, s, st); break;
        default: return false;
    }
    return ok && cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::kernels
