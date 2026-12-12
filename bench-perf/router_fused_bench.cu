// router_fused_bench.cu - qwen4-solo: router_fused_window against the unfused verify-window routing
// (bf16_gemv_fp32_mmvf_cols + router_top10) on random weights shaped like Qwen4's router (256 x 2048 BF16, top 10).
//
//     router_fused_bench T [L=40] [reps=50] [n_embd=2048] [n_expert=256] [k=10]
//
// Prints: rows whose chosen experts differ (as sets, and in order), the largest weight difference, the largest logit
// difference relative to the row's largest |logit|, and the time per call of each path (a CUDA graph of L calls, each
// on its own weight copy, so the weights come from DRAM as in a decode window).
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/router_fused.hpp"
#include "strata/kernels/router_top10.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

static uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 4;
    const int L = argc > 2 ? std::atoi(argv[2]) : 40;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 50;
    const int NE_ = argc > 4 ? std::atoi(argv[4]) : 2048;
    const int NX = argc > 5 ? std::atoi(argv[5]) : 256;
    const int KK = argc > 6 ? std::atoi(argv[6]) : 10;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t wn = (size_t) NX * NE_;
    std::vector<uint16_t> hw(wn * L);
    for (auto& v : hw) v = to_bf16(0.03f * nd(rng));
    std::vector<float> hx((size_t) T * NE_);
    for (auto& v : hx) v = nd(rng);
    uint16_t* dw;
    float *dx, *dl0, *dl1, *dw0, *dw1;
    int32_t *di0, *di1;
    cudaMalloc(&dw, wn * L * 2);
    cudaMalloc(&dx, hx.size() * 4);
    cudaMalloc(&dl0, (size_t) T * NX * 4 * L);
    cudaMalloc(&dl1, (size_t) T * NX * 4 * L);
    cudaMalloc(&di0, (size_t) T * KK * 4 * L);
    cudaMalloc(&di1, (size_t) T * KK * 4 * L);
    cudaMalloc(&dw0, (size_t) T * KK * 4 * L);
    cudaMalloc(&dw1, (size_t) T * KK * 4 * L);
    cudaMemcpy(dw, hw.data(), wn * L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    auto ref = [&](int l) {
        K::bf16_gemv_fp32_mmvf_cols(dx, dw + wn * l, dl0 + (size_t) T * NX * l, NE_, NX, T, s);
        K::router_top10(dl0 + (size_t) T * NX * l, T, NX, KK, di0 + (size_t) T * KK * l, dw0 + (size_t) T * KK * l, s);
    };
    auto fused = [&](int l) {
        if (!K::router_fused_window(dx, dw + wn * l, dl1 + (size_t) T * NX * l, NE_, NX, T, KK, di1 + (size_t) T * KK * l,
                                    dw1 + (size_t) T * KK * l, l, s)) {
            std::printf("router_fused_window refused the call\n");
            std::exit(1);
        }
    };
    for (int l = 0; l < L; ++l) { ref(l); fused(l); }
    if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("error: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
    std::vector<int32_t> i0((size_t) T * KK * L), i1(i0.size());
    std::vector<float> w0(i0.size()), w1(i0.size()), l0((size_t) T * NX * L), l1(l0.size());
    cudaMemcpy(i0.data(), di0, i0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(i1.data(), di1, i1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(w0.data(), dw0, w0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(w1.data(), dw1, w1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(l0.data(), dl0, l0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(l1.data(), dl1, l1.size() * 4, cudaMemcpyDeviceToHost);
    int set_diff = 0, order_diff = 0;
    double wmax = 0, lmax = 0;
    for (int r = 0; r < T * L; ++r) {
        std::vector<int> a(i0.begin() + r * KK, i0.begin() + (r + 1) * KK), b(i1.begin() + r * KK, i1.begin() + (r + 1) * KK);
        if (a != b) ++order_diff;
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        if (a != b) ++set_diff;
        else
            for (int j = 0; j < KK; ++j) {
                const int e = i0[(size_t) r * KK + j];
                for (int q = 0; q < KK; ++q)
                    if (i1[(size_t) r * KK + q] == e) wmax = std::max(wmax, (double) std::fabs(w0[(size_t) r * KK + j] - w1[(size_t) r * KK + q]));
            }
        double am = 0, dm = 0;
        for (int e = 0; e < NX; ++e) {
            am = std::max(am, (double) std::fabs(l0[(size_t) r * NX + e]));
            dm = std::max(dm, (double) std::fabs(l0[(size_t) r * NX + e] - l1[(size_t) r * NX + e]));
        }
        lmax = std::max(lmax, dm / std::max(am, 1e-30));
    }
    std::printf("T=%d: %d of %d rows choose another set, %d another order; max weight diff %.2e; max logit diff %.2e (relative)\n", T, set_diff,
                T * L, order_diff, wmax, lmax);
    auto timed = [&](bool fz) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        for (int l = 0; l < L; ++l) fz ? fused(l) : ref(l);
        cudaStreamEndCapture(s, &g);
        cudaGraphInstantiate(&ge, g, 0);
        cudaGraphLaunch(ge, s);
        cudaStreamSynchronize(s);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        float best = 1e30f;
        for (int r = 0; r < reps; ++r) {
            cudaEventRecord(e0, s);
            cudaGraphLaunch(ge, s);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms;
            cudaEventElapsedTime(&ms, e0, e1);
            best = std::min(best, ms);
        }
        return best * 1000.0f / L;
    };
    const float tr = timed(false), tf = timed(true);
    std::printf("T=%d: unfused %.2f us per call, fused %.2f us per call\n", T, tr, tf);
    return 0;
}
