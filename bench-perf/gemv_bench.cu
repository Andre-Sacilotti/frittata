// gemv_bench.cu - one dense GEMV of the engine (native_q5_k_mmvq / native_q8_0_mmvq) at a given shape, T columns, with the
// sm_86 defaults (STRATA_B6_MMVQ_ROWS=1: native_mmvq_set_b6_rows(1)); STRATA_B6_WARP picks the warp form.  L copies of
// the weights read in turn inside one CUDA graph (cold).
//     gemv_bench q5k|q8_0 n_in n_out T [L=40] [reps=30] [dump.bin]
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;

int main(int argc, char** argv) {
    if (argc < 5) { std::printf("usage: gemv_bench q5k|q8_0 n_in n_out T [L] [reps] [dump]\n"); return 1; }
    const std::string ty = argv[1];
    const int NI = std::atoi(argv[2]), NO = std::atoi(argv[3]), T = std::atoi(argv[4]);
    const int L = argc > 5 ? std::atoi(argv[5]) : 40, reps = argc > 6 ? std::atoi(argv[6]) : 30;
    const char* dump = argc > 7 ? argv[7] : nullptr;
    const bool il = ty == "q5k_il";   // the engine's interleaved path (native_mmvq_il: its sm_86 table, STRATA_MMVQ_IL_*)
    const bool q5 = ty == "q5k" || il;
    const size_t bb = q5 ? 176 : 34, be = q5 ? 256 : 32, W = (size_t) NI / be * bb * NO;
    std::vector<uint8_t> h(W);
    uint64_t s = 0x9e3779b97f4a7c15ull;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (size_t i = 0; i + 8 <= h.size(); i += 8) { const uint64_t r = rnd(); std::memcpy(&h[i], &r, 8); }
    for (size_t b = 0; b < W / bb; ++b) {   // finite scales: d (and dmin) at the block's start
        const __half d = __float2half(0.0005f + 0.001f * (float) (rnd() % 1000) / 1000.f);
        std::memcpy(&h[b * bb], &d, 2);
        if (q5) std::memcpy(&h[b * bb + 2], &d, 2);
    }
    uint8_t* dw;
    if (cudaMalloc(&dw, W * L) != cudaSuccess) { std::printf("alloc\n"); return 1; }
    for (int c = 0; c < L; ++c) cudaMemcpy(dw + W * c, h.data(), W, cudaMemcpyHostToDevice);
    std::vector<float> x((size_t) T * NI);
    std::mt19937 rng(5); std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    float *dx, *dy; void* xq; void* xil = nullptr;
    cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, (size_t) T * NO * 4); cudaMalloc(&xq, (size_t) T * NI / 32 * 36 + 1024);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaStream_t st; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    K::native_mmvq_set_multi_exact(true);
    K::native_mmvq_set_b6_rows(1);
    if (il) { cudaMalloc(&xil, K::native_q8_1_il_bytes(NI, T) + 1024); K::native_quantize_q8_1_il(dx, xq, xil, NI, T, st); }
    else K::native_quantize_q8_1(dx, xq, NI, T, st);
    auto call = [&](const uint8_t* w) {
        if (il) K::native_mmvq_il(13, w, xq, xil, dy, NI, NO, T, st);
        else if (q5) K::native_q5_k_mmvq(w, xq, dy, NI, NO, T, st);
        else K::native_q8_0_mmvq(w, xq, dy, NI, NO, T, st);
    };
    call(dw);
    if (cudaStreamSynchronize(st) != cudaSuccess) { std::printf("error %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
    if (dump) {
        std::vector<float> y((size_t) T * NO); cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        FILE* f = std::fopen(dump, "wb"); std::fwrite(y.data(), 4, y.size(), f); std::fclose(f);
    }
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    for (int c = 0; c < L; ++c) call(dw + W * c);
    cudaStreamEndCapture(st, &g); cudaGraphInstantiate(&ge, g, 0);
    cudaGraphLaunch(ge, st); cudaStreamSynchronize(st);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e30f;
    for (int r = 0; r < reps; ++r) { cudaEventRecord(e0, st); cudaGraphLaunch(ge, st); cudaEventRecord(e1, st); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms; }
    const double per = best * 1000.0 / L;
    std::printf("%s %d -> %d T=%d: %.2f us per call, %.0f GB/s on %.2f MB\n", ty.c_str(), NI, NO, T, per, W / (per * 1e3), W / 1e6);
    return 0;
}
