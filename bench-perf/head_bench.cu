// head_bench.cu - the output head's GEMV (Q6_K, 2048 -> 248,320, T columns) through native_q6_k_mmvq, the engine's
// call with the sm_86 defaults (STRATA_B6_MMVQ_ROWS=1: native_mmvq_set_b6_rows(1)); STRATA_B6_WARP picks the warp form.
//     head_bench T [copies=3] [reps=20] [dump.bin]
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 2;
    const int C = argc > 2 ? std::atoi(argv[2]) : 3;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 20;
    const char* dump = argc > 4 ? argv[4] : nullptr;
    const int NI = 2048, NO = 248320;
    const size_t rowb = (size_t) NI / 256 * 210, W = rowb * NO;
    std::vector<uint8_t> h(W);
    uint64_t s = 0x1234567ull;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (size_t i = 0; i + 8 <= h.size(); i += 8) { const uint64_t r = rnd(); std::memcpy(&h[i], &r, 8); }
    for (size_t b = 0; b < W / 210; ++b) { const __half d = __float2half(0.0005f + 0.001f * (float) (rnd() % 1000) / 1000.f); std::memcpy(&h[b * 210 + 208], &d, 2); }
    uint8_t* dw;
    if (cudaMalloc(&dw, W * C) != cudaSuccess) { std::printf("alloc\n"); return 1; }
    for (int c = 0; c < C; ++c) cudaMemcpy(dw + W * c, h.data(), W, cudaMemcpyHostToDevice);
    std::vector<float> x((size_t) T * NI);
    std::mt19937 rng(3); std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    float *dx, *dy; void* xq;
    cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, (size_t) T * NO * 4); cudaMalloc(&xq, (size_t) T * NI / 32 * 36 + 1024);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaStream_t st; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    K::native_mmvq_set_multi_exact(true);
    K::native_mmvq_set_b6_rows(1);
    K::native_quantize_q8_1(dx, xq, NI, T, st);
    K::native_q6_k_mmvq(dw, xq, dy, NI, NO, T, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) { std::printf("error %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
    if (dump) {
        std::vector<float> y((size_t) T * NO); cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        FILE* f = std::fopen(dump, "wb"); std::fwrite(y.data(), 4, y.size(), f); std::fclose(f);
    }
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    for (int c = 0; c < C; ++c) K::native_q6_k_mmvq(dw + W * c, xq, dy, NI, NO, T, st);
    cudaStreamEndCapture(st, &g); cudaGraphInstantiate(&ge, g, 0);
    cudaGraphLaunch(ge, st); cudaStreamSynchronize(st);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e30f;
    for (int r = 0; r < reps; ++r) { cudaEventRecord(e0, st); cudaGraphLaunch(ge, st); cudaEventRecord(e1, st); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms; }
    std::printf("head T=%d: %.1f us per call, %.0f GB/s on %.0f MB\n", T, best * 1000 / C, W / (best * 1e-3 / C) / 1e9, W / 1e6);
    return 0;
}
