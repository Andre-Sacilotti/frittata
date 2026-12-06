// router_bench.cu - the MoE router's top-k (router_top10_variant) as a decode window runs it: L dependent calls in one
// CUDA graph, T tokens of n_expert logits, k picks.  Prints the time per call; with dump.bin, the ids and weights of
// every call for a bitwise comparison between variants.
//
//     router_bench T [variant=1] [L=40] [reps=200] [dump.bin] [n_expert=256] [k=8]
#include "strata/kernels/router_top10.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 2;
    const int var = argc > 2 ? std::atoi(argv[2]) : 1;
    const int L = argc > 3 ? std::atoi(argv[3]) : 40;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 200;
    const char* dump = argc > 5 ? argv[5] : nullptr;
    const int E = argc > 6 ? std::atoi(argv[6]) : 256;
    const int K = argc > 7 ? std::atoi(argv[7]) : 8;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<float> lg((size_t) L * T * E);
    for (auto& x : lg) x = nd(rng);
    // some exact ties, as a quantized router can make
    for (int i = 0; i < L * T; ++i) lg[(size_t) i * E + 7] = lg[(size_t) i * E + 3];
    float *dl, *dw; int* di;
    cudaMalloc(&dl, lg.size() * 4); cudaMalloc(&dw, (size_t) L * T * K * 4); cudaMalloc(&di, (size_t) L * T * K * 4);
    cudaMemcpy(dl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(dw, 0, (size_t) L * T * K * 4); cudaMemset(di, 0, (size_t) L * T * K * 4);
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    auto pass = [&] {
        for (int l = 0; l < L; ++l)
            if (!strata::kernels::router_top10_variant(dl + (size_t) l * T * E, T, E, K, di + (size_t) l * T * K,
                                                       dw + (size_t) l * T * K, s, var)) { std::printf("variant %d refused\n", var); std::exit(1); }
    };
    pass();
    if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("error: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
    if (dump) {
        std::vector<int> ids((size_t) L * T * K); std::vector<float> w((size_t) L * T * K);
        cudaMemcpy(ids.data(), di, ids.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w.data(), dw, w.size() * 4, cudaMemcpyDeviceToHost);
        FILE* f = std::fopen(dump, "wb"); std::fwrite(ids.data(), 4, ids.size(), f); std::fwrite(w.data(), 4, w.size(), f); std::fclose(f);
    }
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    pass();
    cudaStreamEndCapture(s, &g);
    cudaGraphInstantiate(&ge, g, 0);
    cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e30f;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(e0, s); cudaGraphLaunch(ge, s); cudaEventRecord(e1, s); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("error: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
    std::printf("router variant %d T=%d E=%d k=%d: %.2f us per call (best of %d graphs of %d)\n", var, T, E, K, best * 1000 / L, reps, L);
    return 0;
}
