// hc_bench.cu - the hyper-connection read (fused_gr_read_multi on the Q8_0 projections, the engine's decode path) at
// the compiled geometry, with cold weights: L layer copies read in turn inside one CUDA graph, as a decode window does.
//
//     hc_bench T [L=40] [reps=50] [dump.bin]
// Prints the time per read; with dump.bin it writes every output of one pass (lo, rs, inject, mixed, R) for a bitwise
// comparison between runs with different environment knobs (STRATA_GR_DOWN_RPW, ...).
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;
extern "C" int strata_gr_diag_fetch(unsigned long long* out, int max, int reset);
static const auto& G = strata::core::kCompiledGeometry;

static void q8_fill(std::vector<uint8_t>& v, std::mt19937& rng, float scale) {
    std::normal_distribution<float> nd(0.f, 1.f);
    for (size_t b = 0; b < v.size() / 34; ++b) {
        __half_raw h;
        const float d = scale * (0.5f + 0.5f * std::fabs(nd(rng))) / 127.f;
        // fp16 of d (normal range)
        uint32_t x; std::memcpy(&x, &d, 4);
        const uint32_t e = ((x >> 23) & 0xff) - 127 + 15;
        h.x = (unsigned short) (((x >> 16) & 0x8000u) | (e << 10) | ((x & 0x7fffffu) >> 13));
        std::memcpy(&v[b * 34], &h.x, 2);
        for (int i = 0; i < 32; ++i) v[b * 34 + 2 + i] = (uint8_t) (int8_t) std::max(-127, std::min(127, (int) std::lround(40.f * nd(rng))));
    }
}

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 2;
    const int L = argc > 2 ? std::atoi(argv[2]) : 40;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 50;
    const char* dump = argc > 4 ? argv[4] : nullptr;
    const int N = (int) G.n_embd, HC = (int) G.hc, D = N * HC, LR = (int) G.hc_lr;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t down_b = (size_t) LR * D / 32 * 34, up_b = (size_t) D * LR / 32 * 34, inj_b = (size_t) HC * D / 32 * 34;
    std::vector<uint8_t> hd(down_b), hu(up_b), hi(inj_b);
    uint8_t *dd, *du, *di;
    cudaMalloc(&dd, down_b * L); cudaMalloc(&du, up_b * L); cudaMalloc(&di, inj_b * L);
    for (int l = 0; l < L; ++l) {
        q8_fill(hd, rng, 0.05f); q8_fill(hu, rng, 0.1f); q8_fill(hi, rng, 0.05f);
        cudaMemcpy(dd + l * down_b, hd.data(), down_b, cudaMemcpyHostToDevice);
        cudaMemcpy(du + l * up_b, hu.data(), up_b, cudaMemcpyHostToDevice);
        cudaMemcpy(di + l * inj_b, hi.data(), inj_b, cudaMemcpyHostToDevice);
    }
    std::vector<float> R((size_t) T * D), bo((size_t) T * N), inj((size_t) T * HC), wn(D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.f + 0.3f * nd(rng);
    float *dR, *dR0, *dbo, *dinj, *dwn, *dxn, *dlo, *drs, *dio, *dmix;
    cudaMalloc(&dR, R.size() * 4); cudaMalloc(&dR0, R.size() * 4); cudaMalloc(&dbo, bo.size() * 4);
    cudaMalloc(&dinj, inj.size() * 4); cudaMalloc(&dwn, wn.size() * 4);
    cudaMalloc(&dxn, (size_t) T * D * 4); cudaMalloc(&dlo, (size_t) T * LR * 4); cudaMalloc(&drs, (size_t) T * HC * 4);
    cudaMalloc(&dio, (size_t) T * HC * 4); cudaMalloc(&dmix, (size_t) T * N * 4);
    cudaMemcpy(dR0, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
    std::vector<uint16_t> zero16(1, 0);
    uint16_t* dummy; cudaMalloc(&dummy, 64);
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    auto args = [&](int l, K::FusedGrArgs* a) {
        for (int t = 0; t < T; ++t) {
            K::FusedGrArgs& x = a[t];
            x = K::FusedGrArgs{};
            x.R = dR + (size_t) t * D; x.R_out = dR + (size_t) t * D; x.apply = true;
            x.bo_prev = dbo + (size_t) t * N; x.inj_prev = dinj + (size_t) t * HC;
            x.w_norm = dwn; x.w_down = dummy; x.w_up = dummy; x.w_inject = dummy;
            x.q8_down = dd + l * down_b; x.q8_up = du + l * up_b; x.q8_inject = di + l * inj_b;
            x.eps = 1e-6f; x.lo = dlo + (size_t) t * LR; x.rs = drs + (size_t) t * HC;
            x.inject_out = dio + (size_t) t * HC; x.mixed = dmix + (size_t) t * N;
        }
    };
    // one pass for the dump (and to warm up)
    cudaMemcpyAsync(dR, dR0, R.size() * 4, cudaMemcpyDeviceToDevice, s);
    std::vector<float> outs;
    for (int l = 0; l < L; ++l) {
        K::FusedGrArgs a[K::kFusedGrMaxT];
        args(l, a);
        K::fused_gr_read_multi(a, T, dxn, s);
        if (dump && (l == 0 || l == L - 1)) {
            cudaStreamSynchronize(s);
            auto grab = [&](float* p, size_t n) { size_t o = outs.size(); outs.resize(o + n); cudaMemcpy(&outs[o], p, n * 4, cudaMemcpyDeviceToHost); };
            grab(dlo, (size_t) T * LR); grab(drs, (size_t) T * HC); grab(dio, (size_t) T * HC); grab(dmix, (size_t) T * N);
            grab(dR, (size_t) T * D);
        }
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("error: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
    if (dump) {
        FILE* f = std::fopen(dump, "wb");
        std::fwrite(outs.data(), 4, outs.size(), f);
        std::fclose(f);
    }
    // the timed graph: L reads, each on its own weights
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    for (int l = 0; l < L; ++l) {
        K::FusedGrArgs a[K::kFusedGrMaxT];
        args(l, a);
        K::fused_gr_read_multi(a, T, dxn, s);
    }
    cudaStreamEndCapture(s, &g);
    cudaGraphInstantiate(&ge, g, 0);
    cudaGraphLaunch(ge, s);
    cudaStreamSynchronize(s);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e30f;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(e0, s);
        cudaGraphLaunch(ge, s);
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        if (ms < best) best = ms;
    }
    if (std::getenv("HC_DIAG_TS")) {   // STRATA_GR_DIAG=5: the down kernel's block timeline of one more pass
        static unsigned long long ts[4096][4];
        strata_gr_diag_fetch(&ts[0][0], 4096, 1);
        cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);
        const int n = strata_gr_diag_fetch(&ts[0][0], 4096, 1);
        const int per_call = n / L;
        if (std::getenv("HC_DIAG_PS")) {   // the PS kernel's counters: cycles total, waiting on cp.async, at the barrier, staging; tiles
            std::vector<double> tot, wt, br, sg; int tiles_max = 0;
            for (int i = (L / 2) * per_call; i < (L / 2 + 1) * per_call; ++i) {
                tot.push_back(ts[i][0]); wt.push_back(ts[i][1]); br.push_back(ts[i][2]); sg.push_back(ts[i][3] & 0xffffffffffffull);
                tiles_max = std::max(tiles_max, (int) (ts[i][3] >> 48));
            }
            auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            auto mx = [](std::vector<double> v) { return *std::max_element(v.begin(), v.end()); };
            std::printf("ps diag (cycles at 1.5 GHz, thread 0 of each block): total med %.0f max %.0f | cp.async wait med %.0f | barrier med %.0f | staging med %.0f | tiles max %d\n",
                        med(tot), mx(tot), med(wt), med(br), med(sg), tiles_max);
        }
        std::printf("diag: %d blocks, %d a call\n", n, per_call);
        for (int call : {L / 2}) {
            unsigned long long t0 = ~0ull, t1 = 0;
            std::vector<double> dur;
            const int a = call * per_call, b = a + per_call;
            for (int i = a; i < b; ++i) { t0 = std::min(t0, ts[i][0]); t1 = std::max(t1, ts[i][1]); dur.push_back((ts[i][1] - ts[i][0]) / 1e3); }
            std::sort(dur.begin(), dur.end());
            std::printf("call %d: span %.2f us, block us min %.2f med %.2f p90 %.2f max %.2f\n", call, (t1 - t0) / 1e3, dur.front(), dur[dur.size() / 2], dur[dur.size() * 9 / 10], dur.back());
            std::vector<std::pair<double, double>> v;
            for (int i = a; i < b; ++i) v.push_back({(ts[i][0] - t0) / 1e3, (ts[i][1] - t0) / 1e3});
            std::sort(v.begin(), v.end());
            for (int i = 0; i < (int) v.size(); i += std::max(1, (int) v.size() / 12)) std::printf("   start %.2f end %.2f\n", v[i].first, v[i].second);
            if (call + 1 < L) {
                unsigned long long n0 = ~0ull; for (int i = b; i < b + per_call; ++i) n0 = std::min(n0, ts[i][0]);
                std::printf("   next call's first block starts %.2f us after this call's last block ends\n", ((double) n0 - (double) t1) / 1e3);
            }
        }
    }
    const double per = best * 1000.0 / L;
    std::printf("T=%d N=%d LR=%d: %.2f us per read (best of %d graphs of %d reads), %.0f GB/s on the %.2f MiB of weights\n",
                T, N, LR, per, reps, L, (down_b + up_b + inj_b) / (per * 1e3), (down_b + up_b + inj_b) / 1048576.0);
    return 0;
}
