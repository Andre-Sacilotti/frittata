// exp_bench.cu - the routed experts of one decode window (native_expert_grouped, the engine's call) at the q4_lite
// shape (IQ3_XXS gate/up, IQ3_S down, n_embd 2048, n_ff 512): T tokens x 8 experts, L layer copies of the experts'
// blobs read in turn inside one CUDA graph (cold, as a window reads them).
//
//     exp_bench T [L=40] [reps=60] [dump.bin] [pool=64]
// The tokens pick their experts at random from `pool` (seeded); prints the distinct count, the time per layer and the
// bandwidth on the blobs read.  dump.bin: every output row of the first and last layer, for a bitwise comparison.
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <vector>

namespace K = strata::kernels;
extern "C" int strata_exp_diag_fetch(unsigned long long* out, int max, int reset) __attribute__((weak));

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 2;
    const int L = argc > 2 ? std::atoi(argv[2]) : 40;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 60;
    const char* dump = argc > 4 && argv[4][0] != 0 && std::strcmp(argv[4], "-") != 0 ? argv[4] : nullptr;
    const int pool = argc > 5 ? std::atoi(argv[5]) : 64;
    const bool same = argc > 6 && std::atoi(argv[6]) != 0;   // every group reads layer 0's first blob (L2-resident: the compute-bound time)
    const int TOPK = 8, NE = 2048, NFF = 512;
    const K::NativeExpertLayout lay = K::native_expert_layout(18, 21, NE, NFF);
    std::mt19937 rng(7);
    // routing: each token 8 distinct experts of the pool; groups = the distinct experts, entries sorted by group
    std::map<int, std::vector<std::pair<int, int>>> by_exp;   // expert -> (token, rank)
    for (int t = 0; t < T; ++t) {
        std::vector<int> ids(pool);
        for (int i = 0; i < pool; ++i) ids[i] = i;
        std::shuffle(ids.begin(), ids.end(), rng);
        for (int j = 0; j < TOPK; ++j) by_exp[ids[j]].push_back({t, j});
    }
    const int G = (int) by_exp.size(), E = T * TOPK;
    std::vector<int32_t> gstart(G + 1), etok(E), edst(E);
    {
        int e = 0, g = 0;
        for (auto& [x, v] : by_exp) {
            gstart[g++] = e;
            for (auto& [t, j] : v) { etok[e] = t; edst[e] = t * TOPK + j; ++e; }
        }
        gstart[G] = e;
    }
    // the blobs: G experts a layer, random codes with sane fp16 scales
    const size_t B = lay.bytes;
    std::vector<uint8_t> h(B * G);
    uint64_t s = 0x9E3779B97F4A7C15ull;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    uint8_t* dblob;
    if (cudaMalloc(&dblob, B * G * L) != cudaSuccess) { std::printf("alloc failed\n"); return 1; }
    std::uniform_real_distribution<float> ud(0.0005f, 0.002f);
    for (int l = 0; l < L; ++l) {
        for (size_t i = 0; i + 8 <= h.size(); i += 8) { const uint64_t r = rnd(); std::memcpy(&h[i], &r, 8); }
        for (int g = 0; g < G; ++g) {
            uint8_t* b = h.data() + (size_t) g * B;
            for (int r = 0; r < 2 * NFF; ++r)
                for (int k = 0; k < NE / 256; ++k) {
                    const __half d = __float2half(ud(rng));
                    std::memcpy(b + (r < NFF ? 0 : lay.up_off) + (size_t) (r % NFF) * lay.gu_row + k * 98, &d, 2);
                }
            for (int r = 0; r < NE; ++r)
                for (int k = 0; k < NFF / 256; ++k) {
                    const __half d = __float2half(ud(rng));
                    std::memcpy(b + lay.down_off + (size_t) r * lay.d_row + k * 110, &d, 2);
                }
        }
        cudaMemcpy(dblob + (size_t) l * G * B, h.data(), B * G, cudaMemcpyHostToDevice);
    }
    // per-layer group pointers
    std::vector<unsigned long long> gp((size_t) L * E, 0);
    for (int l = 0; l < L; ++l)
        for (int g = 0; g < G; ++g) gp[(size_t) l * E + g] = (unsigned long long) (dblob + (same ? 0 : ((size_t) l * G + g) * B));
    unsigned long long* dgp; int32_t *dgs, *dng, *dtok, *ddst;
    cudaMalloc(&dgp, gp.size() * 8); cudaMemcpy(dgp, gp.data(), gp.size() * 8, cudaMemcpyHostToDevice);
    std::vector<int32_t> gs_full(E + 1, E);
    for (int g = 0; g <= G; ++g) gs_full[g] = gstart[g];
    cudaMalloc(&dgs, (E + 1) * 4); cudaMemcpy(dgs, gs_full.data(), (E + 1) * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dng, 4); cudaMemcpy(dng, &G, 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dtok, E * 4); cudaMemcpy(dtok, etok.data(), E * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&ddst, E * 4); cudaMemcpy(ddst, edst.data(), E * 4, cudaMemcpyHostToDevice);
    // the activations: T x 64 q8_1 blocks (fp16 d, fp16 s, 32 int8)
    std::vector<uint8_t> hx((size_t) T * (NE / 32) * 36);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = (uint8_t) rnd();
    for (size_t b = 0; b < (size_t) T * (NE / 32); ++b) {
        const __half d = __float2half(0.02f * ud(rng) / 0.001f);
        int sum = 0;
        for (int i = 0; i < 32; ++i) sum += (int8_t) hx[b * 36 + 4 + i];
        const __half sm = __float2half(__half2float(d) * (float) sum);
        std::memcpy(&hx[b * 36], &d, 2); std::memcpy(&hx[b * 36 + 2], &sm, 2);
    }
    void* dx; cudaMalloc(&dx, hx.size()); cudaMemcpy(dx, hx.data(), hx.size(), cudaMemcpyHostToDevice);
    void* scr; cudaMalloc(&scr, K::native_expert_scratch_bytes(E, NFF));
    float* dout; cudaMalloc(&dout, (size_t) E * NE * 4); cudaMemset(dout, 0, (size_t) E * NE * 4);
    cudaStream_t st; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    auto call = [&](int l) { K::native_expert_grouped(lay, dgp + (size_t) l * E, dgs, dng, ddst, dtok, E, E, dx, scr, dout, st); };
    std::vector<float> outs;
    for (int l = 0; l < L; ++l) {
        call(l);
        if (dump && (l == 0 || l == L - 1)) {
            cudaStreamSynchronize(st);
            const size_t o = outs.size(); outs.resize(o + (size_t) E * NE);
            cudaMemcpy(&outs[o], dout, (size_t) E * NE * 4, cudaMemcpyDeviceToHost);
        }
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) { std::printf("error: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
    if (dump) { FILE* f = std::fopen(dump, "wb"); std::fwrite(outs.data(), 4, outs.size(), f); std::fclose(f); }
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    for (int l = 0; l < L; ++l) call(l);
    cudaStreamEndCapture(st, &g);
    if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) { std::printf("instantiate failed\n"); return 1; }
    cudaGraphLaunch(ge, st); cudaStreamSynchronize(st);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e30f;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(e0, st); cudaGraphLaunch(ge, st); cudaEventRecord(e1, st); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) { std::printf("error: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
    const double per = best * 1000.0 / L;
    std::printf("T=%d experts %d (blob %.2f MB): %.2f us per layer, %.0f GB/s on the blobs\n", T, G, B / 1e6, per, (double) B * G / (per * 1e3));
    if (std::getenv("EXP_DIAG") && strata_exp_diag_fetch) {   // a diagnostic build (STRATA_EXP_DIAG=1): the block timeline of one more pass
        static unsigned long long ts[65536][4];
        strata_exp_diag_fetch(&ts[0][0], 65536, 1);
        cudaGraphLaunch(ge, st); cudaStreamSynchronize(st);
        const int n = strata_exp_diag_fetch(&ts[0][0], 65536, 1);
        std::vector<int> idx(n);
        for (int i = 0; i < n; ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return ts[a][0] < ts[b][0]; });
        // calls: runs of the same kernel id in start order
        std::vector<std::vector<int>> calls;
        int last = -1;
        for (int i : idx) { const int kid = (int) (ts[i][3] >> 48); if (kid != last) { calls.emplace_back(); last = kid; } calls.back().push_back(i); }
        std::printf("diag: %d blocks in %zu calls\n", n, calls.size());
        for (int c = (int) calls.size() / 2 & ~1; c < (int) calls.size() / 2 + 2 && c < (int) calls.size(); ++c) {
            const auto& v = calls[c];
            unsigned long long t0 = ~0ull, t1 = 0;
            std::vector<double> dur, pro;
            std::map<int, int> per_sm;
            for (int i : v) { t0 = std::min(t0, ts[i][0]); t1 = std::max(t1, ts[i][1]); dur.push_back((ts[i][1] - ts[i][0]) / 1e3);
                              pro.push_back(ts[i][2] ? (ts[i][2] - ts[i][0]) / 1e3 : 0); per_sm[(int) ((ts[i][3] >> 32) & 0xffff)]++; }
            std::sort(dur.begin(), dur.end()); std::sort(pro.begin(), pro.end());
            int smax = 0; for (auto& kv : per_sm) smax = std::max(smax, kv.second);
            std::printf("call %d kernel %d: %zu blocks on %zu SMs (max %d an SM), span %.2f us | block us min %.2f med %.2f p90 %.2f max %.2f | prologue med %.2f max %.2f\n",
                        c, (int) (ts[v[0]][3] >> 48), v.size(), per_sm.size(), smax, (t1 - t0) / 1e3, dur.front(), dur[dur.size() / 2], dur[dur.size() * 9 / 10], dur.back(),
                        pro[pro.size() / 2], pro.back());
            // concurrency: blocks resident over time (sampled)
            for (int q = 1; q <= 8; ++q) {
                const unsigned long long at = t0 + (t1 - t0) * q / 9;
                int live = 0; for (int i : v) live += ts[i][0] <= at && ts[i][1] > at;
                std::printf("   at %.1f us: %d blocks live\n", (at - t0) / 1e3, live);
            }
            if (c + 1 < (int) calls.size()) {
                unsigned long long n0 = ~0ull; for (int i : calls[c + 1]) n0 = std::min(n0, ts[i][0]);
                std::printf("   next kernel's first block %.2f us after this one's last ends\n", ((double) n0 - (double) t1) / 1e3);
            }
        }
    }
    return 0;
}
