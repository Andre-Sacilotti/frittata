// include/strata/kernels/router_fused.hpp - qwen4-solo: the verify window's MoE routing in one launch.
//
// moe_route_window runs the router projection (bf16_gemv_fp32_mmvf_cols: BF16 W [n_expert][n_embd] x FP32 x [n][n_embd])
// and then router_top10 (softmax in FP64, top-k, renormalised weights): two launches on the critical path of every
// layer, 7.6 + 13 us at T = 4 on an RTX 3060.  router_fused_window does both in one: one warp a router row, every
// token's dot from the same weight read; the last block to finish (an atomic counter) picks each token's top k from
// the logits with one warp a token.  The top k is chosen on the logits (softmax is monotone; ties go to the lower
// index, as router_top10's), and the weights are exp(l_i - l_max) / sum over the k chosen: router_top10's
// p_i / sum(p_chosen) with the full softmax denominator cancelled, in FP32.  Not bitwise router_top10's: the dot's
// summation order differs and the weights carry FP32 rounding (~1e-7 relative).
#pragma once

#include <cstdint>

namespace strata::kernels {

/// True when the call fits the kernel: n_tok 1..8, n_expert a multiple of 32 up to 512, k 1..16, n_embd a multiple of
/// 256 up to 8192, and the device is CUDA (not HIP).
bool router_fused_supported(int n_embd, int n_expert, int n_tok, int k);

/// logits [n_tok][n_expert] (written, as the unfused path writes them), ids / weights [n_tok][k].  `site` names the
/// call site (the layer): calls that may run at the same time on one device must pass different sites (each site has
/// its own completion counter).  Returns false (nothing launched) when the call does not fit.
bool router_fused_window(const float* x, const uint16_t* w, float* logits, int n_embd, int n_expert, int n_tok, int k,
                         int32_t* ids, float* weights, int site, void* stream);

}  // namespace strata::kernels
