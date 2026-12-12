#pragma once
// tc8_mmvq: dense GEMV for a window of 2..8 tokens on INT8 tensor cores (mma.m16n8k32, sm_80+), the cost nearly flat in
// the window size (qwen4-solo, docs/QWEN4_35B.md section 15).  Q5_K, Q6_K and Q8_0 weights read straight into the A fragments;
// x the plain q8_1 blocks of native_quantize_q8_1.  Not bitwise native_mmvq's: the same integer block dots, the float
// sums in another order (about 1e-7 of the output's scale).
//
// Off unless STRATA_TC8 is set: a list of type:n_out:min_t entries split by ';' (n_out 0 = any), e.g.
// "13:0:3;14:0:2;8:8192:3;8:2048:4;8:512:3": Q5_K from 3 columns, Q6_K from 2, Q8_0 8192-row matrices from 3,
// 2048-row ones from 4.

namespace strata::kernels {

/// Whether tc8 takes this GEMV (the STRATA_TC8 table; 2..8 columns, sm_80+).
bool tc8_wants(int ggml_type, int ncols, int n_out);
/// y[t * n_out + r] for t < ncols; false (nothing launched) when the shape, the alignment or the type is not supported.
bool tc8_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
              void* stream);

}  // namespace strata::kernels
