// src/kernels/cpu/frittata_i8_cpu_stubs.cpp - FRITTATA: upstream Strata's AVX-512 int8 CPU expert path, absent.
//
// The prompt path FRITTATA took from upstream Strata (7db50583b, src/prefill/) can hand part of the routed experts to the
// CPU with AVX-512 int8 kernels, behind i8_cpu_avx512_supported().  FRITTATA does not carry those kernels: the probe says
// no, so prefill.cpp never takes that branch, and the other three entry points abort if anything reaches them anyway.
#include "strata/kernels/cpu/kq_avx512.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::kernels::cpu {

bool i8_cpu_avx512_supported(int, int) noexcept { return false; }

static void absent(const char* what) {
    std::fprintf(stderr, "%s: this build has no AVX-512 int8 CPU expert path (i8_cpu_avx512_supported is false)\n", what);
    std::abort();
}

void i8_cpu_avx512_quantize(const float*, void*, int) { absent("i8_cpu_avx512_quantize"); }
void i8_cpu_avx512_expert(int, int, int, int, const uint8_t*, size_t, size_t, size_t, size_t, const void* const*, int, float* const*) {
    absent("i8_cpu_avx512_expert");
}
void i8_cpu_avx512_expert_wide(int, int, int, int, const uint8_t*, size_t, size_t, size_t, size_t, const uint8_t* const*, int,
                               float* const*) {
    absent("i8_cpu_avx512_expert_wide");
}

}  // namespace strata::kernels::cpu
