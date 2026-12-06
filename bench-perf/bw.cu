#include <cstdio>
#include <cuda_runtime.h>
__global__ void rd(const uint4* __restrict__ p, size_t n, unsigned* out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint4 v = __ldg(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678) out[0] = acc;
}
int main() {
    for (int dev = 0; dev < 2; ++dev) {
        cudaSetDevice(dev);
        size_t big = 1ull << 30; uint4* p; unsigned* o; cudaMalloc(&p, big); cudaMalloc(&o, 4); cudaMemset(p, 1, big);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        size_t sizes[] = {512u << 10, 2u << 20, 4u << 20, 11u << 20, 32u << 20, 128u << 20, 1u << 30};
        for (size_t s : sizes) {
            size_t n = s / 16; int reps = s >= (128u << 20) ? 20 : 400;
            int blocks = 28 * 16;  // 28 SMs on a 3060
            // each rep reads a different window so L2 (3 MiB) does not serve it
            size_t windows = big / s;
            rd<<<blocks, 256>>>(p, n, o); cudaDeviceSynchronize();
            cudaEventRecord(a);
            for (int r = 0; r < reps; ++r) rd<<<blocks, 256>>>(p + (r % windows) * n, n, o);
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b);
            printf("GPU%d read %8.2f MiB: %7.1f us/kernel  %6.1f GB/s\n", dev, s / 1048576.0, ms * 1000 / reps, (double) s * reps / (ms * 1e6));
        }
        cudaFree(p);
    }
}
