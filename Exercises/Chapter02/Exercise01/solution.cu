#include <stdio.h>
#include <cuda_runtime.h>
#include "../../../Common/utils.cuh"
#include "solution.h"

/**
 * CUDA Kernel: Vector Multiplication
 * Each thread computes one element: C[i] = A[i] * B[i]
 */
__global__ void vectorMultiply(float* c, const float* a, const float* b, int n) {
    // Calculate global thread index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check: ensure no out-of-bounds access
    if (idx < n) {
        c[idx] = a[idx] * b[idx];
    }
}

/**
 * Host function: Complete vector multiplication workflow
 */
void vectorMultiplyDevice(float* h_c, const float* h_a, const float* h_b, int n) {
    // 1. Allocate device memory
    float *d_a, *d_b, *d_c;
    size_t size = n * sizeof(float);

    CHECK_CUDA(cudaMalloc(&d_a, size));
    CHECK_CUDA(cudaMalloc(&d_b, size));
    CHECK_CUDA(cudaMalloc(&d_c, size));

    // 2. Copy input data to device
    CHECK_CUDA(cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice));

    // 3. Configure and launch kernel
    int blockSize = 256;  // 256 threads per block
    int gridSize = (n + blockSize - 1) / blockSize;  // Round up

    vectorMultiply<<<gridSize, blockSize>>>(d_c, d_a, d_b, n);
    CHECK_LAST_CUDA_ERROR();
    
    // 4. Wait for GPU to complete
    CHECK_CUDA(cudaDeviceSynchronize());

    // 5. Copy result back to host
    CHECK_CUDA(cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost));  // This automatically waits

    // 6. Free device memory
    CHECK_CUDA(cudaFree(d_a));
    CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_c));
}
