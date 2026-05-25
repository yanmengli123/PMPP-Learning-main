#include <stdio.h>
#include <cuda_runtime.h>
#include "../../../Common/utils.cuh"
#include "solution.h"

/**
 * CUDA Kernel: Matrix multiplication (row-level)
 * Each thread computes one entire row of the output matrix
 * P = M × N
 */
__global__ void matrixMulRowKernel(float* M, float* N, float* P, int size) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < size) {
        // Compute each element in this row
        for (int col = 0; col < size; ++col) {
            float sum = 0.0f;
            for (int j = 0; j < size; ++j) {
                sum += M[row * size + j] * N[j * size + col];
            }
            P[row * size + col] = sum;
        }
    }
}

/**
 * CUDA Kernel: Matrix multiplication (column-level)
 * Each thread computes one entire column of the output matrix
 * P = M × N
 */
__global__ void matrixMulColKernel(float* M, float* N, float* P, int size) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (col < size) {
        // Compute each element in this column
        for (int row = 0; row < size; ++row) {
            float sum = 0.0f;
            for (int j = 0; j < size; ++j) {
                sum += M[row * size + j] * N[j * size + col];
            }
            P[row * size + col] = sum;
        }
    }
}

/**
 * Host function: Complete matrix multiplication (row-level) workflow
 */
void matrixMultiplyRowDevice(float* h_P, const float* h_M, const float* h_N, int size) {
    // 1. Allocate device memory
    float *d_M, *d_N, *d_P;
    size_t bytes = size * size * sizeof(float);
    
    CHECK_CUDA(cudaMalloc(&d_M, bytes));
    CHECK_CUDA(cudaMalloc(&d_N, bytes));
    CHECK_CUDA(cudaMalloc(&d_P, bytes));
    
    // 2. Copy input data to device
    CHECK_CUDA(cudaMemcpy(d_M, h_M, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_N, h_N, bytes, cudaMemcpyHostToDevice));

    // 3. Configure and launch kernel
    // Each thread processes one row, so we need 'size' threads
    int blockSize = 256;
    int gridSize = (size + blockSize - 1) / blockSize;

    matrixMulRowKernel<<<gridSize, blockSize>>>(d_M, d_N, d_P, size);
    CHECK_LAST_CUDA_ERROR();

    // 4. Wait for GPU to complete
    CHECK_CUDA(cudaDeviceSynchronize());

    // 5. Copy result back to host
    CHECK_CUDA(cudaMemcpy(h_P, d_P, bytes, cudaMemcpyDeviceToHost));

    // 6. Free device memory
    CHECK_CUDA(cudaFree(d_M));
    CHECK_CUDA(cudaFree(d_N));
    CHECK_CUDA(cudaFree(d_P));
}

/**
 * Host function: Complete matrix multiplication (column-level) workflow
 */
void matrixMultiplyColDevice(float* h_P, const float* h_M, const float* h_N, int size) {
    // 1. Allocate device memory
    float *d_M, *d_N, *d_P;
    size_t bytes = size * size * sizeof(float);

    CHECK_CUDA(cudaMalloc(&d_M, bytes));
    CHECK_CUDA(cudaMalloc(&d_N, bytes));
    CHECK_CUDA(cudaMalloc(&d_P, bytes));

    // 2. Copy input data to device
    CHECK_CUDA(cudaMemcpy(d_M, h_M, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_N, h_N, bytes, cudaMemcpyHostToDevice));

    // 3. Configure and launch kernel
    // Each thread processes one column, so we need 'size' threads
    int blockSize = 256;
    int gridSize = (size + blockSize - 1) / blockSize;

    matrixMulColKernel<<<gridSize, blockSize>>>(d_M, d_N, d_P, size);
    CHECK_LAST_CUDA_ERROR();

    // 4. Wait for GPU to complete
    CHECK_CUDA(cudaDeviceSynchronize());

    // 5. Copy result back to host
    CHECK_CUDA(cudaMemcpy(h_P, d_P, bytes, cudaMemcpyDeviceToHost));

    // 6. Free device memory
    CHECK_CUDA(cudaFree(d_M));
    CHECK_CUDA(cudaFree(d_N));
    CHECK_CUDA(cudaFree(d_P));
}
