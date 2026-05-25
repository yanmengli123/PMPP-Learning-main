#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../../../Common/utils.cuh"
#include "../../../Common/timer.h"
#include "solution.h"

/**
 * CPU version of matrix multiplication (for correctness verification)
 * P = M × N
 */
void matrixMultiplyCPU(float* P, const float* M, const float* N, int size) {
    for (int row = 0; row < size; ++row) {
        for (int col = 0; col < size; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < size; ++k) {
                sum += M[row * size + k] * N[k * size + col];
            }
            P[row * size + col] = sum;
        }
    }
}

/**
 * Verify if two matrices are equal (allowing floating point error)
 */
bool verifyResults(const float* gpu_result, const float* cpu_result, int size, float epsilon = 1e-3f) {
    int total_elements = size * size;
    for (int i = 0; i < total_elements; ++i) {
        if (fabs(gpu_result[i] - cpu_result[i]) > epsilon) {
            printf("❌ Mismatch at element %d: GPU = %.6f, CPU = %.6f, diff = %.6f\n", 
                   i, gpu_result[i], cpu_result[i], fabs(gpu_result[i] - cpu_result[i]));
            return false;
        }
    }
    return true;
}

/**
 * Initialize matrix with random values
 */
void initializeMatrix(float* matrix, int size) {
    for (int i = 0; i < size * size; ++i) {
        matrix[i] = (float)(rand() % 10);  // Random integers between 0-9
    }
}

/**
 * Print matrix (only for small matrix debugging)
 */
void printMatrix(const float* matrix, int size, const char* name) {
    if (size > 10) {
        printf("%s (too large to print, size = %d×%d)\n", name, size, size);
        return;
    }
    printf("%s (%d×%d):\n", name, size, size);
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            printf("%.2f ", matrix[i * size + j]);
        }
        printf("\n");
    }
    printf("\n");
}

/**
 * Correctness test
 */
bool testCorrectness(int size) {
    printf("\n=== Correctness Test ===\n");
    printf("Test matrix size: %d×%d\n\n", size, size);
    
    // Allocate host memory
    size_t bytes = size * size * sizeof(float);
    float* h_M = (float*)malloc(bytes);
    float* h_N = (float*)malloc(bytes);
    float* h_P_row = (float*)malloc(bytes);
    float* h_P_col = (float*)malloc(bytes);
    float* h_P_cpu = (float*)malloc(bytes);
    
    // Initialize input matrices
    srand(2024);
    initializeMatrix(h_M, size);
    initializeMatrix(h_N, size);

    // Print small matrix (for debugging)
    if (size <= 4) {
        printMatrix(h_M, size, "Matrix M");
        printMatrix(h_N, size, "Matrix N");
    }
    
    // Test row-level kernel
    printf("Testing Row-level kernel...\n");
    matrixMultiplyRowDevice(h_P_row, h_M, h_N, size);

    // Test column-level kernel
    printf("Testing Column-level kernel...\n");
    matrixMultiplyColDevice(h_P_col, h_M, h_N, size);

    // CPU verification
    printf("Computing CPU reference result...\n");
    matrixMultiplyCPU(h_P_cpu, h_M, h_N, size);

    // Print results (small matrix)
    if (size <= 4) {
        printMatrix(h_P_row, size, "Result (Row Kernel)");
        printMatrix(h_P_col, size, "Result (Col Kernel)");
        printMatrix(h_P_cpu, size, "Result (CPU)");
    }
    
    // Verify results
    bool row_correct = verifyResults(h_P_row, h_P_cpu, size);
    bool col_correct = verifyResults(h_P_col, h_P_cpu, size);
    
    printf("\nRow-level kernel: %s\n", row_correct ? "✅ PASSED" : "❌ FAILED");
    printf("Column-level kernel: %s\n", col_correct ? "✅ PASSED" : "❌ FAILED");
    
    // Free memory
    free(h_M);
    free(h_N);
    free(h_P_row);
    free(h_P_col);
    free(h_P_cpu);
    
    return row_correct && col_correct;
}

/**
 * Performance test
 */
void testPerformance(int size, int iterations) {
    printf("\n=== Performance Test ===\n");
    printf("Matrix size: %d×%d\n", size, size);
    printf("Iterations: %d\n\n", iterations);
    
    // Allocate memory
    size_t bytes = size * size * sizeof(float);
    float* h_M = (float*)malloc(bytes);
    float* h_N = (float*)malloc(bytes);
    float* h_P = (float*)malloc(bytes);
    
    initializeMatrix(h_M, size);
    initializeMatrix(h_N, size);
    
    // Warm up
    matrixMultiplyRowDevice(h_P, h_M, h_N, size);
    
    // Test row-level kernel
    CudaTimer timer;
    timer.start();
    for (int i = 0; i < iterations; ++i) {
        matrixMultiplyRowDevice(h_P, h_M, h_N, size);
    }
    timer.stop();
    
    double row_time = timer.elapsed_ms() / iterations;
    double operations = 2.0 * size * size * size;  // Matrix multiplication floating point operations
    double row_gflops = (operations / row_time) / 1e6;  // GFLOPS
    
    printf("Row-level kernel:\n");
    printf("  Average time: %.3f ms\n", row_time);
    printf("  Performance: %.2f GFLOPS\n\n", row_gflops);
    
    // Test column-level kernel
    timer.start();
    for (int i = 0; i < iterations; ++i) {
        matrixMultiplyColDevice(h_P, h_M, h_N, size);
    }
    timer.stop();
    
    double col_time = timer.elapsed_ms() / iterations;
    double col_gflops = (operations / col_time) / 1e6;
    
    printf("Column-level kernel:\n");
    printf("  Average time: %.3f ms\n", col_time);
    printf("  Performance: %.2f GFLOPS\n\n", col_gflops);
    
    // Free memory
    free(h_M);
    free(h_N);
    free(h_P);
}

int main() {
    printf("================================================\n");
    printf("Chapter 3 - Exercise 1: Matrix multiplication (row and column-level kernels)\n");
    printf("================================================\n");
    
    // Print device info
    printDeviceInfo();
    
    // Correctness test (small matrix)
    if (!testCorrectness(64)) {
        printf("\n❌ Correctness test FAILED!\n");
        return 1;
    }

    // Performance test (large matrix)
    testPerformance(512, 10);

    printf("✅ All tests completed!\n\n");
    
    return 0;
}
