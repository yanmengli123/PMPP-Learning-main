#include <iostream>
#include <cmath>
#include <cstdlib>
#include "../../../Common/timer.h"
#include "../../../Common/utils.cuh"
#include "solution.h"

/**
 * CPU implementation of vector multiplication (for verification)
 */
void vectorMultiplyCPU(float* c, const float* a, const float* b, int n) {
    for (int i = 0; i < n; i++) {
        c[i] = a[i] * b[i];
    }
}

/**
 * Verify result correctness
 */
bool verifyResults(const float* gpu_result, const float* cpu_result, int n, float epsilon = 1e-5) {
    for (int i = 0; i < n; i++) {
        if (fabs(gpu_result[i] - cpu_result[i]) > epsilon) {
            std::cerr << "❌ Mismatch at index " << i << ": "
                      << "GPU = " << gpu_result[i] << ", "
                      << "CPU = " << cpu_result[i] << std::endl;
            return false;
        }
    }
    return true;
}

/**
 * Correctness test
 */
bool testCorrectness() {
    const int N = 1 << 20;  // 1M elements
    printf("\n=== Correctness Test ===\n");
    printf("Testing vector multiplication with %d elements...\n", N);
    
    // Allocate host memory
    float *h_a = new float[N];
    float *h_b = new float[N];
    float *h_c_gpu = new float[N];
    float *h_c_cpu = new float[N];

    // Initialize input data
    for (int i = 0; i < N; i++) {
        h_a[i] = static_cast<float>(i);
        h_b[i] = static_cast<float>(i * 2);
    }

    // GPU computation
    vectorMultiplyDevice(h_c_gpu, h_a, h_b, N);

    // CPU computation (reference result)
    vectorMultiplyCPU(h_c_cpu, h_a, h_b, N);

    // Verify results
    bool passed = verifyResults(h_c_gpu, h_c_cpu, N);
    
    if (passed) {
        std::cout << "✅ Correctness test PASSED!" << std::endl;
    } else {
        std::cout << "❌ Correctness test FAILED!" << std::endl;
    }
    
    // Free memory
    delete[] h_a;
    delete[] h_b;
    delete[] h_c_gpu;
    delete[] h_c_cpu;

    return passed;
}

/**
 * Performance test
 */
void testPerformance() {
    const int N = 1 << 20;  // 1M elements
    const int iterations = 100;
    
    printf("\n=== Performance Test ===\n");
    printf("Data size: %d elements (%.2f MB)\n", N, N * sizeof(float) / 1024.0 / 1024.0);
    printf("Iterations: %d\n", iterations);
    
    // Allocate host memory
    float *h_a = new float[N];
    float *h_b = new float[N];
    float *h_c = new float[N];

    // Initialize data
    for (int i = 0; i < N; i++) {
        h_a[i] = static_cast<float>(i);
        h_b[i] = static_cast<float>(i * 2);
    }

    // Warm up
    vectorMultiplyDevice(h_c, h_a, h_b, N);

    // Performance test
    CudaTimer timer;
    timer.start();
    for (int i = 0; i < iterations; i++) {
        vectorMultiplyDevice(h_c, h_a, h_b, N);
    }
    timer.stop();

    // Calculate average time
    float avgTime = timer.elapsed_ms() / iterations;

    // Calculate effective bandwidth
    // Vector multiplication: read A and B (2 reads), write C (1 write), total 3 memory accesses
    float bytesAccessed = 3.0f * N * sizeof(float);
    float bandwidth = (bytesAccessed / avgTime) / 1e6;  // GB/s
    
    printf("\nResults:\n");
    printf("  Average time per iteration: %.3f ms\n", avgTime);
    printf("  Effective bandwidth: %.2f GB/s\n", bandwidth);
    
    // Free memory
    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
}

int main() {
    // Print device info
    printDeviceInfo();

    // Run correctness test
    if (!testCorrectness()) {
        return 1;
    }

    // Run performance test
    testPerformance();
    
    printf("\n✅ All tests completed successfully!\n");
    return 0;
}
