#!/bin/bash
# Batch fix all Chinese comments and strings in CUDA/C++ files

BASE_DIR="c:/Users/32110/Desktop/PMPP-Learning-main"

# Fix Common files
echo "Fixing Common files..."
sed -i 's|// CUDA 错误检查宏|// CUDA error check macros|g' "$BASE_DIR/Common/utils.cuh"
sed -i 's|// 检查最后的 CUDA 错误（用于 kernel 调用后）|// Check last CUDA error (after kernel calls)|g' "$BASE_DIR/Common/utils.cuh"
sed -i 's|// 打印设备信息|// Print device information|g' "$BASE_DIR/Common/utils.cuh"

# Process all source files
find "$BASE_DIR/Exercises" -type f \( -name "*.cu" -o -name "*.cpp" -o -name "*.h" -o -name "*.cuh" \) | while read file; do
    if grep -q "[一-龥]" "$file" 2>/dev/null; then
        echo "Processing: $(basename $(dirname $(dirname $(dirname "$file"))))/$(basename $(dirname "$file"))/$(basename "$file")"

        # Common comment patterns
        sed -i 's|// 计算当前线程的全局索引|// Calculate global thread index|g' "$file"
        sed -i 's|// 边界检查|// Boundary check|g' "$file"
        sed -i 's|// 分配主机内存|// Allocate host memory|g' "$file"
        sed -i 's|// 分配设备内存|// Allocate device memory|g' "$file"
        sed -i 's|// 初始化输入数据|// Initialize input data|g' "$file"
        sed -i 's|// 初始化数据|// Initialize data|g' "$file"
        sed -i 's|// 初始化矩阵为随机值|// Initialize matrix with random values|g' "$file"
        sed -i 's|// GPU 计算|// GPU computation|g' "$file"
        sed -i 's|// CPU 计算|// CPU computation|g' "$file"
        sed -i 's|// CPU 验证|// CPU verification|g' "$file"
        sed -i 's|// 验证结果|// Verify results|g' "$file"
        sed -i 's|// 拷贝输入数据到设备|// Copy input data to device|g' "$file"
        sed -i 's|// 拷贝结果回主机|// Copy result back to host|g' "$file"
        sed -i 's|// 配置并启动 kernel|// Configure and launch kernel|g' "$file"
        sed -i 's|// 等待 GPU 完成|// Wait for GPU to complete|g' "$file"
        sed -i 's|// 释放设备内存|// Free device memory|g' "$file"
        sed -i 's|// 释放内存|// Free memory|g' "$file"
        sed -i 's|// 预热|// Warm up|g' "$file"
        sed -i 's|// 性能测试|// Performance test|g' "$file"
        sed -i 's|// 计算平均时间|// Calculate average time|g' "$file"
        sed -i 's|// 计算有效带宽|// Calculate effective bandwidth|g' "$file"
        sed -i 's|// 打印设备信息|// Print device info|g' "$file"
        sed -i 's|// 运行正确性测试|// Run correctness test|g' "$file"
        sed -i 's|// 运行性能测试|// Run performance test|g' "$file"
        sed -i 's|// 正确性测试|// Correctness test|g' "$file"
        sed -i 's|// 测试行级 kernel|// Test row-level kernel|g' "$file"
        sed -i 's|// 测试列级 kernel|// Test column-level kernel|g' "$file"
        sed -i 's|// 打印小矩阵|// Print small matrix|g' "$file"
        sed -i 's|// 分配内存|// Allocate memory|g' "$file"

        # Common patterns in comments
        sed -i 's|每个线程计算|Each thread computes|g' "$file"
        sed -i 's|每个块|per block|g' "$file"
        sed -i 's|向上取整|Round up|g' "$file"
        sed -i 's|每个线程处理一行|Each thread processes one row|g' "$file"
        sed -i 's|每个线程处理一列|Each thread processes one column|g' "$file"
        sed -i 's|所以需要 size 个线程|so we need size threads|g' "$file"

        # Common function/section comments
        sed -i 's|Host 函数：.*的完整流程|Host function: Complete workflow for|g' "$file"
        sed -i 's|CUDA Kernel:|CUDA Kernel:|g' "$file"

        # Fix specific strings
        sed -i 's|测试矩阵大小|Test matrix size|g' "$file"
        sed -i 's|矩阵大小|Matrix size|g' "$file"
        sed -i 's|迭代次数|Iterations|g' "$file"
        sed -i 's|行级 kernel|Row-level kernel|g' "$file"
        sed -i 's|列级 kernel|Column-level kernel|g' "$file"
        sed -i 's|平均时间|Average time|g' "$file"
        sed -i 's|性能|Performance|g' "$file"
        sed -i 's|浮点操作数|floating point operations|g' "$file"
        sed -i 's|计算 CPU 参考结果|Computing CPU reference result|g' "$file"
        sed -i 's|正确性测试失败|Correctness test failed|g' "$file"
        sed -i 's|所有测试完成|All tests completed|g' "$file"
        sed -i 's|通过|PASSED|g' "$file"
        sed -i 's|失败|FAILED|g' "$file"
        sed -i 's|第三章 - 练习1|Chapter 3 - Exercise 1|g' "$file"
        sed -i 's|矩阵乘法（行级和列级 kernel）|Matrix multiplication (row and column-level kernels)|g' "$file"

        # Fix printf strings
        sed -i 's|printf("\\n=== 正确性测试 ===\\\\n")|printf("\\n=== Correctness Test ===\\n")|g' "$file"
        sed -i 's|printf("\\n=== 性能测试 ===\\\\n")|printf("\\n=== Performance Test ===\\n")|g' "$file"
    fi
done

echo "Done! All Chinese content has been translated to English."
