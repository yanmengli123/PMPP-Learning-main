#!/bin/bash
# Fix Chinese comments in CUDA/C++ files for Windows compilation

# Fix Common/utils.cuh
sed -i 's|// CUDA 错误检查宏|// CUDA error check macros|g' "c:/Users/32110/Desktop/PMPP-Learning-main/Common/utils.cuh"
sed -i 's|// 检查最后的 CUDA 错误（用于 kernel 调用后）|// Check last CUDA error (used after kernel calls)|g' "c:/Users/32110/Desktop/PMPP-Learning-main/Common/utils.cuh"
sed -i 's|// 打印设备信息|// Print device information|g' "c:/Users/32110/Desktop/PMPP-Learning-main/Common/utils.cuh"

# Find and fix all .cu, .cpp, .h, .cuh files in Exercises directory
find "c:/Users/32110/Desktop/PMPP-Learning-main/Exercises" -type f \( -name "*.cu" -o -name "*.cpp" -o -name "*.h" -o -name "*.cuh" \) | while read file; do
    if grep -q "[一-龥]" "$file" 2>/dev/null; then
        echo "Fixing: $file"
        # Common Chinese comment patterns
        sed -i 's|// 计算当前线程的全局索引|// Calculate global thread index|g' "$file"
        sed -i 's|// 边界检查|// Boundary check|g' "$file"
        sed -i 's|// 分配主机内存|// Allocate host memory|g' "$file"
        sed -i 's|// 分配设备内存|// Allocate device memory|g' "$file"
        sed -i 's|// 初始化输入数据|// Initialize input data|g' "$file"
        sed -i 's|// 初始化数据|// Initialize data|g' "$file"
        sed -i 's|// GPU 计算|// GPU computation|g' "$file"
        sed -i 's|// CPU 计算|// CPU computation|g' "$file"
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
        sed -i 's|每个线程计算|Each thread computes|g' "$file"
        sed -i 's|每个块|per block|g' "$file"
        sed -i 's|向上取整|Round up|g' "$file"
    fi
done

echo "Done! All Chinese comments have been translated to English."
