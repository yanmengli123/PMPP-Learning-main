@echo off
REM Compile CUDA program with Visual Studio compiler
nvcc -ccbin "D:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/MSVC/14.51.36223/bin/HostX64/x64/cl.exe" -allow-unsupported-compiler -arch=sm_89 -O3 -std=c++17 -I../../../Common -o test_vector_multiply solution.cu test.cpp

if %errorlevel% equ 0 (
    echo Build successful!
    if "%1"=="run" (
        echo Running...
        test_vector_multiply.exe
    ) else (
        echo Run 'build.bat run' to execute
    )
) else (
    echo Build failed!
)

pause
