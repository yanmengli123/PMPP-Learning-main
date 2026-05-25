#ifndef SOLUTION_H
#define SOLUTION_H

/**
 * Device function declaration for vector multiplication
 * Implemented in solution.cu, called in test.cpp
 *
 * @param h_c Output vector (host memory)
 * @param h_a Input vector A (host memory)
 * @param h_b Input vector B (host memory)
 * @param n   Vector length
 */
void vectorMultiplyDevice(float* h_c, const float* h_a, const float* h_b, int n);

#endif // SOLUTION_H
