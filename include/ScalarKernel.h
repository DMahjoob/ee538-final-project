#pragma once

// Scalar INT8 kernel: Y = X * W^T with INT32 accumulation.
//
// The straightforward triple loop. It is the INT8 baseline that the blocked
// kernel is compared against, both for speed and for exact equality.

#include "Matrix.h"

#include <cstdint>

namespace qlinear {

// X is M x K, W is N x K (both INT8, row-major). Returns the M x N INT32
// accumulator acc[i][j] = sum_p X[i][p] * W[j][p]. No scaling is applied;
// Quantizer::dequantize_accumulator() turns it back into float32.
//
// Throws std::invalid_argument if X.cols() != W.cols() or K exceeds
// Quantizer::max_safe_inner_dim() (the sum could overflow INT32).
// Time O(M * N * K), extra space O(M * N).
Matrix<std::int32_t> int8_linear_scalar(const Matrix<std::int8_t>& x,
                                        const Matrix<std::int8_t>& w);

}  // namespace qlinear
