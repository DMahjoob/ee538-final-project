#pragma once

// Optimized float32 kernel: the fair SPEED baseline for the INT8 operators.
//
// reference_linear() is the ACCURACY reference: it sums in double, and the
// compiler may not reorder a floating-point reduction, so that loop cannot be
// vectorized and is far slower than a real float32 kernel. Timing INT8 against
// it would overstate the INT8 speedup. This kernel is what a reasonable
// float32 implementation looks like, so INT8 vs float32 timings are fair:
//
//  - W (N x K) is transposed once to Wt (K x N) during prepare.
//  - Y[i][:] += X[i][p] * Wt[p][:] is an element-wise multiply-add over N with
//    no reduction, so the compiler vectorizes it without reassociation.
//  - Four rows of X are processed per pass over Wt (register blocking), so
//    each Wt row loaded from memory is reused four times.
//
// Accumulation is in float32 (as a float32 deployment would do), so results
// differ from the double-accumulated reference by normal float rounding.

#include <cstddef>
#include <vector>

namespace qlinear {

// Returns the K x N transpose of the row-major N x K matrix w.
// Throws std::invalid_argument if w.size() != n * k.
std::vector<float> transpose(const std::vector<float>& w, std::size_t n, std::size_t k);

// Y = X * W^T given X (m x k) and Wt = W^T (k x n), both row-major.
// Returns Y (m x n). Throws std::invalid_argument on size mismatch.
// Time O(m*n*k), extra space O(m*n) for the result.
std::vector<float> float32_linear(const std::vector<float>& x, const std::vector<float>& wt,
                                  std::size_t m, std::size_t k, std::size_t n);

}  // namespace qlinear
