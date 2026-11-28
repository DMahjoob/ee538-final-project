#pragma once

// Blocked (tiled) INT8 kernel: Y = X * W^T with INT32 accumulation.
//
// The loops over M, N and K are split into blocks of size B (the block size
// W was packed with). For each tile of W, every row of the current X block is
// multiplied against it while the tile is still in cache, instead of
// streaming all of W once per row of X as the scalar kernel does.
//
// Integer addition is exact and associative, so summing the K dimension in
// pieces gives exactly the same INT32 values as the scalar kernel: the two
// kernels must agree bit for bit for every shape and block size.

#include "Matrix.h"
#include "PackedMatrix.h"

#include <cstdint>

namespace qlinear {

// X is M x K (INT8, row-major); W is N x K, tile-packed. Returns the M x N
// INT32 accumulator. Block size is w.block(); edge blocks may be smaller,
// and a block larger than the matrix is one partial block.
//
// Throws std::invalid_argument if X.cols() != W.cols() or K exceeds
// Quantizer::max_safe_inner_dim().
// Time O(M * N * K), extra space O(M * N).
Matrix<std::int32_t> int8_linear_blocked(const Matrix<std::int8_t>& x,
                                         const PackedMatrix& w);

}  // namespace qlinear
