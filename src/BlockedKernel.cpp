#include "BlockedKernel.h"

#include "Quantizer.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace qlinear {

Matrix<std::int32_t> int8_linear_blocked(const Matrix<std::int8_t>& x,
                                         const PackedMatrix& w) {
    if (x.cols() != w.cols()) {
        throw std::invalid_argument("int8_linear_blocked: X has K = " +
                                    std::to_string(x.cols()) + " but W has K = " +
                                    std::to_string(w.cols()));
    }
    const std::size_t m = x.rows();
    const std::size_t n = w.rows();
    const std::size_t k = x.cols();
    const std::size_t b = w.block();
    Quantizer::check_inner_dim(k);

    Matrix<std::int32_t> acc(m, n, 0);

    for (std::size_t i0 = 0; i0 < m; i0 += b) {          // block of X rows
        const std::size_t i1 = std::min(i0 + b, m);
        for (std::size_t j0 = 0; j0 < n; j0 += b) {      // block of W rows (outputs)
            const std::size_t tile_rows = w.tile_rows(j0);
            for (std::size_t p0 = 0; p0 < k; p0 += b) {  // block of the inner dimension
                const std::size_t tile_cols = w.tile_cols(p0);
                const std::int8_t* tile = w.tile(j0, p0);  // contiguous tile_rows x tile_cols

                for (std::size_t i = i0; i < i1; ++i) {
                    const std::int8_t* x_seg = x.row(i) + p0;
                    std::int32_t* acc_seg = acc.row(i) + j0;
                    for (std::size_t jj = 0; jj < tile_rows; ++jj) {
                        const std::int8_t* w_seg = tile + jj * tile_cols;
                        std::int32_t partial = 0;
                        for (std::size_t pp = 0; pp < tile_cols; ++pp) {
                            partial += static_cast<std::int32_t>(x_seg[pp]) *
                                       static_cast<std::int32_t>(w_seg[pp]);
                        }
                        // Every partial sum has at most K terms of size
                        // <= 127^2, so it fits in INT32 because K was checked.
                        acc_seg[jj] += partial;
                    }
                }
            }
        }
    }
    return acc;
}

}  // namespace qlinear
