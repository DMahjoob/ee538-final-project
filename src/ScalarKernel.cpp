#include "ScalarKernel.h"

#include "Quantizer.h"

#include <stdexcept>
#include <string>

namespace qlinear {

Matrix<std::int32_t> int8_linear_scalar(const Matrix<std::int8_t>& x,
                                        const Matrix<std::int8_t>& w) {
    if (x.cols() != w.cols()) {
        throw std::invalid_argument("int8_linear_scalar: X has K = " +
                                    std::to_string(x.cols()) + " but W has K = " +
                                    std::to_string(w.cols()));
    }
    const std::size_t m = x.rows();
    const std::size_t n = w.rows();
    const std::size_t k = x.cols();
    Quantizer::check_inner_dim(k);

    Matrix<std::int32_t> acc(m, n, 0);
    for (std::size_t i = 0; i < m; ++i) {
        const std::int8_t* x_row = x.row(i);
        for (std::size_t j = 0; j < n; ++j) {
            const std::int8_t* w_row = w.row(j);
            std::int32_t sum = 0;
            for (std::size_t p = 0; p < k; ++p) {
                // Widen before multiplying: 127 * 127 does not fit in int8.
                sum += static_cast<std::int32_t>(x_row[p]) * static_cast<std::int32_t>(w_row[p]);
            }
            acc(i, j) = sum;
        }
    }
    return acc;
}

}  // namespace qlinear
