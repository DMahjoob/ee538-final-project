#include "FloatKernel.h"

#include <stdexcept>
#include <string>

namespace qlinear {

std::vector<float> transpose(const std::vector<float>& w, std::size_t n, std::size_t k) {
    if (w.size() != n * k) {
        throw std::invalid_argument("transpose: " + std::to_string(w.size()) +
                                    " values given for a " + std::to_string(n) + " x " +
                                    std::to_string(k) + " matrix");
    }
    std::vector<float> wt(k * n);
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t p = 0; p < k; ++p) {
            wt[p * n + j] = w[j * k + p];
        }
    }
    return wt;
}

std::vector<float> float32_linear(const std::vector<float>& x, const std::vector<float>& wt,
                                  std::size_t m, std::size_t k, std::size_t n) {
    if (x.size() != m * k) {
        throw std::invalid_argument("float32_linear: X has " + std::to_string(x.size()) +
                                    " values, expected m*k = " + std::to_string(m * k));
    }
    if (wt.size() != k * n) {
        throw std::invalid_argument("float32_linear: Wt has " + std::to_string(wt.size()) +
                                    " values, expected k*n = " + std::to_string(k * n));
    }
    std::vector<float> y(m * n, 0.0f);
    constexpr std::size_t kRows = 4;  // rows of X per pass over Wt

    std::size_t i = 0;
    for (; i + kRows <= m; i += kRows) {
        float* y0 = y.data() + (i + 0) * n;
        float* y1 = y.data() + (i + 1) * n;
        float* y2 = y.data() + (i + 2) * n;
        float* y3 = y.data() + (i + 3) * n;
        const float* x0 = x.data() + (i + 0) * k;
        const float* x1 = x.data() + (i + 1) * k;
        const float* x2 = x.data() + (i + 2) * k;
        const float* x3 = x.data() + (i + 3) * k;
        for (std::size_t p = 0; p < k; ++p) {
            const float a0 = x0[p], a1 = x1[p], a2 = x2[p], a3 = x3[p];
            const float* w_row = wt.data() + p * n;
            for (std::size_t j = 0; j < n; ++j) {
                const float wv = w_row[j];
                y0[j] += a0 * wv;
                y1[j] += a1 * wv;
                y2[j] += a2 * wv;
                y3[j] += a3 * wv;
            }
        }
    }
    for (; i < m; ++i) {  // remaining 0-3 rows
        float* y_row = y.data() + i * n;
        const float* x_row = x.data() + i * k;
        for (std::size_t p = 0; p < k; ++p) {
            const float a = x_row[p];
            const float* w_row = wt.data() + p * n;
            for (std::size_t j = 0; j < n; ++j) {
                y_row[j] += a * w_row[j];
            }
        }
    }
    return y;
}

}  // namespace qlinear
