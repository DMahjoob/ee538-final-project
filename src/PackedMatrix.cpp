#include "PackedMatrix.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace qlinear {

PackedMatrix PackedMatrix::pack(const Matrix<std::int8_t>& w, std::size_t block,
                                float scale) {
    if (block == 0) {
        throw std::invalid_argument("PackedMatrix: block size must be at least 1");
    }
    PackedMatrix p;
    p.rows_ = w.rows();
    p.cols_ = w.cols();
    p.block_ = block;
    p.scale_ = scale;
    p.data_.resize(w.size());

    // Walk the tiles in storage order and copy each one in, row by row.
    std::size_t out = 0;
    for (std::size_t j0 = 0; j0 < p.rows_; j0 += block) {
        const std::size_t tr = p.tile_rows(j0);
        for (std::size_t p0 = 0; p0 < p.cols_; p0 += block) {
            const std::size_t tc = p.tile_cols(p0);
            for (std::size_t jj = 0; jj < tr; ++jj) {
                const std::int8_t* src = w.row(j0 + jj) + p0;
                std::copy(src, src + tc, p.data_.begin() + static_cast<std::ptrdiff_t>(out));
                out += tc;
            }
        }
    }
    return p;
}

std::size_t PackedMatrix::tile_rows(std::size_t j0) const {
    return std::min(block_, rows_ - j0);
}

std::size_t PackedMatrix::tile_cols(std::size_t p0) const {
    return std::min(block_, cols_ - p0);
}

const std::int8_t* PackedMatrix::tile(std::size_t j0, std::size_t p0) const {
    return data_.data() + j0 * cols_ + tile_rows(j0) * p0;
}

std::size_t PackedMatrix::offset(std::size_t r, std::size_t c) const {
    const std::size_t j0 = r - r % block_;  // first row of r's tile
    const std::size_t p0 = c - c % block_;  // first column of c's tile
    return j0 * cols_ + tile_rows(j0) * p0 + (r - j0) * tile_cols(p0) + (c - p0);
}

std::int8_t PackedMatrix::at(std::size_t r, std::size_t c) const {
    if (r >= rows_ || c >= cols_) {
        throw std::out_of_range("PackedMatrix: index (" + std::to_string(r) + ", " +
                                std::to_string(c) + ") is outside a " +
                                std::to_string(rows_) + " x " + std::to_string(cols_) +
                                " matrix");
    }
    return data_[offset(r, c)];
}

Matrix<std::int8_t> PackedMatrix::unpack() const {
    Matrix<std::int8_t> w(rows_, cols_);
    for (std::size_t r = 0; r < rows_; ++r) {
        for (std::size_t c = 0; c < cols_; ++c) {
            w(r, c) = data_[offset(r, c)];
        }
    }
    return w;
}

}  // namespace qlinear
