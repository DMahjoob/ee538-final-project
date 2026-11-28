#pragma once

// Matrix<T>: a dense, row-major 2-D array that owns its storage.
//
// Used with three element types in this project:
//   Matrix<float>        float32 inputs
//   Matrix<std::int8_t>  quantized X and W
//   Matrix<std::int32_t> INT32 accumulators produced by the kernels
//
// RAII: the elements live in a std::vector, so memory is released
// automatically when the Matrix goes out of scope. The compiler-generated
// copy/move operations are correct (rule of zero): copies are deep and
// independent, and moves transfer the buffer without copying elements.

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qlinear {

template <typename T>
class Matrix {
public:
    using value_type = T;

    // Empty 0 x 0 matrix.
    Matrix() = default;

    // rows x cols matrix with every element set to `fill`.
    // Throws std::length_error if rows * cols overflows size_t.
    Matrix(std::size_t rows, std::size_t cols, const T& fill = T{})
        : rows_(rows), cols_(cols), data_(checked_size(rows, cols), fill) {}

    // Takes ownership of an existing row-major buffer (moved, not copied).
    // Throws std::invalid_argument if values.size() != rows * cols.
    Matrix(std::size_t rows, std::size_t cols, std::vector<T> values)
        : rows_(rows), cols_(cols), data_(std::move(values)) {
        if (data_.size() != checked_size(rows, cols)) {
            throw std::invalid_argument(
                "Matrix: " + std::to_string(data_.size()) + " values given for a " +
                std::to_string(rows) + " x " + std::to_string(cols) + " matrix");
        }
    }

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }
    std::size_t size() const { return data_.size(); }
    bool empty() const { return data_.empty(); }

    // Unchecked element access, for inner loops.
    T& operator()(std::size_t r, std::size_t c) { return data_[r * cols_ + c]; }
    const T& operator()(std::size_t r, std::size_t c) const { return data_[r * cols_ + c]; }

    // Checked element access. Throws std::out_of_range.
    T& at(std::size_t r, std::size_t c) {
        check_index(r, c);
        return data_[r * cols_ + c];
    }
    const T& at(std::size_t r, std::size_t c) const {
        check_index(r, c);
        return data_[r * cols_ + c];
    }

    // Pointer to the first element of row r (rows are contiguous).
    T* row(std::size_t r) { return data_.data() + r * cols_; }
    const T* row(std::size_t r) const { return data_.data() + r * cols_; }

    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }

    // Read-only view of the flat row-major buffer.
    const std::vector<T>& values() const { return data_; }

    // Moves the buffer out and leaves this matrix empty (0 x 0). Lets callers
    // hand the result to code that works on flat vectors without a copy.
    std::vector<T> release() {
        rows_ = 0;
        cols_ = 0;
        return std::exchange(data_, {});
    }

    bool operator==(const Matrix& other) const {
        return rows_ == other.rows_ && cols_ == other.cols_ && data_ == other.data_;
    }
    bool operator!=(const Matrix& other) const { return !(*this == other); }

private:
    static std::size_t checked_size(std::size_t rows, std::size_t cols) {
        if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols) {
            throw std::length_error("Matrix: rows * cols overflows size_t");
        }
        return rows * cols;
    }

    void check_index(std::size_t r, std::size_t c) const {
        if (r >= rows_ || c >= cols_) {
            throw std::out_of_range("Matrix: index (" + std::to_string(r) + ", " +
                                    std::to_string(c) + ") is outside a " +
                                    std::to_string(rows_) + " x " + std::to_string(cols_) +
                                    " matrix");
        }
    }

    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<T> data_;
};

}  // namespace qlinear
