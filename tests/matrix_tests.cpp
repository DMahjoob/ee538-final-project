// Tests for Matrix<T> and PackedMatrix: construction, bounds checking,
// ownership (copy/move), and the packed tile layout.

#include "Matrix.h"
#include "PackedMatrix.h"
#include "test_support.h"

#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace qlinear;

namespace {

Matrix<std::int8_t> random_int8(std::size_t rows, std::size_t cols, std::uint32_t seed) {
    std::mt19937 rng(seed);
    Matrix<std::int8_t> m(rows, cols);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            m(r, c) = static_cast<std::int8_t>(static_cast<int>(rng() % 255) - 127);
        }
    }
    return m;
}

}  // namespace

int main() {
    test::Runner runner;

    // ---- Matrix<T> ---------------------------------------------------------

    runner.add("Matrix: fill constructor, shape and row-major layout", [] {
        Matrix<float> m(2, 3, 1.5f);
        CHECK(m.rows() == 2 && m.cols() == 3 && m.size() == 6);
        CHECK(m(1, 2) == 1.5f);
        m(1, 0) = 7.0f;
        CHECK(m.values()[3] == 7.0f);  // row 1, column 0 -> index 1*3 + 0
        CHECK(m.row(1)[0] == 7.0f);
    });

    runner.add("Matrix: works with int8, int32 and float element types", [] {
        Matrix<std::int8_t> a(1, 2, std::int8_t{-127});
        Matrix<std::int32_t> b(3, 1, 0);
        Matrix<float> c;
        CHECK(a(0, 1) == -127);
        CHECK(b.size() == 3);
        CHECK(c.empty() && c.rows() == 0 && c.cols() == 0);
    });

    runner.add("Matrix: adopting a buffer checks its size", [] {
        Matrix<int> m(2, 2, std::vector<int>{1, 2, 3, 4});
        CHECK(m(1, 0) == 3);
        CHECK_THROWS(Matrix<int>(2, 2, std::vector<int>{1, 2, 3}), std::invalid_argument);
        CHECK_THROWS(Matrix<int>(1, 1, std::vector<int>{}), std::invalid_argument);
    });

    runner.add("Matrix: at() rejects out-of-range indices", [] {
        Matrix<int> m(2, 3, 0);
        m.at(1, 2) = 5;
        CHECK(m.at(1, 2) == 5);
        CHECK_THROWS(m.at(2, 0), std::out_of_range);
        CHECK_THROWS(m.at(0, 3), std::out_of_range);
        const Matrix<int> empty;
        CHECK_THROWS(empty.at(0, 0), std::out_of_range);
    });

    runner.add("Matrix: rows * cols overflow is rejected before allocating", [] {
        const std::size_t huge = std::numeric_limits<std::size_t>::max() / 2;
        CHECK_THROWS(Matrix<std::int8_t>(huge, 4), std::length_error);
    });

    runner.add("Matrix: copies are deep, moves transfer the buffer", [] {
        Matrix<int> a(2, 2, 1);
        Matrix<int> b = a;  // copy
        b(0, 0) = 9;
        CHECK(a(0, 0) == 1);
        CHECK(a != b);

        const int* buffer = a.data();
        Matrix<int> c = std::move(a);  // move: same storage, no element copy
        CHECK(c.data() == buffer);
        CHECK(c.rows() == 2 && c(1, 1) == 1);
    });

    runner.add("Matrix: release() hands out the buffer and empties the matrix", [] {
        Matrix<int> m(1, 3, std::vector<int>{4, 5, 6});
        const std::vector<int> v = m.release();
        CHECK((v == std::vector<int>{4, 5, 6}));
        CHECK(m.empty() && m.rows() == 0 && m.cols() == 0);
    });

    // ---- PackedMatrix ------------------------------------------------------

    runner.add("PackedMatrix: tile layout of a 4 x 5 matrix with block 2", [] {
        // Values 0..19 row-major, so each value names its original position.
        std::vector<std::int8_t> v(20);
        for (int i = 0; i < 20; ++i) v[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(i);
        const PackedMatrix p = PackedMatrix::pack(Matrix<std::int8_t>(4, 5, v), 2, 0.5f);

        CHECK(p.rows() == 4 && p.cols() == 5 && p.block() == 2 && p.scale() == 0.5f);
        // Tiles in storage order: band 0 (rows 0-1), then band 1 (rows 2-3).
        const std::vector<std::vector<int>> expected = {
            {0, 1, 5, 6}, {2, 3, 7, 8}, {4, 9},          // band 0
            {10, 11, 15, 16}, {12, 13, 17, 18}, {14, 19}  // band 1
        };
        std::size_t t = 0;
        for (std::size_t j0 = 0; j0 < 4; j0 += 2) {
            for (std::size_t p0 = 0; p0 < 5; p0 += 2, ++t) {
                const std::int8_t* tile = p.tile(j0, p0);
                const std::size_t len = p.tile_rows(j0) * p.tile_cols(p0);
                CHECK(len == expected[t].size());
                for (std::size_t e = 0; e < len; ++e) {
                    CHECK(tile[e] == expected[t][e]);
                }
            }
        }
        // The last tile ends exactly at the end of the buffer: no padding.
        CHECK(p.tile(2, 4) + 2 == p.tile(0, 0) + 20);
    });

    runner.add("PackedMatrix: pack/unpack round trip for many shapes and blocks", [] {
        const std::size_t shapes[][2] = {{1, 1}, {1, 7}, {7, 1}, {4, 5}, {16, 16},
                                         {17, 33}, {64, 3}, {3, 64}};
        for (const auto& s : shapes) {
            const Matrix<std::int8_t> w = random_int8(s[0], s[1], 7);
            for (std::size_t block : {1, 2, 3, 4, 8, 16, 100}) {
                const PackedMatrix p = PackedMatrix::pack(w, block, 1.0f);
                CHECK(p.unpack() == w);
                for (std::size_t r = 0; r < s[0]; ++r) {
                    for (std::size_t c = 0; c < s[1]; ++c) {
                        CHECK(p.at(r, c) == w(r, c));
                    }
                }
            }
        }
    });

    runner.add("PackedMatrix: block larger than the matrix is one partial tile", [] {
        const Matrix<std::int8_t> w = random_int8(3, 5, 9);
        const PackedMatrix p = PackedMatrix::pack(w, 64, 1.0f);
        CHECK(p.tile_rows(0) == 3 && p.tile_cols(0) == 5);
        // One tile covering everything is just the row-major matrix.
        for (std::size_t e = 0; e < 15; ++e) {
            CHECK(p.tile(0, 0)[e] == w.values()[e]);
        }
    });

    runner.add("PackedMatrix: storage is N*K bytes plus the scale", [] {
        const PackedMatrix p = PackedMatrix::pack(random_int8(10, 13, 1), 4, 1.0f);
        CHECK(p.storage_bytes() == 10 * 13 + sizeof(float));
        // 4x smaller than the same matrix in float32 (ignoring the scale).
        CHECK(p.storage_bytes() - sizeof(float) == 10 * 13 * sizeof(float) / 4);
    });

    runner.add("PackedMatrix: invalid block size and indices are rejected", [] {
        const Matrix<std::int8_t> w = random_int8(2, 2, 3);
        CHECK_THROWS(PackedMatrix::pack(w, 0, 1.0f), std::invalid_argument);
        const PackedMatrix p = PackedMatrix::pack(w, 2, 1.0f);
        CHECK_THROWS(p.at(2, 0), std::out_of_range);
        CHECK_THROWS(p.at(0, 2), std::out_of_range);
    });

    return runner.run();
}
