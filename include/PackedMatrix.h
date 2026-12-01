#pragma once

// PackedMatrix: the quantized weight matrix W (N x K, INT8) rearranged so
// that each block x block tile is contiguous in memory.
//
// Row-major W stores one row after another, so a tile of W is scattered over
// `block` different rows that are K bytes apart. The blocked kernel reads W
// one tile at a time, so packing puts every tile's bytes next to each other:
//
//   W (4 x 5), block 2:            packed order:
//     a b | c d | e                 tile(0,0): a b f g
//     f g | h i | j                 tile(0,2): c d h i
//     ----+-----+--                 tile(0,4): e j
//     k l | m n | o                 tile(2,0): k l p q
//     p q | r s | t                 tile(2,2): m n r s
//                                   tile(2,4): o t
//
// Tiles are stored band by band (rows j0..j0+block), and left to right within
// a band. Each tile is row-major with its true size: edge tiles are smaller
// and are not padded, so the packed buffer holds exactly N * K bytes.
//
// Offset of the tile whose top-left element is (j0, p0):
//     j0 * K            (all earlier bands are complete)
//   + tile_rows(j0) * p0 (earlier tiles in this band are all `block` wide)

#include "Matrix.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qlinear {

class PackedMatrix {
public:
    // Empty matrix (0 x 0). Use pack() to build a real one.
    PackedMatrix() = default;

    // Packs a row-major INT8 matrix into tiles of block x block.
    // `scale` is the quantization scale of w, stored alongside it.
    // Throws std::invalid_argument if block == 0.
    static PackedMatrix pack(const Matrix<std::int8_t>& w, std::size_t block, float scale);

    std::size_t rows() const { return rows_; }    // N
    std::size_t cols() const { return cols_; }    // K
    std::size_t block() const { return block_; }
    float scale() const { return scale_; }

    // Size of the tile that starts at row j0 / column p0 (block, or smaller
    // at the bottom and right edges).
    std::size_t tile_rows(std::size_t j0) const;
    std::size_t tile_cols(std::size_t p0) const;

    // Pointer to the first byte of the tile whose top-left element is
    // (j0, p0). j0 and p0 must be multiples of block(). The tile is
    // tile_rows(j0) x tile_cols(p0), row-major.
    const std::int8_t* tile(std::size_t j0, std::size_t p0) const;

    // Element (r, c) of the original matrix. Throws std::out_of_range.
    std::int8_t at(std::size_t r, std::size_t c) const;

    // Rebuilds the original row-major matrix (used by tests).
    Matrix<std::int8_t> unpack() const;

    // Bytes needed to store this weight matrix: the INT8 values plus the scale.
    std::size_t storage_bytes() const { return data_.size() * sizeof(std::int8_t) + sizeof(float); }

private:
    std::size_t offset(std::size_t r, std::size_t c) const;

    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::size_t block_ = 1;
    float scale_ = 1.0f;
    std::vector<std::int8_t> data_;  // tile-packed, size rows_ * cols_
};

}  // namespace qlinear
