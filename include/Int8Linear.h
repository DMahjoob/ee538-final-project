#pragma once

// INT8 implementations of the LinearOperator interface.
//
//   Int8Linear            abstract: quantize X, run a kernel, dequantize
//   ├─ ScalarInt8Linear   kernel = int8_linear_scalar  (W kept row-major)
//   └─ BlockedInt8Linear  kernel = int8_linear_blocked (W tile-packed)
//
// Int8Linear does the steps both kernels share and times each stage; the
// subclasses only decide how W is stored and which kernel runs (virtual
// store_weights() / run_kernel()). Both use symmetric per-tensor scales from
// Darius's Quantizer, so they produce identical outputs.

#include "LinearOperator.h"
#include "Matrix.h"
#include "PackedMatrix.h"
#include "Quantizer.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace qlinear {

class Int8Linear : public LinearOperator {
public:
    // Scale of the quantized W (valid after prepare()).
    float weight_scale() const { return scale_w_; }

    // Per-call temporaries: the INT8 copy of X (m x K) and the INT32
    // accumulator (m x N).
    std::size_t forward_temp_bytes(std::size_t m) const override;

protected:
    explicit Int8Linear(Quantizer quantizer) : quantizer_(quantizer) {}

    // Quantizes W, then hands it to store_weights().
    void do_prepare(const std::vector<float>& w) final;

    // quantize X -> run_kernel() -> dequantize, timing each stage.
    std::vector<float> do_forward(const std::vector<float>& x, std::size_t m,
                                  StageTimes& times) final;

    // Subclass hooks. qw is the quantized W, out_features() x in_features().
    virtual void store_weights(Matrix<std::int8_t> qw, float scale) = 0;
    virtual Matrix<std::int32_t> run_kernel(const Matrix<std::int8_t>& qx) const = 0;

private:
    Quantizer quantizer_;
    float scale_w_ = 1.0f;
};

class ScalarInt8Linear final : public Int8Linear {
public:
    explicit ScalarInt8Linear(Quantizer quantizer = Quantizer()) : Int8Linear(quantizer) {}

    std::string name() const override { return "scalar"; }
    std::size_t weight_storage_bytes() const override;

protected:
    void store_weights(Matrix<std::int8_t> qw, float scale) override;
    Matrix<std::int32_t> run_kernel(const Matrix<std::int8_t>& qx) const override;

private:
    Matrix<std::int8_t> w_;
};

class BlockedInt8Linear final : public Int8Linear {
public:
    // Throws std::invalid_argument if block == 0.
    explicit BlockedInt8Linear(std::size_t block, Quantizer quantizer = Quantizer());

    std::string name() const override { return "blocked"; }
    std::size_t block() const { return block_; }
    std::size_t weight_storage_bytes() const override;

protected:
    void store_weights(Matrix<std::int8_t> qw, float scale) override;
    Matrix<std::int32_t> run_kernel(const Matrix<std::int8_t>& qx) const override;

private:
    std::size_t block_;
    PackedMatrix w_;
};

}  // namespace qlinear
