#include "Int8Linear.h"

#include "BlockedKernel.h"
#include "ScalarKernel.h"
#include "Stopwatch.h"

#include <stdexcept>
#include <utility>

namespace qlinear {

// ---- Int8Linear: the shared pipeline ----------------------------------------

void Int8Linear::do_prepare(const std::vector<float>& w) {
    QuantizedTensor qw = quantizer_.quantize(w);
    scale_w_ = qw.scale;
    store_weights(Matrix<std::int8_t>(out_features(), in_features(), std::move(qw.values)),
                  qw.scale);
}

std::vector<float> Int8Linear::do_forward(const std::vector<float>& x, std::size_t m,
                                          StageTimes& times) {
    Stopwatch timer;
    QuantizedTensor qx = quantizer_.quantize(x);
    const float scale_x = qx.scale;
    const Matrix<std::int8_t> qx_matrix(m, in_features(), std::move(qx.values));
    times.quantize_x_ms = timer.elapsed_ms();

    timer.restart();
    Matrix<std::int32_t> acc = run_kernel(qx_matrix);
    times.compute_ms = timer.elapsed_ms();

    timer.restart();
    std::vector<float> y = Quantizer::dequantize_accumulator(acc.values(), scale_x, scale_w_);
    times.dequantize_ms = timer.elapsed_ms();
    return y;
}

std::size_t Int8Linear::forward_temp_bytes(std::size_t m) const {
    return m * in_features() * sizeof(std::int8_t) + m * out_features() * sizeof(std::int32_t);
}

// ---- ScalarInt8Linear --------------------------------------------------------

std::size_t ScalarInt8Linear::weight_storage_bytes() const {
    return w_.size() * sizeof(std::int8_t) + sizeof(float);
}

void ScalarInt8Linear::store_weights(Matrix<std::int8_t> qw, float /*scale*/) {
    w_ = std::move(qw);
}

Matrix<std::int32_t> ScalarInt8Linear::run_kernel(const Matrix<std::int8_t>& qx) const {
    return int8_linear_scalar(qx, w_);
}

// ---- BlockedInt8Linear -------------------------------------------------------

BlockedInt8Linear::BlockedInt8Linear(std::size_t block, Quantizer quantizer)
    : Int8Linear(quantizer), block_(block) {
    if (block == 0) {
        throw std::invalid_argument("BlockedInt8Linear: block size must be at least 1");
    }
}

std::size_t BlockedInt8Linear::weight_storage_bytes() const {
    return w_.storage_bytes();
}

void BlockedInt8Linear::store_weights(Matrix<std::int8_t> qw, float scale) {
    w_ = PackedMatrix::pack(qw, block_, scale);
}

Matrix<std::int32_t> BlockedInt8Linear::run_kernel(const Matrix<std::int8_t>& qx) const {
    return int8_linear_blocked(qx, w_);
}

}  // namespace qlinear
