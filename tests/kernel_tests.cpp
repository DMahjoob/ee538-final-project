// Tests for the INT8 kernels and the INT8 operators:
//  - golden INT32 accumulators for the proposal's example
//  - scalar kernel against an independent 64-bit computation
//  - blocked == scalar, bit for bit, for many shapes and block sizes
//  - INT32 accumulation at the overflow limit
//  - the operators through the LinearOperator interface: accuracy, stage
//    times, storage, misuse

#include "BlockedKernel.h"
#include "DataGenerator.h"
#include "Int8Linear.h"
#include "LinearOperator.h"
#include "PackedMatrix.h"
#include "QuantError.h"
#include "Quantizer.h"
#include "ReferenceKernel.h"
#include "ScalarKernel.h"
#include "test_support.h"

#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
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

// Independent check: same sum computed in 64-bit with a different loop order.
std::vector<std::int64_t> wide_linear(const Matrix<std::int8_t>& x, const Matrix<std::int8_t>& w) {
    std::vector<std::int64_t> y(x.rows() * w.rows(), 0);
    for (std::size_t p = 0; p < x.cols(); ++p) {
        for (std::size_t i = 0; i < x.rows(); ++i) {
            for (std::size_t j = 0; j < w.rows(); ++j) {
                y[i * w.rows() + j] += static_cast<std::int64_t>(x(i, p)) * w(j, p);
            }
        }
    }
    return y;
}

// Golden example from the proposal: X = [[1, -2]], W = [[0.5, 1], [-1, 0.25]].
const std::vector<float> kGoldenX = {1.0f, -2.0f};
const std::vector<float> kGoldenW = {0.5f, 1.0f, -1.0f, 0.25f};

}  // namespace

int main() {
    test::Runner runner;

    // ---- kernels -----------------------------------------------------------

    runner.add("golden example: INT32 accumulators are [-12033, -12192]", [] {
        // scale_x = 2/127 -> qx = [round(63.5), -127] = [64, -127]
        // scale_w = 1/127 -> qw = [[64, 127], [-127, round(31.75)]] = [[64, 127], [-127, 32]]
        // acc = [64*64 - 127*127, 64*(-127) - 127*32] = [-12033, -12192]
        const Quantizer q;
        const QuantizedTensor qx = q.quantize(kGoldenX);
        const QuantizedTensor qw = q.quantize(kGoldenW);
        CHECK((qx.values == std::vector<std::int8_t>{64, -127}));
        CHECK((qw.values == std::vector<std::int8_t>{64, 127, -127, 32}));

        const Matrix<std::int8_t> x(1, 2, qx.values);
        const Matrix<std::int8_t> w(2, 2, qw.values);
        const std::vector<std::int32_t> expected = {-12033, -12192};
        CHECK(int8_linear_scalar(x, w).values() == expected);
        for (std::size_t block : {1, 2, 64}) {
            CHECK(int8_linear_blocked(x, PackedMatrix::pack(w, block, qw.scale)).values() ==
                  expected);
        }
    });

    runner.add("scalar kernel: hand-computed non-square case", [] {
        // X (2 x 3), W (4 x 3): rows of W pick out columns / sum them.
        const Matrix<std::int8_t> x(2, 3, std::vector<std::int8_t>{1, 2, 3, -1, 0, 2});
        const Matrix<std::int8_t> w(4, 3, std::vector<std::int8_t>{1, 0, 0,
                                                                    0, 1, 0,
                                                                    0, 0, 1,
                                                                    1, 1, 1});
        const Matrix<std::int32_t> acc = int8_linear_scalar(x, w);
        CHECK(acc.rows() == 2 && acc.cols() == 4);
        CHECK((acc.values() == std::vector<std::int32_t>{1, 2, 3, 6, -1, 0, 2, 1}));
    });

    runner.add("scalar kernel matches an independent 64-bit computation", [] {
        const Matrix<std::int8_t> x = random_int8(9, 70, 1);
        const Matrix<std::int8_t> w = random_int8(13, 70, 2);
        const Matrix<std::int32_t> acc = int8_linear_scalar(x, w);
        const std::vector<std::int64_t> wide = wide_linear(x, w);
        for (std::size_t i = 0; i < wide.size(); ++i) {
            CHECK(static_cast<std::int64_t>(acc.values()[i]) == wide[i]);
        }
    });

    runner.add("blocked == scalar bit for bit: shapes x block sizes", [] {
        // Non-square, 1-wide, prime and power-of-two sizes; blocks that divide
        // the sizes, that do not, block 1, and blocks larger than the matrix.
        const std::size_t shapes[][3] = {  // M, K, N
            {1, 1, 1}, {1, 2, 2}, {7, 33, 12}, {1, 64, 64}, {64, 1, 64},
            {13, 17, 19}, {32, 32, 32}, {65, 100, 31}, {3, 128, 5}};
        int cases = 0;
        for (const auto& s : shapes) {
            const Matrix<std::int8_t> x = random_int8(s[0], s[1], 11);
            const Matrix<std::int8_t> w = random_int8(s[2], s[1], 12);
            const Matrix<std::int32_t> expected = int8_linear_scalar(x, w);
            for (std::size_t block : {1, 2, 3, 7, 16, 32, 64, 1000}) {
                const Matrix<std::int32_t> got =
                    int8_linear_blocked(x, PackedMatrix::pack(w, block, 1.0f));
                if (got != expected) {
                    std::cerr << "  mismatch at M=" << s[0] << " K=" << s[1] << " N=" << s[2]
                              << " block=" << block << "\n";
                }
                CHECK(got == expected);
                ++cases;
            }
        }
        CHECK(cases == 72);
    });

    runner.add("INT32 accumulation at the overflow limit (K = 133144)", [] {
        // Worst case: every product is +127*127 (or -127*127). The sum is
        // 133144 * 16129 = 2147479576, just below INT32_MAX = 2147483647.
        // UBSan in the sanitizer build would flag any signed overflow here.
        const std::size_t k = Quantizer::max_safe_inner_dim();
        const Matrix<std::int8_t> x(1, k, std::int8_t{127});
        const Matrix<std::int8_t> w_pos(2, k, std::int8_t{127});
        Matrix<std::int8_t> w_mixed(2, k, std::int8_t{127});
        for (std::size_t p = 0; p < k; ++p) w_mixed(1, p) = -127;

        const std::int32_t max_sum = 2147479576;
        CHECK((int8_linear_scalar(x, w_pos).values() ==
               std::vector<std::int32_t>{max_sum, max_sum}));
        CHECK((int8_linear_scalar(x, w_mixed).values() ==
               std::vector<std::int32_t>{max_sum, -max_sum}));
        CHECK(int8_linear_blocked(x, PackedMatrix::pack(w_mixed, 64, 1.0f)) ==
              int8_linear_scalar(x, w_mixed));
    });

    runner.add("kernels reject mismatched K and K above the INT32-safe limit", [] {
        const Matrix<std::int8_t> x(2, 3, std::int8_t{1});
        const Matrix<std::int8_t> w(2, 4, std::int8_t{1});
        CHECK_THROWS(int8_linear_scalar(x, w), std::invalid_argument);
        CHECK_THROWS(int8_linear_blocked(x, PackedMatrix::pack(w, 2, 1.0f)),
                     std::invalid_argument);

        const std::size_t too_big = Quantizer::max_safe_inner_dim() + 1;
        const Matrix<std::int8_t> xb(1, too_big, std::int8_t{0});
        const Matrix<std::int8_t> wb(1, too_big, std::int8_t{0});
        CHECK_THROWS(int8_linear_scalar(xb, wb), std::invalid_argument);
        CHECK_THROWS(int8_linear_blocked(xb, PackedMatrix::pack(wb, 64, 1.0f)),
                     std::invalid_argument);
    });

    runner.add("zero inputs give zero accumulators", [] {
        const Matrix<std::int8_t> x(3, 5, std::int8_t{0});
        const Matrix<std::int8_t> w = random_int8(4, 5, 3);
        const Matrix<std::int32_t> zeros(3, 4, 0);
        CHECK(int8_linear_scalar(x, w) == zeros);
        CHECK(int8_linear_blocked(x, PackedMatrix::pack(w, 2, 1.0f)) == zeros);
    });

    // ---- operators ---------------------------------------------------------

    runner.add("make_operator builds the INT8 operators", [] {
        const std::vector<std::string> names = available_operators();
        CHECK((names ==
               std::vector<std::string>{"reference", "float32", "scalar", "blocked"}));
        CHECK(make_operator("scalar", 64)->name() == "scalar");
        auto blocked = make_operator("blocked", 16);
        CHECK(blocked->name() == "blocked");
        CHECK(dynamic_cast<BlockedInt8Linear&>(*blocked).block() == 16);
        CHECK_THROWS(BlockedInt8Linear(0), std::invalid_argument);
    });

    runner.add("golden example through the INT8 operators is close to [-1.5, -1.5]", [] {
        for (const char* name : {"scalar", "blocked"}) {
            std::unique_ptr<LinearOperator> op = make_operator(name, 64);
            op->prepare(kGoldenW, 2, 2);
            const std::vector<float> y = op->forward(kGoldenX, 1);
            CHECK(y.size() == 2);
            // acc * scale_x * scale_w = -12033 * (2/127) * (1/127) = -1.4921...
            CHECK_NEAR(y[0], -12033.0 * 2.0 / (127.0 * 127.0), 1e-6);
            CHECK_NEAR(y[1], -12192.0 * 2.0 / (127.0 * 127.0), 1e-6);
            CHECK(measure_error({-1.5f, -1.5f}, y).max_relative < 0.01);
        }
    });

    runner.add("scalar and blocked operators give identical float outputs", [] {
        DataGenerator gen(538);
        const auto spec = DistributionSpec::defaults(Distribution::NormalOutliers);
        const std::size_t m = 9, k = 75, n = 21;
        const auto x = gen.generate(spec, m, k);
        const auto w = gen.generate(spec, n, k);
        auto scalar = make_operator("scalar", 1);
        scalar->prepare(w, n, k);
        const std::vector<float> expected = scalar->forward(x, m);
        for (std::size_t block : {1, 4, 16, 64, 128}) {
            auto blocked = make_operator("blocked", block);
            blocked->prepare(w, n, k);
            CHECK(blocked->forward(x, m) == expected);
        }
    });

    runner.add("accuracy vs float32 reference: uniform < 1%, normal < 2.5%", [] {
        for (std::size_t size : {64, 256}) {
            for (Distribution dist : {Distribution::Uniform, Distribution::Normal}) {
                DataGenerator gen(538);
                const auto spec = DistributionSpec::defaults(dist);
                const auto x = gen.generate(spec, size, size);
                const auto w = gen.generate(spec, size, size);
                const auto y_ref = reference_linear(x, w, size, size, size);
                const double bound = dist == Distribution::Uniform ? 0.01 : 0.025;
                for (const char* name : {"scalar", "blocked"}) {
                    auto op = make_operator(name, 32);
                    op->prepare(w, size, size);
                    const double err = measure_error(y_ref, op->forward(x, size)).relative_fro;
                    CHECK(err < bound);
                }
            }
        }
    });

    runner.add("stage times and weight storage are reported", [] {
        DataGenerator gen(9);
        const auto spec = DistributionSpec::defaults(Distribution::Uniform);
        for (const char* name : {"scalar", "blocked"}) {
            auto op = make_operator(name, 32);
            op->prepare(gen.generate(spec, 128, 96), 128, 96);
            (void)op->forward(gen.generate(spec, 64, 96), 64);
            const StageTimes& t = op->last_times();
            CHECK(t.prepare_ms > 0.0);
            CHECK(t.quantize_x_ms > 0.0);
            CHECK(t.compute_ms > 0.0);
            CHECK(t.dequantize_ms > 0.0);
            CHECK(t.total_ms >= t.quantize_x_ms + t.compute_ms + t.dequantize_ms);
            // INT8 weights: 1 byte per value + one float scale, vs 4 bytes each.
            CHECK(op->weight_storage_bytes() == 128 * 96 + sizeof(float));
        }
        auto ref = make_operator("reference", 1);
        ref->prepare(gen.generate(spec, 128, 96), 128, 96);
        CHECK(ref->weight_storage_bytes() == 128 * 96 * sizeof(float));
    });

    runner.add("INT8 operators: misuse is rejected, re-prepare and reuse work", [] {
        for (const char* name : {"scalar", "blocked"}) {
            auto op = make_operator(name, 4);
            CHECK_THROWS(op->forward({1.0f}, 1), std::logic_error);
            CHECK_THROWS(op->prepare({1.0f, 2.0f, 3.0f}, 2, 2), std::invalid_argument);
            op->prepare({1.0f, 2.0f}, 1, 2);
            CHECK_THROWS(op->forward({1.0f, 2.0f, 3.0f}, 1), std::invalid_argument);
            // Different batch sizes with the same weights.
            CHECK(op->forward({1.0f, 1.0f}, 1).size() == 1);
            CHECK(op->forward({1.0f, 1.0f, 2.0f, 2.0f}, 2).size() == 2);
            // A new prepare() replaces the weights and shape.
            op->prepare({1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f}, 3, 2);
            CHECK(op->forward({2.0f, 3.0f}, 1).size() == 3);
        }
    });

    runner.add("all-zero inputs give zero output through the operators", [] {
        for (const char* name : {"scalar", "blocked"}) {
            auto op = make_operator(name, 2);
            op->prepare(std::vector<float>(12, 0.0f), 3, 4);
            CHECK((op->forward(std::vector<float>(8, 0.0f), 2) == std::vector<float>(6, 0.0f)));
        }
    });

    return runner.run();
}
