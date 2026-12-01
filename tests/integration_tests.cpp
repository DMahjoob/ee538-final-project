// Integration tests: the LinearOperator interface (virtual dispatch, stage
// timing, error handling, memory estimates), the optimized float32 baseline,
// and the benchmark driver. The INT8 operators' golden values, exactness and
// accuracy bounds are tested in kernel_tests.cpp.

#include "Benchmark.h"
#include "DataGenerator.h"
#include "FloatKernel.h"
#include "LinearOperator.h"
#include "QuantError.h"
#include "Quantizer.h"
#include "ReferenceKernel.h"
#include "test_support.h"

#include <algorithm>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qlinear;

namespace {

std::size_t count_data_rows(const std::string& csv) {
    return static_cast<std::size_t>(std::count(csv.begin(), csv.end(), '\n')) - 1;
}

}  // namespace

int main() {
    test::Runner runner;

    runner.add("operators are used through the LinearOperator base class", [] {
        std::unique_ptr<LinearOperator> op = make_operator("reference", 64);
        CHECK(op->name() == "reference");
        CHECK(!op->prepared());
        op->prepare({0.5f, 1.0f, -1.0f, 0.25f}, 2, 2);
        CHECK(op->prepared());
        CHECK(op->out_features() == 2 && op->in_features() == 2);
        const std::vector<float> y = op->forward({1.0f, -2.0f}, 1);
        CHECK((y == std::vector<float>{-1.5f, -1.5f}));
        CHECK(op->weight_storage_bytes() == 4 * sizeof(float));
    });

    runner.add("forward agrees with reference_linear on random non-square input", [] {
        DataGenerator gen(5);
        const auto spec = DistributionSpec::defaults(Distribution::Normal);
        const std::size_t m = 7, k = 33, n = 12;
        const auto x = gen.generate(spec, m, k);
        const auto w = gen.generate(spec, n, k);
        auto op = make_operator("reference", 16);
        op->prepare(w, n, k);
        CHECK(op->forward(x, m) == reference_linear(x, w, m, k, n));
        // The operator can be reused with a different batch size.
        CHECK(op->forward(gen.generate(spec, 1, k), 1).size() == n);
    });

    runner.add("stage times are recorded and consistent", [] {
        DataGenerator gen(9);
        const auto spec = DistributionSpec::defaults(Distribution::Uniform);
        auto op = make_operator("reference", 64);
        op->prepare(gen.generate(spec, 128, 128), 128, 128);
        (void)op->forward(gen.generate(spec, 64, 128), 64);
        const StageTimes& t = op->last_times();
        CHECK(t.prepare_ms >= 0.0);
        CHECK(t.compute_ms > 0.0);
        CHECK(t.total_ms >= t.compute_ms);
        CHECK(t.overhead_ms() >= 0.0);
        CHECK(t.quantize_x_ms == 0.0 && t.dequantize_ms == 0.0);  // float32 path
    });

    runner.add("misuse is rejected", [] {
        auto op = make_operator("reference", 64);
        CHECK_THROWS(op->forward({1.0f}, 1), std::logic_error);  // before prepare()
        CHECK_THROWS(op->prepare({1.0f, 2.0f, 3.0f}, 2, 2), std::invalid_argument);
        CHECK_THROWS(op->prepare({}, 0, 2), std::invalid_argument);
        op->prepare({1.0f, 2.0f}, 1, 2);
        CHECK_THROWS(op->forward({1.0f, 2.0f, 3.0f}, 1), std::invalid_argument);
        CHECK_THROWS(op->forward({}, 0), std::invalid_argument);
        CHECK_THROWS(op->prepare(std::vector<float>(Quantizer::max_safe_inner_dim() + 1),
                                 1, Quantizer::max_safe_inner_dim() + 1),
                     std::invalid_argument);
    });

    runner.add("make_operator validates its arguments", [] {
        CHECK_THROWS(make_operator("fast", 64), std::invalid_argument);
        CHECK_THROWS(make_operator("reference", 0), std::invalid_argument);
        for (const std::string& name : available_operators()) {
            CHECK(make_operator(name, 32)->name().size() > 0);
        }
    });

    runner.add("transpose: hand-computed 2 x 3 and size check", [] {
        CHECK((transpose({1, 2, 3, 4, 5, 6}, 2, 3) == std::vector<float>{1, 4, 2, 5, 3, 6}));
        CHECK((transpose({7}, 1, 1) == std::vector<float>{7}));
        CHECK_THROWS(transpose({1, 2, 3}, 2, 2), std::invalid_argument);
    });

    runner.add("float32 kernel matches the reference (all row remainders, non-square)", [] {
        // m = 1..9 exercises the 4-row blocks and every 0-3 row remainder.
        DataGenerator gen(21);
        const auto spec = DistributionSpec::defaults(Distribution::Normal);
        for (std::size_t m = 1; m <= 9; ++m) {
            const std::size_t k = 37, n = 11;
            const auto x = gen.generate(spec, m, k);
            const auto w = gen.generate(spec, n, k);
            const auto y = float32_linear(x, transpose(w, n, k), m, k, n);
            const auto y_ref = reference_linear(x, w, m, k, n);
            // float32 vs double accumulation: only rounding differences.
            CHECK(measure_error(y_ref, y).relative_fro < 1e-6);
        }
        CHECK_THROWS(float32_linear({1, 2}, {1, 2, 3}, 1, 2, 2), std::invalid_argument);
    });

    runner.add("float32 operator: golden example, storage, timing, misuse", [] {
        std::unique_ptr<LinearOperator> op = make_operator("float32", 1);
        CHECK(op->name() == "float32");
        CHECK_THROWS(op->forward({1.0f, -2.0f}, 1), std::logic_error);
        op->prepare({0.5f, 1.0f, -1.0f, 0.25f}, 2, 2);
        CHECK((op->forward({1.0f, -2.0f}, 1) == std::vector<float>{-1.5f, -1.5f}));
        CHECK(op->weight_storage_bytes() == 4 * sizeof(float));
        CHECK(op->forward_temp_bytes(1) == 0);
        CHECK(op->last_times().compute_ms >= 0.0);
        CHECK(op->last_times().quantize_x_ms == 0.0);
        CHECK_THROWS(op->forward({1.0f}, 1), std::invalid_argument);
    });

    runner.add("float32 and reference agree on a larger random case", [] {
        DataGenerator gen(538);
        const auto spec = DistributionSpec::defaults(Distribution::Uniform);
        const std::size_t m = 64, k = 256, n = 96;
        const auto x = gen.generate(spec, m, k);
        const auto w = gen.generate(spec, n, k);
        auto fast = make_operator("float32", 1);
        auto ref = make_operator("reference", 1);
        fast->prepare(w, n, k);
        ref->prepare(w, n, k);
        CHECK(measure_error(ref->forward(x, m), fast->forward(x, m)).relative_fro < 1e-6);
    });

    runner.add("per-call memory estimates", [] {
        // INT8 temporaries: the INT8 copy of X (m*k bytes) + INT32 accumulator
        // (4*m*n bytes). The float32 operators allocate only the output.
        const std::size_t m = 3, k = 5, n = 7;
        const std::vector<float> w(n * k, 1.0f);
        for (const char* name : {"scalar", "blocked"}) {
            auto op = make_operator(name, 4);
            op->prepare(w, n, k);
            CHECK(op->forward_temp_bytes(m) == m * k + 4 * m * n);
        }
        for (const char* name : {"reference", "float32"}) {
            auto op = make_operator(name, 4);
            op->prepare(w, n, k);
            CHECK(op->forward_temp_bytes(m) == 0);
        }
    });

    runner.add("summarize computes order statistics", [] {
        const Summary s = summarize({5.0, 1.0, 3.0, 2.0, 4.0});
        CHECK(s.n == 5);
        CHECK(s.median == 3.0 && s.min == 1.0 && s.max == 5.0 && s.mean == 3.0);
        CHECK(s.q1 == 2.0 && s.q3 == 4.0 && s.iqr() == 2.0);
        const Summary even = summarize({1.0, 2.0, 3.0, 4.0});
        CHECK(even.median == 2.5);
        CHECK_THROWS(summarize({}), std::invalid_argument);
    });

    runner.add("collect_repeated runs warm-up then measured repetitions", [] {
        int calls = 0;
        const auto reps = collect_repeated([&](int rep) { ++calls; return rep; }, 2, 3);
        CHECK(calls == 5);
        CHECK((reps == std::vector<int>{0, 1, 2}));
        const auto times = time_repeated([] {}, 0, 4);
        CHECK(times.size() == 4);
    });

    runner.add("benchmark driver writes one CSV row per repetition", [] {
        ExperimentConfig config = quick_config();
        config.sizes = {4, 8};
        config.reps = 3;
        config.operators = {"reference"};
        config.batches.clear();
        std::ostringstream csv;
        std::ostringstream log;
        const std::size_t rows = run_experiments(config, csv, log);
        // 2 dists x 2 shapes x 2 sizes x 1 operator x 3 reps
        CHECK(rows == 24);
        std::istringstream lines(csv.str());
        std::string header;
        std::getline(lines, header);
        CHECK(header.rfind("seed,dist,shape,m,k,n,operator,block,rep,", 0) == 0);
        std::size_t data_lines = 0;
        std::string line;
        while (std::getline(lines, line)) {
            ++data_lines;
            CHECK(std::count(line.begin(), line.end(), ',') ==
                  static_cast<long>(csv_columns().size() - 1));
        }
        CHECK(data_lines == rows);
    });

    runner.add("benchmark batch sweep: one case per M, every operator and block", [] {
        ExperimentConfig config = quick_config();
        config.sizes.clear();  // batch sweep only
        config.batches = {1, 3};
        config.batch_dim = 16;
        config.blocks = {4, 8};
        config.reps = 2;
        std::ostringstream csv;
        std::ostringstream log;
        const std::size_t rows = run_experiments(config, csv, log);
        // 2 batches x (reference + float32 + scalar + 2 blocked) x 2 reps
        CHECK(rows == 20);
        CHECK(count_data_rows(csv.str()) == 20);
        CHECK(csv.str().find("batch,3,16,16,blocked,8,1,") != std::string::npos);
    });

    runner.add("benchmark records memory columns", [] {
        ExperimentConfig config = quick_config();
        config.sizes = {8};
        config.shapes = {Shape::Square};
        config.dists = {Distribution::Uniform};
        config.batches.clear();
        config.operators = {"scalar"};
        config.reps = 1;
        std::ostringstream csv;
        std::ostringstream log;
        run_experiments(config, csv, log);
        // weight 8*8 + 4 scale bytes, temp 8*8 + 4*8*8, output 4*8*8
        CHECK(csv.str().find(",68,320,256,") != std::string::npos);
    });

    runner.add("benchmark driver rejects invalid configs", [] {
        std::ostringstream sink;
        ExperimentConfig c = quick_config();
        c.reps = 0;
        CHECK_THROWS(run_experiments(c, sink, sink), std::invalid_argument);
        c = quick_config();
        c.sizes.clear();
        c.batches.clear();
        CHECK_THROWS(run_experiments(c, sink, sink), std::invalid_argument);
        c = quick_config();
        c.batches = {0};
        CHECK_THROWS(run_experiments(c, sink, sink), std::invalid_argument);
        c = quick_config();
        c.shapes = {Shape::Batch};
        CHECK_THROWS(run_experiments(c, sink, sink), std::invalid_argument);
    });

    return runner.run();
}
