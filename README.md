# ee538-final-project

CPU-based symmetric INT8 quantized linear operator, `Y = X Wᵀ`.

- **Submitted version:** tag [`v1.0-final`](https://github.com/DMahjoob/ee538-final-project/tree/v1.0-final)
- **Report:** [`docs/report.md`](docs/report.md) (design, complexity, correctness, measurements, limitations, references, contributions, AI use)

## Team and contributions

| Member | Contributions |
|---|---|
| **Darius Mahjoob** | CMake scaffold, warning and sanitizer setup, shared test harness; `Quantizer` (scale, quantize, dequantize, INT32 overflow bound, percentile clipping); `QuantError` metrics; `quant_error_analysis` tool; quantization docs; report |
| **Jenny Lin** | `Matrix<T>` template, `PackedMatrix` tile layout; scalar and blocked INT8 kernels; `Int8Linear` / `ScalarInt8Linear` / `BlockedInt8Linear`; `matrix` and `kernel` tests |
| **Gerson Estrada** | `DataGenerator`, `MatrixIO`, `InputValidator`; reference and optimized float32 operators; `LinearOperator` hierarchy; `qlinear` CLI; benchmark driver, batch sweep, memory columns; CLI and integration tests; experiment scripts and results |

## AI use

Claude Code was used to generate some of the code in this repository. We reviewed all generated code, tested it with the suite described below, and are responsible for it. We also used AI for the formatting of this README file.

## Build and test

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

**Toolchain.**
- **Language and build:** C++17 (`CMAKE_CXX_STANDARD 17`, no extensions); CMake ≥ 3.20.
- **Build type:** defaults to `Release`, which compiles with `-O3 -DNDEBUG`.
- **Warnings:** every target is built with `-Wall -Wextra -Wpedantic`, and the code compiles with no warnings.
- **Sanitizers:** `-DQLINEAR_SANITIZE=ON` adds `-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer` to every target.
- **Tested with:** Apple clang 16.0.0 (`clang-1600.0.26.4`) on an Apple M1 (8 GB, macOS 14).
- **Dependencies:** the C++ code uses only the standard library. The plot script needs Python 3 with matplotlib.

## Operators and kernels

Every implementation of `Y = X·Wᵀ` (X is M×K, W is N×K, Y is M×N; the proposal calls these m×n, p×n and m×p) derives from the abstract `LinearOperator` (`include/LinearOperator.h`). Callers use `prepare(W)` once, then `forward(X)`. `forward` checks shapes and times each stage; subclasses implement only the protected hooks `do_prepare` / `do_forward`.

| Operator (`--kernel`) | Class | What it is |
|---|---|---|
| `reference` | `ReferenceLinear` | **Accuracy reference.** Triple loop that sums in `double` (`ReferenceKernel.h`). It can't be vectorized, so it is never used as a speed baseline |
| `float32` | `Float32Linear` | **Speed baseline.** Optimized float32: W is transposed once in `prepare`, and the inner loop is a vectorizable multiply-add over 4 rows of X at a time (`FloatKernel.h`) |
| `scalar` | `ScalarInt8Linear` | Quantize X, then `int8_linear_scalar` (row-major int8 W, int32 sums), then dequantize |
| `blocked` | `BlockedInt8Linear` | Quantize X, then `int8_linear_blocked` over a tile-packed `PackedMatrix` (block × block tiles, no padding), then dequantize |

`ScalarInt8Linear` and `BlockedInt8Linear` share the quantize → kernel → dequantize pipeline in their abstract base `Int8Linear`, so they differ only in how W is stored and which kernel runs. Integer sums are exact, so the two int8 operators give **bit-identical** results for every shape and block size.

### Complexity

Size variables: M = rows of X (batch), K = inner dimension, N = rows of W (outputs), B = block size.

| Operation | Time | Extra space |
|---|---|---|
| Quantize a tensor of n values (scale + rounding) | O(n) | O(n) int8 |
| Pack W into tiles (`PackedMatrix::pack`) | O(NK) | NK bytes (no padding) |
| Transpose W (`float32` prepare) | O(NK) | 4NK bytes |
| `reference`, `float32`, `scalar`, `blocked` forward | O(MNK) | O(MN) output |
| int8 forward temporaries | — | MK (int8 X) + 4MN (int32 sums) bytes |
| Dequantize the M×N accumulator | O(MN) | O(MN) |
| Stored weights | — | float32: 4NK bytes; int8: NK + 4 bytes |

All bounds are worst case and the same in the average case, because the work doesn't depend on the values. The blocked kernel does the same O(MNK) work as the scalar one; blocking only changes the order of memory accesses.

## Quantization interface (`include/Quantizer.h`, `include/QuantError.h`)

Matrices are passed as flat **row-major** `std::vector<float>` buffers, for example `Matrix<float>::data()`.

```cpp
#include "Quantizer.h"
#include "QuantError.h"
using namespace qlinear;

Quantizer quantizer;                          // per-tensor max-abs (baseline)
QuantizedTensor qx = quantizer.quantize(x);   // qx.values: int8, qx.scale: float
QuantizedTensor qw = quantizer.quantize(w);

Quantizer::check_inner_dim(K);                // throws if INT32 could overflow
std::vector<int32_t> acc = /* kernel: qx.values * qw.values^T */;

std::vector<float> y_hat =
    Quantizer::dequantize_accumulator(acc, qx.scale, qw.scale);
QuantError err = measure_error(y_ref, y_hat); // max_abs, rmse, relative_fro, ...
```

### Contract

- **Scale:** `s = max|x| / 127`, one per tensor. All-zero and empty tensors get `s = 1`.
- **Quantize:** `q = clamp(round(x / s), -127, 127)`, rounding half away from zero. `-128` is never produced.
- **Kernels** take `int8` inputs and must accumulate into **`int32`**.
- **Overflow bound:** `K ≤ Quantizer::max_safe_inner_dim() = floor(INT32_MAX / 127²) = 133144`.
- **Dequantize:** `y = acc · s_x · s_w`, computed in double.
- **Invalid input:** NaN or Inf values, a non-positive scale, and a percentile outside `(0, 100]` throw `std::invalid_argument`.
- **Optional:** `Quantizer(ScaleMethod::Percentile, 99.9)` clips the scale at a percentile of `|x|`. It is used for analysis only.

## Quantization error analysis

```sh
mkdir -p results
./build/quant_error_analysis results/quant_error_analysis.csv [seed]
```

This sweeps 6 input distributions × 3 scale methods × 3 sizes (64, 128, 256). Each CSV row reports the round-trip error for X and the end-to-end error for Y against a float32 reference. The default seed is 538.

Relative Frobenius error of Y at 256³ with max-abs scaling:

| Distribution | `y_rel_fro` |
|---|---|
| uniform [-1, 1] | 0.0055 |
| normal | 0.014 |
| sparse (10% nonzero) | 0.014 |
| laplace | 0.027 |
| normal + 0.1% ×50 outliers | 0.30 |

On the outlier input, percentile clipping makes the output **worse** (0.86 at p99.9). The clipped outliers carry most of the energy in `Y`, so max-abs stays the default.

## Command-line driver (`qlinear`)

```sh
./build/qlinear gen   --rows 4 --cols 8 --dist normal --seed 538 --out x.txt
./build/qlinear run   --x tests/data/golden_x.txt --w tests/data/golden_w.txt [--kernel reference|float32|scalar|blocked|all] [--block 64] [--out y.txt]
./build/qlinear bench --config quick --out results/raw/bench.csv
./build/qlinear help
```

`run` computes `Y = X Wᵀ` with each selected operator and reports its error against the float32 reference, its per-stage times and its weight storage. Exit codes: `0` success, `1` invalid input, `2` usage error. Every error message names the file and line to fix.

**Matrix file format:** optional `#` comments, a `<rows> <cols>` header, then `rows*cols` finite numbers in row-major order:

```
# X = [[1, -2]]
1 2
1 -2
```

**Sample input and output.** `tests/data/golden_x.txt` and `tests/data/golden_w.txt` hold the proposal's example; `tests/data/golden_y_expected.txt` holds the exact result.

```sh
$ ./build/qlinear run --x tests/data/golden_x.txt --w tests/data/golden_w.txt --kernel all
Y = X * W^T with X 1 x 2, W 2 x 2, Y 1 x 2

reference:
          -1.5         -1.5
  error vs float32 reference: max_abs 0, relative_fro 0
...
scalar:
     -1.492095    -1.511811
  error vs float32 reference: max_abs 0.01181102, relative_fro 0.006699739
...
$ ./build/qlinear run --x tests/data/golden_x.txt --w tests/data/mismatched_w.txt
error: inner dimensions do not match: X is 1 x 2 and W is 2 x 3, but Y = X * W^T needs X.cols == W.cols
$ echo $?
1
```

**Rejected input:**
- a missing, empty or truncated file;
- a malformed, zero or oversized header (more than 2²⁶ elements);
- non-numeric, `nan`, `inf` or out-of-float32-range values;
- extra values;
- mismatched inner dimensions;
- `K > 133144`, the INT32 overflow bound;
- a block size of 0.

## Tests

```sh
scripts/run_tests.sh            # Release build + ctest, then an ASan/UBSan build + ctest
scripts/run_tests.sh --no-sanitize
```

| Test | Checks |
|---|---|
| `data_generator` | The same seed gives bit-identical matrices; a fixed snapshot of the first values; the `mt19937` standard checkpoint; mean/stddev; outlier rate; outlier channels; invalid specs |
| `matrix_io` | Parsing, every rejection path with its line number, write→read is bit-exact, fixture files |
| `input_validator` | Shape rules; `K = 133144` accepted and `133145` rejected; size cap; `size_t` overflow; non-finite values; CLI integers |
| `reference_kernel` | The proposal's golden example (exact), hand-computed non-square cases, 1×1, zeros, double accumulation |
| `quantizer`, `quant_error` | Scale, rounding, saturation, symmetric range, round-trip bound, overflow limit, percentile clipping, error metrics |
| `matrix` | `Matrix<T>` construction, bounds checks, size overflow, deep copies and moves; `PackedMatrix` tile layout, pack/unpack round trip, block larger than the matrix, storage size |
| `kernel` | Golden int32 values `[-12033, -12192]`; scalar vs. an independent 64-bit sum; **blocked == scalar exactly** for 72 shape/block combinations; sums at K = 133144; the int8 operators' accuracy contract, stage times, storage and misuse |
| `integration` | Virtual dispatch through `LinearOperator`, stage timing, misuse errors; `float32` vs. the reference (every leftover-row case); per-call memory estimates; benchmark CSV, batch sweep and config validation |
| `cli_*` (26) | End-to-end golden `run` for every operator, every bad-input fixture (exit code and message), and the `bench` options |

**Accuracy contract.** The proposal targeted < 1% relative error for Gaussian inputs. With one scale per tensor, measured error is 1.2–1.7% (it grows with size, because the largest |x| grows and so the quantization step does too). The tests therefore assert < 1% for uniform and < 2.5% for Gaussian inputs. Outlier-heavy inputs are measured and reported, not asserted.

**Memory checking.** The whole suite runs under AddressSanitizer + UBSan (`-DQLINEAR_SANITIZE=ON`). LeakSanitizer is not available in Apple clang on Apple Silicon. On macOS, run `leaks --atExit -- ./build/integration_tests` in a regular terminal instead. All owned memory is held by `std::vector` / `std::unique_ptr` (RAII); there is no raw `new`/`delete`.

## Experiments

```sh
scripts/run_benchmarks.sh quick      # smoke test, seconds
scripts/run_benchmarks.sh default    # the proposal's full grid, several minutes
python3 scripts/plot_results.py results/raw/bench_default_<timestamp>.csv
```

The default grid:
- sizes 64/256/1024/2048;
- square (`M = K = N`) and single-row (`M = 1`) shapes;
- uniform, normal and normal-with-outliers inputs;
- **batch sweep:** M = 1/8/32/128/512 at K = N = 1024. Timing doesn't depend on the values, so this uses uniform inputs only;
- block sizes 16/32/64/128 (blocked operator only);
- all four operators;
- 1 warm-up and 5 measured repetitions;
- seed 538.

The CSV has one row per measured repetition (raw data), with per-stage times:
- `prepare` (weights, once);
- `quantize_x`, `compute` and `dequantize`;
- `overhead` (total minus those stages).

**Memory columns.** These are explicit estimates calculated from the data structures, not measured peak memory:
- `weight_bytes`: the stored W;
- `temp_bytes`: buffers each call allocates besides its float32 input and output;
- `output_bytes`.

Each row also has the error against the reference, the compiler and the build flags. A sidecar `.env.txt` records the machine and the git commit.

`plot_results.py` writes median/IQR tables to `results/tables/`, including speedup over the `float32` baseline. It writes these plots to `results/plots/`: time vs. size, block-size sweep, stage breakdown, batch sweep, memory, and error vs. size.

**Which baseline to compare against.** Speedups are measured against `float32`, not against `reference`. The reference sums in double and isn't vectorized; it is about 13× slower than `float32` at size 1024. Using it as the baseline would inflate the int8 speedup by that factor.

## Results

**Run:** `scripts/run_benchmarks.sh default`. Raw data is in `results/raw/bench_default_20261201-122925.csv` (1,015 measured repetitions), with the environment in the matching `.env.txt`. The full median/IQR table is `results/tables/bench_default_20261201-122925_summary.md`, and the plots are in `results/plots/`.

**Setup:** Apple M1 (8 GB), Apple clang 16, `-O3`, single thread, seed 538, 1 warm-up + 5 measured runs per configuration. Run-to-run spread is small: the interquartile range is at most 5.1% of the median for every configuration that takes more than 1 ms.

**Speed against the optimized float32 baseline.** The table shows median total time per `forward`, including int8 conversion costs, for uniform inputs. Speedup over `float32` is in parentheses.

| Shape | float32 | reference | int8 scalar | int8 blocked (best, B = 128) |
|---|---|---|---|---|
| square 64 | 0.016 ms | 0.11 ms (0.14×) | 0.027 ms (0.59×) | 0.027 ms (0.58×) |
| square 256 | 1.00 ms | 10.1 ms (0.10×) | 0.89 ms (1.12×) | 0.98 ms (1.02×) |
| square 1024 | 70.7 ms | 924 ms (0.08×) | 46.7 ms (**1.51×**) | 55.1 ms (1.28×) |
| square 2048 | 567 ms | 7861 ms (0.07×) | 359 ms (**1.58×**) | 430 ms (1.32×) |
| single row 1×1024×1024 | 0.081 ms | 0.89 ms | 0.045 ms (**1.82×**) | 0.055 ms (1.48×) |
| single row 1×2048×2048 | 0.346 ms | 3.77 ms | 0.177 ms (**1.95×**) | 0.209 ms (1.66×) |

**Speed findings:**
- **Large matrices:** int8 beats optimized float32 by 1.5–1.6× for large square matrices.
- **Single row:** the gain is close to 2× for a single row (M = 1, as in LLM token generation). That case is limited by memory bandwidth, and int8 weights are 4× smaller.
- **Batch sweep** (K = N = 1024): the speedup drops from 1.82× at M = 1 to about 1.5× for M ≥ 8, as the work becomes compute-bound.
- **Small matrices:** at size 64, int8 is slower, because the fixed cost of quantizing X and dequantizing Y outweighs the faster multiply.
- **Reference:** about 13× slower than `float32`, because it sums in double and isn't vectorized. This is why speedups are measured against `float32`.

**Conversion costs** (square 2048, int8 scalar):
- quantizing X: 10.1 ms (2.8% of a call);
- the int8 multiply: 347 ms;
- dequantizing: 1.5 ms (0.4%);
- driver overhead: 0.3 ms.

Quantizing W is a one-time `prepare` cost of 10.2 ms (float32's transpose takes 20.4 ms). With M = 1, quantizing X takes 0.007 ms of 0.177 ms.

**Blocked vs. scalar** (same results, different memory order):
- The blocked kernel is **slower than the scalar kernel at every size and block size**. It is best at B = 128 (430 vs. 359 ms at 2048) and worst at B = 16 (958 ms, 2.7× slower).
- **Why:** for `X·Wᵀ` with row-major X and W, the scalar inner loop is already one long contiguous dot product over K, which the compiler vectorizes. Blocking splits it into K/B short dot products, each with an extra read-modify-write of the int32 sum, so smaller blocks cost more.
- **Why blocking doesn't help here:** the int8 W (4 MiB at 2048) fits in the M1's 12 MiB L2 cache, so there are few cache misses for blocking to remove. Larger blocks approach scalar speed.

**Numerical error** (relative Frobenius error against the reference; scalar and blocked are identical):

| Inputs | 64 | 256 | 1024 | 2048 |
|---|---|---|---|---|
| uniform [−1, 1) | 0.56% | 0.56% | 0.56% | 0.56% |
| normal | 1.23% | 1.35% | 1.58% | 1.63% |
| normal + 0.1% ×50 outliers | 17.2% | 27.6% | 31.8% | 33.3% |
| float32 (all inputs) | ≈1e-7 | ≈3e-7 | ≈6e-7 | ≈8e-7 |

- **Uniform:** the error doesn't depend on size.
- **Normal:** the error grows with size, because the largest |x| grows and the step size is that maximum divided by 127.
- **Outliers:** per-tensor scaling breaks down. A few ×50 values stretch the scale, so most values round to a handful of levels. This is exactly the motivation for per-channel scaling and SmoothQuant (the optional Phase III).

**Memory** (square 2048):

| | float32 | int8 |
|---|---|---|
| Stored W | 16 MiB | 4 MiB (+4 B scale), 4× smaller |
| Per-call temporaries | none | 20 MiB: int8 X (4 MiB) + int32 sums (16 MiB) |
| Per-call temporaries at M = 1 | none | 10 KiB |

So int8 saves weight memory, which dominates in LLM inference where M is small. For large M, it costs extra working memory.

## Requirements → implementation and evidence

| Requirement (assignment / proposal) | Implementation | Evidence |
|---|---|---|
| Substantive C++ module with a defined input/output and numerical contract | Symmetric per-tensor int8 `Y = X·Wᵀ` with int32 accumulation | Quantization contract above; `kernel` tests |
| One CPU quantization scheme, scale computation, quantize/dequantize | `Quantizer` (`include/Quantizer.h`) | `quantizer`, `quant_error` tests |
| Packing/unpacking and buffer/layout handling | `Matrix<T>`, `PackedMatrix` (block×block tiles, no padding) | `matrix` tests: layout and round trip |
| Scalar reference and blocked compute path | `int8_linear_scalar`, `int8_linear_blocked` | `kernel`: blocked == scalar exactly (72 cases) |
| Independent correctness reference | `reference_linear` (double accumulation), shares no code with the int8 path | `reference_kernel` tests; every benchmark row reports error against it |
| Equivalent course mapping (storage, packed representation, quantization, blocked computation) | `Matrix<T>` and `PackedMatrix` storage; quantization algorithm; tiled kernel; tile-offset arithmetic | Complexity table above; report |
| Classes, encapsulation, const-correctness | All components | Headers in `include/` |
| At least one class or function template | `Matrix<T>`; `collect_repeated<Fn>` / `time_repeated<Fn>` | `Matrix.h`, `Benchmark.h` |
| RAII; correct copy/move | `std::vector` / `std::unique_ptr` ownership (rule of zero); `LinearOperator` is non-copyable to prevent slicing | `matrix` copy/move tests; clean ASan runs |
| Inheritance and virtual dispatch | `LinearOperator` → `ReferenceLinear`, `Float32Linear`, `Int8Linear` → `ScalarInt8Linear` / `BlockedInt8Linear` | `integration` and `kernel` tests through the base class; the benchmark loops over `LinearOperator&` |
| Read input from files, handle invalid input | `MatrixIO`, `InputValidator`; errors give file and line | 26 `cli_*` tests and `tests/data/` bad-input files |
| Multiple files, CMake, C++17, warnings addressed | `CMakeLists.txt` | Builds with no warnings under `-Wall -Wextra -Wpedantic` |
| Repeatable test command | `scripts/run_tests.sh` | 35 ctest tests, Release and ASan/UBSan |
| Normal, boundary and invalid cases | Random shapes; 1×1, M=1, block > matrix, K not a multiple of B, all-zero, int8 limits, outliers, K=133144/133145; bad files | Test table above |
| Invariants of custom data structures | Values in [−127, 127]; pack/unpack identity; tile layout; size checks | `quantizer`, `matrix` tests |
| Numerical accuracy contract | Relative error < 1% for uniform and < 2.5% for Gaussian inputs (the proposal's < 1% is unreachable for Gaussian; see above) | `kernel` accuracy test; `rel_fro_err` in every CSV row |
| Complete input with expected output | `tests/data/golden_{x,w,y_expected}.txt`; int32 golden `[-12033, -12192]` | `reference_kernel`, `kernel`, `cli_golden_*` |
| Sanitizer, with the platform limitation documented | `QLINEAR_SANITIZE` (ASan + UBSan) | `scripts/run_tests.sh`; LeakSanitizer limitation and the `leaks` alternative are noted above |
| Compare two approaches on the same task | scalar vs. blocked int8; int8 vs. optimized float32 | Benchmark CSV, speedup column, plots |
| At least 3 sizes; repeated timing with central value and spread | 4 sizes × 5 measured runs (+1 warm-up); median and IQR | `results/raw/*.csv`, `results/tables/` |
| Machine, compiler options, generator and seed recorded | `.env.txt` sidecar; compiler and flags in every row; seed 538 | `results/raw/*.env.txt` |
| Time and memory reported, with the memory method stated | Per-stage times; weight, temporary and output bytes (explicit estimates) | CSV columns; memory plot |
| At least 2 workload/configuration factors besides size | Block size; shape and batch size (M = 1…512); input distribution | Block-sweep, batch-sweep and error plots |
| Conversion costs; component boundary; driver overhead | `quantize_x`, `dequantize` and `prepare` timed separately; `overhead_ms` | Stage-breakdown plots |
| Raw measurements saved, with commands to reproduce | `scripts/run_benchmarks.sh`, `scripts/plot_results.py` | `results/` |
| Reproducible inputs | `DataGenerator`: own distributions on top of `std::mt19937`, so the same seed gives the same data on every platform | `data_generator` snapshot test |
| **Submission deliverables** | | |
| Repository with a fixed commit or release tag | Tag `v1.0-final` | Top of this README |
| Source, build configuration, tests, sample input/output, experiment scripts | `src/`, `include/`, `CMakeLists.txt`, `tests/`, `tests/data/`, `scripts/`, `tools/` | Sample input and output section above |
| README with build, run, test and experiment commands | This file | Build and test, Command-line driver, Tests, Experiments sections |
| Report: design, complexity, correctness, measurements, limitations, references, contributions, AI use | `docs/report.md` | Sections 2–9 of the report |
| Team members and contributions | Team and contributions table | Top of this README; report §7; git history |
| AI use disclosed | AI use section | AI use section of this README; report §8 |
| Reproducible from a clean checkout | `scripts/run_tests.sh`, `scripts/run_benchmarks.sh` | All 35 tests pass in Release and ASan/UBSan from a fresh clone |
