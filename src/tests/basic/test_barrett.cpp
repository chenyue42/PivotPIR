// Checks the Barrett modular-reduction helpers (arith::barrett_reduce_u64 and
// ref::barrett_reduce_u128) against the plain % operator. It covers edge
// moduli (1, 2, near 2^63, 2^64-1), a grid of (modulus bits, input bits)
// combinations up to 128-bit inputs, and edge inputs like 2^128-1. A failure
// means a reduction result differs from x % q for some (x, q). The file ends
// with a small timing comparison of Barrett vs %.
#include "tests.h"
#include <array>
#include <limits>
#include <sstream>
#include <string>

namespace {

// Both check helpers take a precomputed Barrett struct so per-modulus setup
// happens once in the caller, outside the per-input loop.
void check_case_u64(uint64_t x, uint64_t q, const arith::BarrettU64 &b,
                    size_t &cases) {
  const uint64_t got = arith::barrett_reduce_u64(x, b);
  const uint64_t want = x % q;
  ++cases;
  if (got != want) {
    std::ostringstream os;
    os << "barrett_reduce_u64 mismatch: x=" << x
       << " q=" << q << " got=" << got << " want=" << want;
    CHECK(false, os.str());
  }
}

void check_case(uint128_t x, uint64_t q, const ref::BarrettU128 &b,
                size_t &cases) {
  const uint64_t got = ref::barrett_reduce_u128(x, b);
  const uint64_t want = static_cast<uint64_t>(x % q);
  ++cases;
  if (got != want) {
    std::ostringstream os;
    os << "barrett_reduce_u128 mismatch: x_hi=" << static_cast<uint64_t>(x >> 64)
       << " x_lo=" << static_cast<uint64_t>(x)
       << " q=" << q << " got=" << got << " want=" << want;
    CHECK(false, os.str());
  }
}

// Random uint128_t uniformly over [0, 2^width) for width in [1, 128].
uint128_t random_u128(rng::Csprng &rng, size_t width) {
  if (width <= 64) {
    const uint64_t mask = (width == 64) ? ~uint64_t{0} : ((uint64_t{1} << width) - 1);
    return static_cast<uint128_t>(rng() & mask);
  }
  const uint64_t hi_bits = width - 64;
  const uint64_t hi_mask = (hi_bits == 64) ? ~uint64_t{0} : ((uint64_t{1} << hi_bits) - 1);
  const uint128_t hi = static_cast<uint128_t>(rng() & hi_mask) << 64;
  return hi | static_cast<uint128_t>(rng());
}

} // namespace

void PirTest::test_barrett() {
  print_func_name(__FUNCTION__);

  rng::Csprng rng(0xBA77E77Fu);

  // === 64-bit-input reducer: correctness over common and edge moduli ===
  run_case("barrett_reduce_u64 == x % q over edge and random inputs", [&] {
    const std::array<uint64_t, 12> q_u64_set = {
        1,
        2,
        3,
        17,
        ref::generate_prime(29),
        ref::generate_prime(32),
        ref::generate_prime(40),
        ref::generate_prime(50),
        ref::generate_prime(60),
        (uint64_t{1} << 63) - 25,
        (uint64_t{1} << 63) + 29,
        std::numeric_limits<uint64_t>::max()};
    constexpr size_t u64_samples_per_modulus = 20000;

    size_t u64_cases = 0;
    for (uint64_t q : q_u64_set) {
      const arith::BarrettU64 b = arith::barrett_u64_setup(q);
      check_case_u64(0, q, b, u64_cases);
      check_case_u64(1, q, b, u64_cases);
      check_case_u64(q - 1, q, b, u64_cases);
      check_case_u64(q, q, b, u64_cases);
      // For q = 2^64 - 1 this input wraps to 0, which is still a valid input.
      check_case_u64(q + 1, q, b, u64_cases);
      check_case_u64(std::numeric_limits<uint64_t>::max(), q, b, u64_cases);

      for (size_t i = 0; i < u64_samples_per_modulus; i++) {
        check_case_u64(rng(), q, b, u64_cases);
      }
    }
    BENCH_PRINT("    Barrett u64 correctness: " << u64_cases << " cases OK");
  });

  // === 128-bit-input reducer: (q_bits, x_bits) grid + edge inputs ===
  run_case("barrett_reduce_u128 == x % q over a width grid and edge inputs", [&] {
    // The grid spans modulus widths from small to near-word-size and input
    // widths up to the full 128 bits, which covers the width combinations the
    // library is used with.
    const std::array<size_t, 7> q_bits_set  = {8, 17, 32, 40, 50, 60, 61};
    const std::array<size_t, 7> x_bits_set  = {16, 32, 64, 96, 120, 127, 128};
    constexpr size_t samples_per_combo = 1000;

    size_t cases = 0;
    for (size_t qb : q_bits_set) {
      // generate_prime is deterministic given the bit width; one modulus per
      // width is enough because the inputs are random.
      const uint64_t q = ref::generate_prime(qb);
      const ref::BarrettU128 b = ref::barrett_u128_setup(q);
      for (size_t xb : x_bits_set) {
        for (size_t i = 0; i < samples_per_combo; i++) {
          const uint128_t x = random_u128(rng, xb);
          check_case(x, q, b, cases);
        }
      }
    }
    const size_t grid_cases = cases;

    // Edge inputs at a 60-bit modulus.
    const uint64_t q60 = ref::generate_prime(60);
    const ref::BarrettU128 b60 = ref::barrett_u128_setup(q60);
    check_case(0, q60, b60, cases);
    check_case(1, q60, b60, cases);
    check_case(q60 - 1, q60, b60, cases);
    check_case(q60, q60, b60, cases);
    check_case(q60 + 1, q60, b60, cases);
    check_case((uint128_t)q60 * q60, q60, b60, cases);
    check_case(~static_cast<uint128_t>(0), q60, b60, cases);                  // 2^128 - 1
    check_case(~static_cast<uint128_t>(0) - 1, q60, b60, cases);
    check_case(static_cast<uint128_t>(1) << 127, q60, b60, cases);            // top bit only
    check_case((static_cast<uint128_t>(1) << 127) | 1, q60, b60, cases);

    BENCH_PRINT("    Barrett u128 correctness: " << grid_cases << " random + "
                << (cases - grid_cases) << " edge cases OK");
  });

  // === Speed check: Barrett vs the % operator ===
  //
  // Informational only: no assertion depends on these numbers; they are
  // printed so a reader can see the reduction cost on the current machine.
  // Compute-bound microbenchmark: a small buffer that fits in L1 cache,
  // repeated many times so memory access does not matter. The only difference
  // between the two loops is the reduction method.
  constexpr size_t N = 1 << 10;              // 1024 random inputs (16 KB as uint128_t)
  constexpr int iters = 2000;                // ~2M reductions per variant
  std::vector<uint128_t> xs(N);
  for (size_t i = 0; i < N; i++) xs[i] = random_u128(rng, 120);
  const uint64_t q60 = ref::generate_prime(60);
  const ref::BarrettU128 b = ref::barrett_u128_setup(q60);

  volatile uint64_t sink = 0;

  // Warm up
  for (int r = 0; r < 10; r++)
    for (size_t i = 0; i < N; i++) sink ^= ref::barrett_reduce_u128(xs[i], b);
  for (int r = 0; r < 10; r++)
    for (size_t i = 0; i < N; i++) sink ^= static_cast<uint64_t>(xs[i] % q60);

  STOPWATCH(t0);
  for (int r = 0; r < iters; r++)
    for (size_t i = 0; i < N; i++) sink ^= ref::barrett_reduce_u128(xs[i], b);
  STOPWATCH(t1);

  STOPWATCH(t2);
  for (int r = 0; r < iters; r++)
    for (size_t i = 0; i < N; i++) sink ^= static_cast<uint64_t>(xs[i] % q60);
  STOPWATCH(t3);

  const double total = static_cast<double>(iters) * N;
  const double barrett_ns = MS_BETWEEN(t0, t1) * 1e6 / total;
  const double percent_ns = MS_BETWEEN(t2, t3) * 1e6 / total;

  // 64-bit-input variant benchmark.
  std::vector<uint64_t> xs64(N);
  for (size_t i = 0; i < N; i++) xs64[i] = rng();
  const arith::BarrettU64 b64 = arith::barrett_u64_setup(q60);

  for (int r = 0; r < 10; r++)
    for (size_t i = 0; i < N; i++) sink ^= arith::barrett_reduce_u64(xs64[i], b64);
  for (int r = 0; r < 10; r++)
    for (size_t i = 0; i < N; i++) sink ^= xs64[i] % q60;

  STOPWATCH(t4);
  for (int r = 0; r < iters; r++)
    for (size_t i = 0; i < N; i++) sink ^= arith::barrett_reduce_u64(xs64[i], b64);
  STOPWATCH(t5);

  STOPWATCH(t6);
  for (int r = 0; r < iters; r++)
    for (size_t i = 0; i < N; i++) sink ^= xs64[i] % q60;
  STOPWATCH(t7);

  const double barrett_u64_ns = MS_BETWEEN(t4, t5) * 1e6 / total;
  const double percent_u64_ns = MS_BETWEEN(t6, t7) * 1e6 / total;

  BENCH_PRINT("Per-reduction cost (q = " << q60 << ", compute-bound, uint64 input):");
  BENCH_PRINT("  barrett_reduce_u64  : " << barrett_u64_ns << " ns");
  BENCH_PRINT("  x % q               : " << percent_u64_ns << " ns");
  BENCH_PRINT("  speedup             : " << (percent_u64_ns / barrett_u64_ns) << "x");

  BENCH_PRINT("Per-reduction cost (q = " << q60 << ", compute-bound, uint128 input):");
  BENCH_PRINT("  barrett_reduce_u128 : " << barrett_ns << " ns");
  BENCH_PRINT("  x % q               : " << percent_ns << " ns");
  BENCH_PRINT("  speedup             : " << (percent_ns / barrett_ns) << "x");
}
