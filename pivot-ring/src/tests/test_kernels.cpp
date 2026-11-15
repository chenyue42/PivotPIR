#include "tests.h"
#include "arith.h"
#include "csprng.h"
#include "pir.h"
#include "ring_kernels.h"
#include <cstdio>

int test_kernels(const Options &) {
  PirParams pir_params;
  const auto &crt = pir_params.get_composite_rns();
  rng::Csprng rng(7);
  int failures = 0;

  // `worst` fills both operands with q - 1, the largest products the lanes
  // of the vector kernel must hold.
  auto run = [&](size_t rows, size_t cols, size_t slots, uint64_t q, bool worst) {
    std::vector<uint32_t> db(slots * rows * cols), query(slots * cols);
    for (auto &x : db) x = static_cast<uint32_t>(worst ? q - 1 : rng() % q);
    for (auto &x : query) x = static_cast<uint32_t>(worst ? q - 1 : rng() % q);
    std::vector<uint64_t> fast(slots * rows), portable(slots * rows);
    ring_matvec(db.data(), query.data(), fast.data(), rows, cols, slots, q);
    ring_matvec_portable(db.data(), query.data(), portable.data(), rows, cols, slots, q);
    size_t wrong = 0;
    for (size_t slot = 0; slot < slots; ++slot)
      for (size_t r = 0; r < rows; ++r) {
        uint128_t sum = 0;
        for (size_t c = 0; c < cols; ++c)
          sum += static_cast<uint128_t>(db[slot * rows * cols + r * cols + c]) *
                 query[slot * cols + c];
        const uint64_t want = static_cast<uint64_t>(sum % q);
        wrong += fast[slot * rows + r] != want;
        wrong += portable[slot * rows + r] != want;
      }
    std::printf("  rows %3zu cols %3zu slots %2zu q %10llu %s: %s\n", rows, cols, slots,
                static_cast<unsigned long long>(q), worst ? "largest values" : "random        ",
                wrong ? "MISMATCH" : "ok");
    failures += wrong != 0;
  };

  for (uint64_t q : {crt.q1, crt.q2}) {
    run(5, 16, 3, q, false);
    run(7, 37, 4, q, false);    // a tail of 5 columns
    run(3, 448, 2, q, false);
    run(3, 512, 2, q, true);
    run(2, 509, 2, q, true);    // largest values with a tail
  }
  std::printf("test_kernels: %s\n", failures ? "FAILED" : "passed");
  return failures;
}
