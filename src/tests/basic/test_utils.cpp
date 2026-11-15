#include "tests.h"

// ============================================================================
// Number-theory helpers: arith::is_prime, arith::invmod, and
// poly::negacyclic_shift.
//
// is_prime validates the moduli chosen in the parameter configs; it must
// accept the primes actually used as ciphertext moduli and reject
// composites, including a strong pseudoprime designed to fool weak
// probabilistic primality tests. invmod must return the modular
// inverse exactly when gcd(value, modulus) = 1 and 0 otherwise;
// modular inverses appear in modulus switching and in recombining values
// across the prime factors of a composite modulus. The negacyclic shift is
// multiplication by x^shift in the ring Z_q[x]/(x^n+1): coefficients that
// pass degree n wrap around with a sign flip (x^n = -1).
//
// A failure means parameter validation or core modular arithmetic is wrong,
// which would surface as subtle miscomputation everywhere else in the stack.
// ============================================================================
void PirTest::test_utils_arith() {
  print_func_name(__FUNCTION__);

  // ===================== is_prime =====================
  BENCH_PRINT("--- arith::is_prime ---");
  const std::vector<uint64_t> primes = {
      2, 3, 5, 7, 11, 13, 97, 1000003,
      1152921504606748673ULL, // 60-bit NTT-friendly prime
      1152921504606830593ULL, // another 60-bit NTT-friendly prime
      36028797018820609ULL,   // 55-bit NTT-friendly prime
      (1ULL << 61) - 1,       // Mersenne prime M61
  };
  const std::vector<uint64_t> composites = {
      0, 1, 4, 6, 9, 15, 21, 25, 49, 1000000,
      1152921504606748673ULL - 2, // composite neighbor of the 60-bit prime above
      1ULL << 61,
      (1ULL << 60) + 1,
      3215031751ULL, // smallest strong pseudoprime to bases 2, 3, 5, and 7;
                     // a weak Miller-Rabin test would call it prime
  };

  size_t prime_fail = 0, comp_fail = 0;
  for (uint64_t p : primes) {
    if (!arith::is_prime(p)) {
      BENCH_PRINT("  WRONG: " << p << " reported composite");
      ++prime_fail;
    }
  }
  for (uint64_t c : composites) {
    if (arith::is_prime(c)) {
      BENCH_PRINT("  WRONG: " << c << " reported prime");
      ++comp_fail;
    }
  }
  BENCH_PRINT("  Primes recognized:     " << (primes.size() - prime_fail) << "/" << primes.size());
  BENCH_PRINT("  Composites recognized: " << (composites.size() - comp_fail) << "/" << composites.size());

  // ===================== invmod =====================
  BENCH_PRINT("\n--- arith::invmod ---");

  // Pairs where gcd(value, modulus) == 1, so the inverse exists.
  struct Case { uint64_t val, mod; };
  const std::vector<Case> invertible = {
      {3, 7},
      {2, 1152921504606748673ULL},
      {1234567, 1152921504606748673ULL},
      {7, 36028797018820609ULL},
      {1ULL << 20, 1152921504606830593ULL},
  };
  // Pairs where gcd != 1; the inversion must report failure.
  const std::vector<Case> non_invertible = {
      {0, 7},
      {6, 9},      // gcd = 3
      {10, 100},   // gcd = 10
  };

  size_t inv_fail = 0;
  for (auto [val, mod] : invertible) {
    const uint64_t inv = arith::invmod(val, mod);
    const bool ok = inv != 0;
    uint64_t check = 0;
    if (ok) {
      __uint128_t prod = static_cast<__uint128_t>(val) * inv;
      check = static_cast<uint64_t>(prod % mod);
    }
    if (!ok || check != 1) {
      BENCH_PRINT("  WRONG: inv(" << val << ", " << mod << ") -> ok=" << ok
                  << " inv=" << inv << " val*inv%mod=" << check);
      ++inv_fail;
    }
  }
  size_t noninv_fail = 0;
  for (auto [val, mod] : non_invertible) {
    const uint64_t inv = arith::invmod(val, mod);
    if (inv != 0) {
      BENCH_PRINT("  WRONG: inv(" << val << ", " << mod << ") should have failed, got " << inv);
      ++noninv_fail;
    }
  }
  BENCH_PRINT("  Invertible cases:     " << (invertible.size() - inv_fail) << "/" << invertible.size());
  BENCH_PRINT("  Non-invertible cases: " << (non_invertible.size() - noninv_fail) << "/" << non_invertible.size());

  // ============= negacyclic_shift =============
  // Multiply by x^shift in Z_q[x]/(x^n+1): coefficients that pass degree n wrap
  // around with a sign flip. For [1,2,3,4,5,6,7,8], shift 3, q=97 the top three
  // wrap to their negatives: [-6,-7,-8, 1,2,3,4,5] = [91,90,89, 1,2,3,4,5].
  run_case("negacyclic shift matches the by-hand result (distinct buffers)", [&] {
    const std::vector<uint64_t> in = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<uint64_t> want = {91, 90, 89, 1, 2, 3, 4, 5};
    std::vector<uint64_t> out(8);
    poly::negacyclic_shift(in.data(), 8, 3, 97, out.data());
    CHECK(out == want, "negacyclic shift produced the wrong coefficients");
  });

  // ===================== Summary =====================
  BENCH_PRINT("\n--- Summary ---");
  const size_t total = primes.size() + composites.size() + invertible.size() + non_invertible.size();
  const size_t failed = prime_fail + comp_fail + inv_fail + noninv_fail;
  BENCH_PRINT("Passed " << (total - failed) << "/" << total << " cases");
  CHECK(failed == 0, "one or more utils arithmetic cases failed");
}
