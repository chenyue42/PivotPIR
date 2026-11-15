#include "rlwe.h"
#include "tests.h"
#include "hexl/hexl.hpp"

// ============================================================================
// Basic homomorphic operations on fresh BFV ciphertexts.
//
// BFV encrypts a polynomial message m (coefficients mod p, the plaintext
// modulus) as a ciphertext pair (a, b) with b = a*s + e + Delta*m, where s is
// the secret key, e is small Gaussian noise, and Delta = q/p lifts the
// message above the noise. Decryption computes the phase b - a*s = Delta*m + e
// and rounds each coefficient to the nearest multiple of Delta.
//
// Three checks, covering the operations the PIR pipeline is built from:
//   1. ciphertext + ciphertext addition in coefficient form;
//   2. the same addition in NTT form (the NTT is the number-theoretic
//      transform, the modular Fourier transform that makes polynomial
//      multiplication pointwise);
//   3. ciphertext x plaintext multiplication in NTT form, checked against an
//      independently computed negacyclic convolution. The ring is
//      Z_q[x]/(x^n+1), so x^n = -1: product terms that reach degree n wrap
//      around with a sign flip.
//
// Each result must decrypt to the expected cleartext exactly, with the noise
// budget (decryption headroom in bits before rounding fails) still positive.
// A failure means the arithmetic wrappers or the encrypt/decrypt path are
// broken, which would corrupt every stage built on them.
// ============================================================================
void PirTest::test_bfv() {
  print_func_name(__FUNCTION__);

  PirParams pir_params;
  constexpr size_t n = params::degree;
  const uint64_t q   = pir_params.get_q();
  const uint64_t p   = pir_params.get_plain_mod();
  const double sigma = pir_params.get_noise_std_dev();
  BENCH_PRINT("n=" << n << "  q=" << q << "  p=" << p);

  rng::Csprng rng(0xBF7ULL);  // fixed seed: the test is reproducible run to run
  RlweSk sk = gen_secret_key(n, q, rng);

  // Message polynomials (named m0/m1; a/b would collide with the ciphertext
  // component names).
  std::vector<uint64_t> m0(n, 0), m1(n, 0);
  m0[0] = 1; m0[1] = 9;
  m1[0] = 3; m1[1] = 6;
  RlweCt ct0, ct1;
  encrypt_message(m0, sk, n, q, p, sigma, rng, ct0);
  encrypt_message(m1, sk, n, q, p, sigma, rng, ct1);

  // Decrypt `ct` and require both an exact match against `expected` (mod p over
  // all n coefficients) and a positive noise budget.
  auto check_ct = [&](const RlweCt &ct, const std::vector<uint64_t> &expected,
                      const char *what) {
    RlwePt pt;
    int budget = decrypt_and_budget(ct, sk, n, q, p, pt);
    BENCH_PRINT("    " << what << ": coeffs[0..2]=" << pt.data[0] << " "
                << pt.data[1] << " " << pt.data[2] << ", budget=" << budget << " bits");
    CHECK(budget > 0, "decryption noise budget exhausted");
    for (size_t i = 0; i < n; ++i)
      CHECK(pt.data[i] == expected[i],
            "decrypted coefficient " + std::to_string(i) + " differs from cleartext");
  };

  // Expected coefficient-wise (m0 + m1) mod p.
  std::vector<uint64_t> sum_exp(n, 0);
  for (size_t i = 0; i < n; ++i) sum_exp[i] = (m0[i] + m1[i]) % p;

  run_case("BFV + BFV add (coefficient form) == (m0+m1) mod p", [&] {
    RlweCt ct_sum = ct0;
    rlwe_add_inplace(ct_sum, ct1, q);
    check_ct(ct_sum, sum_exp, "coef add");
  });

  run_case("BFV + BFV add (NTT form) == (m0+m1) mod p", [&] {
    RlweCt ntt0 = ct0, ntt1 = ct1;
    rlwe_ntt_fwd_inplace(ntt0, q, n);
    rlwe_ntt_fwd_inplace(ntt1, q, n);
    RlweCt ntt_sum = ntt0;
    rlwe_add_inplace(ntt_sum, ntt1, q);
    rlwe_ntt_inv_inplace(ntt_sum, q, n);
    check_ct(ntt_sum, sum_exp, "ntt add");
  });

  run_case("ciphertext x plaintext (NTT) == negacyclic m0*scalar mod p", [&] {
    // The scalar has a coefficient at degree n-1, so the m0[1]*scalar[n-1]
    // term reaches degree n and must wrap around negated (x^n = -1).
    std::vector<uint64_t> scalar(n, 0);
    scalar[0] = 2; scalar[n - 1] = 3;

    // Independent reference: negacyclic convolution m0*scalar. All arithmetic
    // is mod p because the cleartext product lives in Z_p[x]/(x^n+1); the
    // inputs here are already below p, so no per-factor reduction is needed.
    std::vector<uint64_t> mul_exp(n, 0);
    for (size_t i = 0; i < n; ++i) {
      if (m0[i] == 0) continue;
      for (size_t j = 0; j < n; ++j) {
        if (scalar[j] == 0) continue;
        size_t k = i + j;
        uint64_t term = m0[i] * scalar[j] % p;
        if (k >= n) { k -= n; term = (p - term) % p; }  // x^n = -1
        mul_exp[k] = (mul_exp[k] + term) % p;
      }
    }

    std::vector<uint64_t> scalar_ntt = scalar;
    poly::ntt_fwd(scalar_ntt.data(), n, q);
    RlweCt ct_mul = ct0;
    rlwe_ntt_fwd_inplace(ct_mul, q, n);
    intel::hexl::EltwiseMultMod(ct_mul.b.data(), ct_mul.b.data(), scalar_ntt.data(), n, q, 1);
    intel::hexl::EltwiseMultMod(ct_mul.a.data(), ct_mul.a.data(), scalar_ntt.data(), n, q, 1);
    rlwe_ntt_inv_inplace(ct_mul, q, n);
    check_ct(ct_mul, mul_exp, "ct x scalar");
  });
}
