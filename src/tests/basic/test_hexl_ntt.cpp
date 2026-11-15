#include "rlwe.h"
#include "tests.h"
#include "hexl/hexl.hpp"
#include <array>

// ============================================================================
// Sanity checks for the NTT wrappers (poly::ntt_fwd / poly::ntt_inv, built
// on the Intel HEXL library) and for basic decryption on top of them.
//
// The NTT (number-theoretic transform) is the modular Fourier transform that
// turns polynomial multiplication in the ring Z_q[x]/(x^n+1) into pointwise
// multiplication of transformed coefficient vectors. Three checks:
//   1. forward then inverse transform returns the input unchanged;
//   2. multiplying two polynomials in the transform domain matches a
//      schoolbook negacyclic product computed directly (x^n = -1 in this
//      ring, so product terms that reach degree n wrap with a sign flip);
//   3. a BFV encrypt/decrypt round trip recovers the message, which
//      exercises the transform inside key generation, encryption, and
//      decryption together.
//
// A failure makes every homomorphic operation in the codebase suspect, since
// they all run through these wrappers.
// ============================================================================
void PirTest::test_hexl_ntt() {
  print_func_name(__FUNCTION__);
  constexpr size_t n = params::degree;
  PirParams pir_params;
  // q is the composite modulus q1*q2. PirParams registers its CRT-combined
  // 2N-th root with utils at construction, so poly::ntt_fwd / ntt_inv work on
  // this composite modulus (HEXL alone would assume a prime).
  const uint64_t q = pir_params.get_q();
  const uint64_t p = pir_params.get_plain_mod();
  BENCH_PRINT("n=" << n << ", q=" << q);
  rng::Csprng rng(42);

  run_case("NTT round-trip: ntt_inv(ntt_fwd(x)) == x", [&] {
    std::vector<uint64_t> x(n), y(n);
    sample_uniform_poly(x.data(), n, q, rng);
    y = x;
    poly::ntt_fwd(y.data(), n, q);
    poly::ntt_inv(y.data(), n, q);
    CHECK(x == y, "NTT forward/inverse did not round-trip");
  });

  run_case("NTT multiply == schoolbook negacyclic product mod q", [&] {
    // Sparse polynomials with known coefficient positions. a has a coefficient
    // at degree n-1, so the a[n-1]*b[1] term reaches degree n and must wrap
    // around negated (x^n = -1); the low-degree terms check the plain part.
    std::vector<uint64_t> a(n, 0), b(n, 0);
    a[0] = 1; a[1] = 2; a[n - 1] = 3;
    b[0] = 4; b[1] = 5;
    const std::array<size_t, 3> a_nonzero = {0, 1, n - 1};
    const std::array<size_t, 2> b_nonzero = {0, 1};
    std::vector<uint64_t> expect(n, 0);  // a*b in Z_q[x]/(x^n+1)
    for (size_t i : a_nonzero)
      for (size_t j : b_nonzero) {
        size_t k = i + j;
        unsigned __int128 term = (unsigned __int128)a[i] * b[j] % q;
        if (k >= n) { k -= n; term = (q - (uint64_t)term) % q; }
        expect[k] = (uint64_t)(((unsigned __int128)expect[k] + term) % q);
      }
    std::vector<uint64_t> fa = a, fb = b;
    poly::ntt_fwd(fa.data(), n, q);
    poly::ntt_fwd(fb.data(), n, q);
    std::vector<uint64_t> fc(n);
    intel::hexl::EltwiseMultMod(fc.data(), fa.data(), fb.data(), n, q, 1);
    poly::ntt_inv(fc.data(), n, q);
    CHECK(fc == expect, "NTT-domain multiply does not match the negacyclic product");
  });

  run_case("BFV-style decrypt phase = b - a*s recovers m", [&] {
    // Deliberate overlap with test_bfv: if the two cases above pass and this
    // one fails, the fault is in how key generation, encryption, and
    // decryption compose the transforms, so the overlap localizes the bug.
    // The phase b - a*s equals delta*m + e for small noise e, where
    // delta = q/p scales the message above the noise; decryption rounds the
    // phase to the nearest multiple of delta. One message value in
    // coefficient 0.
    RlweSk sk = gen_secret_key(n, q, rng);
    const uint64_t m = 7;  // below every configured p
    std::vector<uint64_t> msg(n, 0); msg[0] = m;
    RlweCt ct;
    encrypt_message(msg, sk, n, q, p, pir_params.get_noise_std_dev(), rng, ct);
    RlwePt pt;
    const int budget = decrypt_and_budget(ct, sk, n, q, p, pt);
    CHECK(budget > 0, "fresh ciphertext must have a positive noise budget");
    CHECK(pt.data[0] == m, "BFV decrypt did not recover m");
    for (size_t i = 1; i < n; ++i)
      CHECK(pt.data[i] == 0, "coefficient " + std::to_string(i) + " must decrypt to 0");
  });

  // The NTT-domain automorphism is computed from the slot layout
  // (poly::ntt_source), not stored. It must equal the permutation found by
  // probing the NTT itself, with no sign flips, for every odd alpha, and the
  // direct route INTT -> coefficient automorphism -> NTT for random alphas.
  run_case("NTT-domain automorphism formula == probed permutation, every odd alpha", [&] {
    const poly::NttSlots &t = poly::ntt_slots(n);
    for (uint32_t alpha = 1; alpha < 2 * n; alpha += 2) {
      const ref::NttGaloisPerm &gp = ref::ntt_galois_perm(n, alpha, q);
      for (size_t s = 0; s < n; ++s) {
        CHECK(!gp.neg[s], "probe found a sign flip at alpha " + std::to_string(alpha));
        CHECK(gp.perm[s] == poly::ntt_source(t, s, alpha, n),
              "formula != probe at alpha " + std::to_string(alpha));
      }
    }
  });
  run_case("automorphism_ntt == INTT, coefficient automorphism, NTT", [&] {
    std::vector<uint64_t> x(n), coeff(n), rot(n), want(n), got(n);
    for (int trial = 0; trial < 16; ++trial) {
      const uint32_t alpha = static_cast<uint32_t>(2 * (rng() % n) + 1);
      for (auto &v : x) v = rng() % q;
      coeff = x;
      poly::ntt_inv(coeff.data(), n, q);
      poly::automorphism_coeff(coeff.data(), n, alpha, q, rot.data());
      want = rot;
      poly::ntt_fwd(want.data(), n, q);
      poly::automorphism_ntt(x.data(), n, alpha, got.data());
      CHECK(got == want, "automorphism_ntt differs at alpha " + std::to_string(alpha));
    }
  });
}
