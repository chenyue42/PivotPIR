#include "bv_keyswitch.h"
#include "rlwe.h"
#include "tests.h"
#include <vector>

// ============================================================================
// Bit-exactness of the split galois key-switch against the combined one.
//
// A ciphertext is a pair (a, b): a is the mask half (the random polynomial,
// which in the pipeline is derived from a public seed both sides share), b
// is the data half. A galois key-switch
// (apply an automorphism, then switch the result back to the original
// secret key) can run in one combined pass (substitution_step), or
// split into two:
//
//   * the mask-half pass (substitution_a_side): produces the new mask
//     polynomial and the gadget digits of the old one;
//   * the data-half pass (substitution_b_side): consumes those digits and
//     updates the data polynomial. It works in NTT form, so the caller
//     transforms the data polynomial in and back out.
//
// The split is what lets the pipeline precompute all mask-half work per
// database (the mask halves are known from the seed before any query). The
// two paths must agree on every coefficient of both halves; the test
// compares them for several galois exponents. A FAILURE means the split
// pair diverged from the combined key-switch, so the precomputed expansion
// would be wrong.
//
// This test covers ONE key-switch in isolation; compress_expand_roundtrip
// decrypts the split expansion across a whole tree.
// ============================================================================
void PirTest::test_mhks_split() {
  print_func_name(__FUNCTION__);

  PirParams pir_params;
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const uint64_t p = pir_params.get_plain_mod();
  const double sigma = pir_params.get_noise_std_dev();

  BENCH_PRINT("n=" << n << " key_switch.ell=" << params::key_switch.ell << " q=" << q);

  rng::Csprng rng(pick_seed(0));
  RlweSk sk = gen_secret_key(n, q, rng);

  // A real (coefficient-form) ciphertext with a few distinctive coefficients.
  std::vector<uint64_t> pt(n, 0);
  pt[0] = 1; pt[1] = 2; pt[5] = 7; pt[200] = (p > 9) ? 9 : 1;
  RlweCt base_ct;
  encrypt_message(pt, sk, n, q, p, sigma, rng, base_ct);

  // A few galois exponents of the kinds the expansion uses: the canonical
  // per-level indices (n >> r) + 1 for levels r = 5, 3, 2, 0, plus one
  // relaxed level-5 index (congruent to (n >> 5) + 1 modulo 2n/2^5, the
  // admissible coset at that level). All entries derive from n; the relaxed
  // one needs n >= 32, which every configured degree satisfies.
  const std::vector<uint32_t> galois_ks = {
      static_cast<uint32_t>((n >> 5) + 1),                        // level 5
      static_cast<uint32_t>((n >> 5) + 1 + 6 * ((2 * n) >> 5)),   // relaxed level 5
      static_cast<uint32_t>((n >> 3) + 1),                        // level 3
      static_cast<uint32_t>((n >> 2) + 1),                        // level 2
      static_cast<uint32_t>(n + 1)};                              // level 0

  size_t total_mismatch = 0;
  for (uint32_t gk : galois_ks) {
    bvks::KeySwitchKey ksk = bvks::gen_key_switch_key(pir_params, sk, gk, rng, rng);

    // Reference: the combined in-place key-switch.
    RlweCt ref = base_ct;
    bvks::substitution_step(ref, gk, ksk, pir_params);

    // Split path: the mask-half pass emits the gadget digits and the new
    // mask polynomial; the data-half pass consumes the digits in NTT form
    // (so the data polynomial is transformed in and back out) and updates
    // it in place.
    std::vector<uint64_t> digits(params::key_switch.ell * n);
    std::vector<uint64_t> a_out(n), b_out(base_ct.b);
    bvks::substitution_a_side(base_ct.a.data(), gk, ksk, pir_params,
                              a_out.data(), digits.data());
    poly::ntt_fwd(b_out.data(), n, q);
    bvks::substitution_b_side(b_out.data(), gk, ksk, pir_params, digits.data());
    poly::ntt_inv(b_out.data(), n, q);

    size_t b_diffs = 0, a_diffs = 0;
    for (size_t i = 0; i < n; ++i) {
      if (b_out[i] != ref.b[i]) ++b_diffs;
      if (a_out[i] != ref.a[i]) ++a_diffs;
    }
    total_mismatch += b_diffs + a_diffs;
    BENCH_PRINT("  alpha=" << gk << "  b diffs=" << b_diffs
                << "  a diffs=" << a_diffs
                << (b_diffs + a_diffs == 0 ? "  [OK]" : "  [MISMATCH]"));
  }

  run_case("MHKS a/b-split == combined key-switch (bit-exact)", [&] {
    CHECK(total_mismatch == 0,
          std::to_string(total_mismatch) + " coefficient(s) differ from the "
          "combined substitution_step");
  });
}
