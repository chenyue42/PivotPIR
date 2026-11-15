#include "bv_keyswitch.h"
#include <algorithm>
#include "gadget.h"
#include "rgsw.h"
#include "packing_pivotpack.h"
#include "rlwe.h"
#include "tests.h"

// ============================================================================
// Sub-test: generic two-key switch (no automorphism).
//
// Key switching converts a ciphertext under sk1 into one under sk2 without
// decrypting. The switch key is RLev_{s2}(-s1): rows encrypting -s1 * g_i
// under s2, the same shape gen_key_switch_key builds for RLev(-tau(s)),
// with tau = identity and a SECOND secret as the encryption key. The apply
// is the non-automorphism core of substitution_step: decompose the a half,
// take the gadget product against the key, and add the b half in --
// realized here with the library's gadget_product.
//   b' = b + <g^{-1}(a), key_b>,  a' = <g^{-1}(a), key_a>
//   phase under s2: b + gp_b - gp_a*s2 = b + a*(-s1) = the phase under s1.
// ============================================================================
static void test_two_key_switch(PirParams &pir_params) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const uint64_t p = pir_params.get_plain_mod();
  const double sigma = pir_params.get_noise_std_dev();
  rng::Csprng rng(7777);  // fixed seed: deterministic test

  const RlweSk sk1 = gen_secret_key(n, q, rng);
  const RlweSk sk2 = gen_secret_key(n, q, rng);

  // Message with a few distinctive coefficients, encrypted under sk1.
  std::vector<uint64_t> pt(n, 0);
  pt[0] = 1; pt[1] = 2; pt[5] = 5; pt[100] = 42;
  RlweCt ct;
  encrypt_message(pt, sk1, n, q, p, sigma, rng, ct);

  // -s1 in coefficient form (the switch-key message).
  std::vector<uint64_t> neg_s1(sk1.data.begin(), sk1.data.end());
  poly::ntt_inv(neg_s1.data(), n, q);
  for (size_t i = 0; i < n; i++)
    neg_s1[i] = neg_s1[i] ? q - neg_s1[i] : 0;

  // Switch key at the KS gadget site (params::key_switch), rows under sk2, slot 0
  // (message in the phase) -- gen_key_switch_key with tau = identity and the
  // other secret.
  Gadget ks_gadget(pir_params, params::key_switch.ell, bvks::key_switch_base_log2(pir_params),
                   params::is_approx(params::key_switch));
  const RlevCt switch_key = encrypt_rlev(ks_gadget, neg_s1, sk2, /*slot=*/0, rng, rng);

  // Apply: gadget product of the a half against the key, then add the b half.
  RlweCt switched;
  gadget_product(ks_gadget, ct.a.data(), switch_key, switched);  // NTT form
  rlwe_ntt_inv_inplace(switched, q, n);
  for (size_t i = 0; i < n; i++)
    switched.b[i] = (switched.b[i] + ct.b[i]) % q;

  RlwePt dec;
  const int budget = decrypt_and_budget(switched, sk2, n, q, p, dec);
  BENCH_PRINT("two-key switch: noise budget after switch = " << budget);
  run_case("generic two-key switch preserves the message under sk2", [&] {
    CHECK(dec.data == pt, "decryption under sk2 does not match the message");
    CHECK(budget > 0, "two-key switch: non-positive noise budget");
  });
}

// ============================================================================
// Unit test: Galois automorphism with BV key-switching.
//
// A Galois automorphism maps a polynomial f(x) to f(x^k), permuting (and
// sign-flipping) its coefficients. Applied to a ciphertext, it yields an
// encryption of the permuted plaintext, except that the result decrypts
// under the permuted secret key. Key-switching fixes this: using a
// key-switching key (an encryption of the permuted secret in
// gadget-decomposed form, the BV method), the server converts the ciphertext
// back to one that decrypts under the original key. Query expansion is built
// from exactly this operation.
//
// The test encrypts a plaintext with a few distinctive coefficients, applies
// a level-3 expansion automorphism plus key-switching, decrypts under the
// original key, and requires an exact match with the automorphism applied
// directly to the plaintext. A failure means key-switching is wrong or too
// noisy, which would break the query expansion. (The KS-site gadget decomposition itself is pinned by
// test_decomp.)
// ============================================================================
// Key sets made under one secret must not share a mask row. If a PivotPack key
// row and an expansion key row had the same public a, their difference would
// be a known linear function of the secret with small error (bug B2).
static void test_key_masks_distinct(const PirParams &pir_params) {
  run_case("PivotPack and expansion keys share no mask row", [&] {
    constexpr size_t n = params::degree;
    rng::Csprng rng(7);
    const RlweSk sk = gen_secret_key(n, pir_params.get_q(), rng);
    const size_t height = pir_params.get_expan_height();
    const std::vector<uint32_t> exp_gens{bvks::expansion_generator(n, height)};
    const bvks::KeySwitchKeySet expand =
        bvks::gen_expand_keys(pir_params, sk, exp_gens, height, rng);
    const bvks::KeySwitchKeySet pack =
        gen_pivotpack_keys(pir_params, sk, std::vector<uint32_t>{5u, 1647u}, rng, 1, 29);
    for (const auto &kp : pack.keys)
      for (const auto &ke : expand.keys)
        for (size_t i = 0; i < std::min(kp.rlev.size(), ke.rlev.size()); ++i)
          CHECK(!std::equal(kp.a_part(i), kp.a_part(i) + n, ke.a_part(i)),
                "packing key " + std::to_string(kp.alpha) + " and expansion key " +
                    std::to_string(ke.alpha) + " share mask row " + std::to_string(i));
  });
}

void PirTest::test_bv_keyswitch() {
  print_func_name(__FUNCTION__);

  PirParams pir_params;
  constexpr size_t n  = params::degree;
  const uint64_t q = pir_params.get_q();
  const uint64_t p    = pir_params.get_plain_mod();
  const double sigma  = pir_params.get_noise_std_dev();
  // The level-3 expansion automorphism x -> x^(n/8 + 1).
  const uint32_t alpha = static_cast<uint32_t>((n >> 3) + 1);

  BENCH_PRINT("n=" << n << " p=" << p);

  rng::Csprng rng(pick_seed(0));
  RlweSk sk = gen_secret_key(n, q, rng);

  // Build a plaintext with a few distinctive coefficients.
  std::vector<uint64_t> pt(n, 0);
  pt[0] = 1; pt[1] = 2; pt[2] = 3;
  pt[10] = 10; pt[11] = 11; pt[12] = 12;

  // Encrypt (coeff form).
  RlweCt ct;
  encrypt_message(pt, sk, n, q, p, sigma, rng, ct);

  // Expected result: the automorphism x -> x^k applied to the plaintext.
  std::vector<uint64_t> pt_auto(n, 0);
  poly::automorphism_coeff(pt.data(), n, alpha, p, pt_auto.data());

  // substitution_step expects a coefficient-form ciphertext.
  auto bv_ksk = bvks::gen_key_switch_key(pir_params, sk, alpha, rng, rng);
  bvks::substitution_step(ct, alpha, bv_ksk, pir_params);

  RlwePt dec_bv;
  decrypt_and_budget(ct, sk, n, q, p, dec_bv);

  // Compare against the automorphism applied directly to the plaintext.
  size_t diffs = 0;
  for (size_t i = 0; i < n; i++) {
    if (dec_bv.data[i] != pt_auto[i]) {
      if (diffs < 5)
        BENCH_PRINT("  [" << i << "] expected=" << pt_auto[i]
                    << "  got=" << dec_bv.data[i]);
      ++diffs;
    }
  }
  run_case("BV key-switch matches native plaintext automorphism", [&] {
    CHECK(diffs == 0, std::to_string(diffs) + " of " + std::to_string(n) +
                          " coefficients differ");
  });

  test_two_key_switch(pir_params);
  test_key_masks_distinct(pir_params);
}
