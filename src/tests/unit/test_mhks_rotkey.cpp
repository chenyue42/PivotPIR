#include "bv_keyswitch.h"
#include "rlwe.h"
#include "tests.h"
#include <vector>

// ============================================================================
// Bit-exactness of the "rotate the key" evaluation of a chained key-switch.
//
// With rotated key-switching the client ships key-switching keys for a few
// base generators only; an automorphism target without its own key is
// reached by a chain of base-generator steps (a sequence of generator
// substitutions). A ciphertext is a pair (a, b): a is the mask half (the
// random polynomial), b is the data half.
// The data half of a chained key-switch can be computed two ways:
//
//   * step by step (reference): at every chain step, apply that step's
//     automorphism to the running data polynomial, then accumulate the
//     step's gadget digits against its key (chain_b_side_rotate_ct);
//   * rotate the key: apply the full target automorphism to the data
//     polynomial ONCE, and instead rotate each step's digit rows and key
//     rows forward by the product of the chain elements that come after
//     that step; one fused multiply-accumulate over all rotated rows then
//     replaces the per-step passes (chain_b_side_rotate_key).
//
// Both are the same sum written in a different order, so the results must
// agree on every coefficient. The test runs every automorphism target the
// configured keys cover and compares the two data halves. The suffix-rotated
// digit and key rows are built by hand inside the test, so only the fused
// rotate-key function itself is under test here; the production path that
// prepares those rows is covered by the expansion tests. A FAILURE means
// the rotate-key path (the one the split expansion runs on the hot path)
// computes a different ciphertext than the plain chain.
// ============================================================================
void PirTest::test_mhks_rotkey() {
  print_func_name(__FUNCTION__);

  PirParams pir_params;
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const uint64_t p = pir_params.get_plain_mod();
  const double sigma = pir_params.get_noise_std_dev();
  const uint32_t two_n = static_cast<uint32_t>(2 * n);

  rng::Csprng rng(pick_seed(0));
  RlweSk sk = gen_secret_key(n, q, rng);
  bvks::KeySwitchKeySet keys = bvks::gen_expand_keys(pir_params, sk, rng);
  BENCH_PRINT("n=" << n << " key_switch.ell=" << params::key_switch.ell
              << " chained=" << (keys.chained ? "yes" : "no"));

  // A real ciphertext with a few distinctive coefficients.
  std::vector<uint64_t> pt(n, 0);
  pt[0] = 1; pt[1] = 2; pt[5] = 7; pt[200] = (p > 9) ? 9 : 1;
  RlweCt base_ct;
  encrypt_message(pt, sk, n, q, p, sigma, rng, base_ct);

  // The automorphism targets the keys actually cover: with rotated
  // key-switching, every target that has a stored chain; otherwise, every
  // target with its own key.
  std::vector<uint32_t> targets;
  if (keys.chained)
    for (const auto &kv : keys.chains) targets.push_back(kv.first);
  else
    for (const auto &k : keys.keys) targets.push_back(k.alpha);

  size_t total_mismatch = 0, longest = 0;
  for (uint32_t target : targets) {
    // The chain of base generators that composes to this target (a single
    // step when the target has its own key).
    const std::vector<uint32_t> chain =
        keys.chained ? keys.chains.at(target) : std::vector<uint32_t>{target};
    if (chain.empty()) continue;  // identity target: no key-switch to compare
    longest = std::max(longest, chain.size());
    const size_t chain_len = chain.size();

    // Mask-half pass: emits the gadget digits of every chain step, in NTT
    // form, laid out as consecutive per-step blocks of key.ell rows of n
    // coefficients each (the per-key gadget length, keys.get(g).ell). It also
    // advances the mask polynomial in ct, which this test does not use.
    RlweCt ct = base_ct;
    std::vector<uint64_t> digits =
        bvks::chain_a_side(ct, target, keys, pir_params);

    // Reference: the step-by-step data-half pass, which applies each step's
    // automorphism to the running data polynomial.
    std::vector<uint64_t> ref(base_ct.b);
    poly::ntt_fwd(ref.data(), n, q);
    bvks::chain_b_side_rotate_ct(ref.data(), target, keys, pir_params, digits);

    // Rotate-the-key path. suffix_prod[s] is the product (mod 2n) of the
    // chain elements after position s, with suffix_prod[last] = 1; rotating
    // step s's rows by suffix_prod[s] moves them into the frame the data
    // polynomial reaches only at the end of the chain.
    std::vector<uint32_t> suffix_prod(chain_len);
    suffix_prod[chain_len - 1] = 1;
    for (size_t s = chain_len - 1; s-- > 0;)
      suffix_prod[s] =
          static_cast<uint32_t>((uint64_t)suffix_prod[s + 1] * chain[s + 1] % two_n);

    std::vector<uint64_t> rotkey_out(base_ct.b);
    poly::ntt_fwd(rotkey_out.data(), n, q);  // still unrotated: the
                                              // rotate-key function applies
                                              // the target automorphism
                                              // internally
    // Build the suffix-rotated digit rows and key data rows (key.ell rows per
    // step, matching chain_a_side's layout), then call the PRODUCTION
    // rotate-key function (chain_b_side_rotate_key), so the test exercises
    // exactly the code the split expansion runs on the hot path.
    size_t n_rows = 0;
    for (uint32_t g : chain) n_rows += keys.get(g).ell;
    std::vector<uint64_t> rot_digits(n_rows * n), rot_keyb(n_rows * n);
    size_t row = 0;
    for (size_t s = 0; s < chain_len; ++s) {
      const bvks::KeySwitchKey &k_s = keys.get(chain[s]);
      for (size_t i = 0; i < k_s.ell; ++i, ++row) {
        poly::automorphism_ntt(digits.data() + row * n, n, suffix_prod[s],
                                rot_digits.data() + row * n);
        poly::automorphism_ntt(k_s.b_part(i), n, suffix_prod[s],
                                rot_keyb.data() + row * n);
      }
    }
    bvks::chain_b_side_rotate_key(rotkey_out.data(), target, rot_digits.data(),
                                  rot_keyb.data(), n_rows, pir_params);

    size_t diffs = 0;
    for (size_t k = 0; k < n; ++k) if (rotkey_out[k] != ref[k]) ++diffs;
    total_mismatch += diffs;
    BENCH_PRINT("  target=" << target << " chain=" << chain_len << " b diffs=" << diffs
                << (diffs == 0 ? "  [OK]" : "  [MISMATCH]"));
  }

  run_case("MHKS rotate-key b-side == chain b-side (bit-exact)", [&] {
    CHECK(total_mismatch == 0,
          std::to_string(total_mismatch) +
              " coefficient(s) differ; longest chain=" + std::to_string(longest));
  });
}
