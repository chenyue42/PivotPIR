#include "pivotpir.h"
#include "rlwe.h"
#include "tests.h"

// ============================================================================
// Unit test: modulus switching on the response ciphertext.
//
// Before returning a response, the server rescales the ciphertext from the
// working modulus q down to a much smaller modulus q_res: every
// coefficient is multiplied by q_res/q and rounded. This shrinks the
// response by the ratio of the two modulus widths and adds only a small
// rounding error, which the remaining noise budget absorbs.
//
// The test encrypts a random full-length plaintext, switches the ciphertext
// down to q_res, and checks two things: the client still decrypts the
// exact plaintext, and every coefficient of both ciphertext halves lies in
// [0, q_res), confirming the response really became small. A failure
// means the rescaling is wrong or too noisy, which would corrupt the final
// response of every construction.
// ============================================================================
void PirTest::test_mod_switch() {
  print_func_name(__FUNCTION__);
  PirParams pir_params;
  rng::Csprng sk_rng = rng::Csprng::from_os();
  const RlweSk client_sk = gen_secret_key(params::degree, pir_params.get_q(), sk_rng);
  const size_t coeff_cnt = params::degree;
  const uint64_t q = pir_params.get_q();
  const uint64_t q_res = pir_params.get_q_res();
  const uint64_t p = pir_params.get_plain_mod();
  const double sigma = pir_params.get_noise_std_dev();
  rng::Csprng rng(0x5417CULL);

  // Random full-polynomial plaintext in [0, p).
  std::vector<uint64_t> pt_in(coeff_cnt);
  std::uniform_int_distribution<uint64_t> dist(0, p - 1);
  for (size_t i = 0; i < coeff_cnt; ++i) pt_in[i] = dist(rng);
  BENCH_PRINT("q=" << q << " (" << std::bit_width(q) << "b) -> q_res="
              << q_res << " (" << std::bit_width(q_res)
              << "b), p=" << p << "  (response shrinks by the width ratio)");

  RlweCt ct;
  encrypt_message(pt_in, client_sk, coeff_cnt, q, p, sigma, rng, ct);
  // Noise budget before and after the switch: the rescale costs only a few
  // bits of headroom relative to the smaller modulus.
  RlwePt tmp;
  const int budget_before = decrypt_and_budget(ct, client_sk, coeff_cnt, q, p, tmp);
  rlwe_mod_switch_inplace(ct, q, q_res);
  const int budget_after = decrypt_and_budget(ct, client_sk, coeff_cnt, q_res, p, tmp);
  BENCH_PRINT("noise budget: " << budget_before << " bits under q -> "
              << budget_after << " bits under q_res");

  run_case("mod-switch round-trip recovers the plaintext", [&] {
    RlwePt out = decrypt_response(pir_params, client_sk, ct);
    size_t mismatches = 0;
    for (size_t i = 0; i < coeff_cnt; ++i)
      if (out.data[i] != pt_in[i]) ++mismatches;
    BENCH_PRINT("    mismatches=" << mismatches << "/" << coeff_cnt);
    CHECK(mismatches == 0, "decryption after mod-switch did not recover the plaintext");
  });

  // Both cases inspect the same `ct`, which was switched down above; the
  // second case therefore depends on the switch having already happened.
  run_case("all coefficients fit in [0, q_res) after mod-switch", [&] {
    size_t over = 0;
    for (size_t i = 0; i < coeff_cnt; ++i)
      if (ct.b[i] >= q_res || ct.a[i] >= q_res) ++over;
    BENCH_PRINT("    coeffs >= q_res: " << over << "/" << (2 * coeff_cnt));
    CHECK(over == 0, "a mod-switched coefficient did not fit in the small modulus");
  });
}
