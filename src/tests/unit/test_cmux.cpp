#include "rlwe.h"
#include "tests.h"

// ============================================================================
// Unit test: CMux (ciphertext multiplexer) correctness.
//
// CMux selects between two RLWE ciphertexts under encryption. Given a GSW
// ciphertext of a selector bit s and encryptions of plaintexts a and b, it
// computes a + s * (b - a) with one external product, which is an encryption
// of a when s = 0 and of b when s = 1. The fold stage of the server is a
// binary tree of exactly this operation, so a broken CMux breaks every
// query that touches more than one database block.
//
// The test encrypts two random polynomials, builds GSW selectors for bit 0
// and for bit 1, runs CMux, decrypts, and requires an exact coefficient-wise
// match with the plaintext the selector should have chosen.
// ============================================================================
void PirTest::test_cmux() {
  print_func_name(__FUNCTION__);
  PirParams pir_params;
  rng::Csprng sk_rng = rng::Csprng::from_os();
  const RlweSk client_sk = gen_secret_key(params::degree, pir_params.get_q(), sk_rng);
  const size_t coeff_cnt = params::degree;
  const uint64_t q = pir_params.get_q();
  const uint64_t p = pir_params.get_plain_mod();
  const double sigma = pir_params.get_noise_std_dev();
  rng::Csprng rng(0x1234ULL);

  // Random plaintext polynomials a, b in [0, p).
  std::vector<uint64_t> a(coeff_cnt), b(coeff_cnt);
  std::uniform_int_distribution<uint64_t> dist(0, p - 1);
  for (size_t i = 0; i < coeff_cnt; ++i) { a[i] = dist(rng); b[i] = dist(rng); }

  RlweCt a_ct, b_ct;
  encrypt_message(a, client_sk, coeff_cnt, q, p, sigma, rng, a_ct);
  encrypt_message(b, client_sk, coeff_cnt, q, p, sigma, rng, b_ct);

  // The selector GSW must use the fold stage's gadget parameters (params::fold in the
  // config) INCLUDING its approximate
  // flag, matching the server's evaluator. Omitting the flag would build an
  // exact gadget at the approximate base and silently corrupt the result.
  Gadget data_gsw = Gadget::fold(pir_params);

  // Run mux on fresh copies (cmux mutates its x/y inputs) and require an
  // exact match against `expected` over all coefficients.
  auto check_mux = [&](uint64_t sel_bit, const std::vector<uint64_t> &expected) {
    RlweCt x = a_ct, y = b_ct;  // fresh copies per call
    std::vector<uint64_t> sel(coeff_cnt, 0); sel[0] = sel_bit;
    RgswCt sel_gsw = encrypt_rgsw(data_gsw, sel, client_sk, rng);

    RlweCt result;  // cmux sizes its output itself
    cmux(data_gsw, sel_gsw, x, y, result);

    RlwePt pt;
    decrypt_and_budget(result, client_sk, coeff_cnt, q, p, pt);
    size_t mismatches = 0;
    for (size_t i = 0; i < coeff_cnt; ++i)
      if (pt.data[i] != expected[i]) ++mismatches;
    BENCH_PRINT("    got[0..2]=" << pt.data[0] << " " << pt.data[1] << " "
                << pt.data[2] << ", expected " << expected[0] << " "
                << expected[1] << " " << expected[2]
                << " (" << mismatches << "/" << coeff_cnt << " wrong)");
    CHECK(mismatches == 0, "decrypted mux output differs from cleartext");
  };

  run_case("cmux(RGSW(1), a, b) == b", [&] { check_mux(1, b); });
  run_case("cmux(RGSW(0), a, b) == a", [&] { check_mux(0, a); });
}
