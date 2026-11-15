#include "gadget.h"
#include "rlwe.h"
#include "tests.h"
#include <stdexcept>

// ============================================================================
// Unit test: the external product.
//
// The external product multiplies a BFV ciphertext by a GSW ciphertext (an
// encryption of a small value stored row by row in gadget-decomposed form)
// and returns a BFV encryption of the product of the two plaintexts. It is
// the arithmetic core of CMux and therefore of the whole fold stage.
//
// The test uses the fold stage's gadget parameters (params::fold in the
// config) and checks the two defining
// cases: BFV(a) x GSW(1) must decrypt to a, and BFV(a) x GSW(0) must
// decrypt to 0, both with a positive noise budget (the noise budget is the
// number of bits of headroom left before noise would corrupt decryption).
// It also times 100 external products. A failure means the external product
// or its gadget is broken, which would corrupt every fold. The gadget
// decomposition itself is covered by test_decomp.
// ============================================================================
void PirTest::test_external_product() {
  print_func_name(__FUNCTION__);
  PirParams pir_params;
  constexpr size_t n = params::degree;

  // ================== Create GSW(1) and GSW(0) ==================
  const size_t gadget_len = pir_params.get_ell_fold();
  const size_t base_log2 = pir_params.get_log_B_fold();
  Gadget data_gsw(pir_params, gadget_len, base_log2,
                   pir_params.get_fold_approx());

  std::vector<uint64_t> one(n);
  std::vector<uint64_t> zero(n);
  one[0] = 1;

  const uint64_t q = pir_params.get_q();
  const uint64_t p = pir_params.get_plain_mod();
  rng::Csprng rng(0xE47B0DULL);  // fixed seed: reproducible runs
  RlweSk rlwe_sk = gen_secret_key(n, q, rng);

  RgswCt one_gsw  = encrypt_rgsw(data_gsw, one,  rlwe_sk, rng);
  RgswCt zero_gsw = encrypt_rgsw(data_gsw, zero, rlwe_sk, rng);

  // ================== Create BFV(a) ==================
  // Coefficients just above p/2: they are negative after centering, so the
  // product also exercises the signed half of the plaintext range.
  std::vector<uint64_t> a(n);
  a[0] = p / 2 + 1; a[1] = p / 2 + 2; a[2] = p / 2 + 3;
  RlweCt a_encrypted;
  encrypt_message(a, rlwe_sk, n, q, p,
              pir_params.get_noise_std_dev(), rng, a_encrypted);

  // Expected plaintexts: BFV(a) * GSW(1) = a, BFV(a) * GSW(0) = 0.
  RlwePt expect_a;    expect_a.data = a;
  RlwePt expect_zero; expect_zero.data = zero;

  // ================== Test external product ==================
  // external_product sizes its output and marks it NTT form itself.
  RlweCt ext_prod_res;
  RlwePt result;

  external_product(data_gsw, one_gsw, a_encrypted, ext_prod_res);
  rlwe_ntt_inv_inplace(ext_prod_res, q, n);
  {
    int budget = decrypt_and_budget(ext_prod_res, rlwe_sk, n, q, p, result);
    BENCH_PRINT("BFV(a) * RGSW(1): noise budget " << budget);
    CHECK(result.data == expect_a.data, "BFV(a) * RGSW(1) != a");
    CHECK(budget > 0, "BFV(a) * RGSW(1): non-positive noise budget");
  }
  PRINT_BAR;

  external_product(data_gsw, zero_gsw, a_encrypted, ext_prod_res);
  rlwe_ntt_inv_inplace(ext_prod_res, q, n);
  {
    int budget = decrypt_and_budget(ext_prod_res, rlwe_sk, n, q, p, result);
    BENCH_PRINT("BFV(a) * RGSW(0): noise budget " << budget);
    CHECK(result.data == expect_zero.data, "BFV(a) * RGSW(0) != 0");
    CHECK(budget > 0, "BFV(a) * RGSW(0): non-positive noise budget");
  }
  PRINT_BAR;

  // Time 100 external products BFV(a) * GSW(1).
  STOPWATCH(t0);
  for (size_t i = 0; i < 100; i++) {
    external_product(data_gsw, one_gsw, a_encrypted, ext_prod_res);
  }
  BENCH_PRINT("external product: " << ELAPSED_MS(t0) / 100 << " ms");
}
