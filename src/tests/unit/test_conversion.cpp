#include "gadget.h"
#include "rgsw.h"
#include "rlwe.h"
#include "tests.h"
#include <algorithm>

// ============================================================================
// Unit test: the RLWE -> RGSW conversion (conversion).
//
// The server receives the selector as RLev(m) (ell gadget-scaled RLWE rows)
// and must turn it into a full RGSW(m) before it can run external products.
// The conversion key is RLev(s^2), built client-side as
// encrypt_rlev(-s, slot=1) (see gen_conv_key); rlwe_to_rgsw
// rebuilds the missing RLev(-s*m) half from the query rows and that key.
//
// Two gadget sites cooperate, exactly as in the pipeline (see
// rlwe_to_rgsw / compress_expand.cpp): the RLev(m)
// rows are scaled by the fold gadget (the site of the later external
// products, so the row scaling matches the fold's decomposition), while the
// conversion key and the gadget products inside rlwe_to_rgsw run at the conversion
// site (params::conversion).
//
// The test, with a fixed seed:
//   1. builds RLev(m) for a message with a few distinct small coefficients;
//   2. converts it to RGSW(m) with a client-style conversion key;
//   3. multiplies RGSW(m) into a fresh BFV(1) with an external product at
//      the fold site and decrypts: the result must equal m with a positive
//      noise budget.
// The noise budgets of BFV(1) before and after the product are printed, so
// the noise cost of the conversion is visible (the RLev rows themselves have
// no defined budget: each row carries m scaled by a gadget power, so the
// budget is measured on the product instead).
//
// A failure means the conversion (or its key layout) is wrong, which would
// corrupt every fold in the stateless variants.
// ============================================================================
void PirTest::test_conversion() {
  print_func_name(__FUNCTION__);

  PirParams pir_params;
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const uint64_t p = pir_params.get_plain_mod();
  const uint64_t delta = q / p;
  const double sigma = pir_params.get_noise_std_dev();
  rng::Csprng rng(0x717A);  // fixed seed: deterministic test

  RlweSk sk = gen_secret_key(n, q, rng);

  // Message with a few distinct small coefficients.
  std::vector<uint64_t> msg(n, 0);
  msg[0] = 1; msg[1] = 2; msg[3] = 3; msg[8] = 5;

  // The two gadget sites: conversion for the conversion, fold for the row scaling
  // and the final external product.
  Gadget conv_gadget = Gadget::conv(pir_params);
  Gadget fold_gadget = Gadget::fold(pir_params);
  BENCH_PRINT("conversion site: L=" << pir_params.get_ell_conv()
              << " B=" << pir_params.get_log_B_conv()
              << " approx=" << (pir_params.get_conv_approx() ? "yes" : "no")
              << "   fold site: L=" << pir_params.get_ell_fold()
              << " B=" << pir_params.get_log_B_fold()
              << " approx=" << (pir_params.get_fold_approx() ? "yes" : "no"));

  // 1. RLev(m): ell fold-gadget-scaled rows, message in the phase (slot 0).
  // encrypt_rlev returns NTT-form [b || a] rows; rlwe_to_rgsw consumes
  // coefficient-form RlweCts, so each row is split and transformed back.
  RlevCt rlev_m = encrypt_rlev(fold_gadget, msg, sk, /*slot=*/0, rng, rng);
  std::vector<RlweCt> rlev_rows(rlev_m.size());
  for (size_t r = 0; r < rlev_m.size(); ++r) {
    rlev_rows[r].resize(n);
    std::copy(rlev_m[r].begin(), rlev_m[r].begin() + n, rlev_rows[r].b.begin());
    std::copy(rlev_m[r].begin() + n, rlev_m[r].end(), rlev_rows[r].a.begin());
    rlev_rows[r].ntt_form = true;
    rlwe_ntt_inv_inplace(rlev_rows[r], q, n);
  }

  // 2. Conversion key, client-style (mirrors gen_conv_key):
  // -s in coefficient form, encrypted at slot 1 -> RLev(s^2).
  std::vector<uint64_t> neg_s(sk.data.begin(), sk.data.end());
  poly::ntt_inv(neg_s.data(), n, q);
  for (size_t i = 0; i < n; i++)
    neg_s[i] = neg_s[i] ? q - neg_s[i] : 0;
  RlevCt conv_key = encrypt_rlev(conv_gadget, neg_s, sk, /*slot=*/1, rng, rng);

  // RLev(m) -> RGSW(m).
  RgswCt gsw_m;
  rlwe_to_rgsw(conv_gadget, rlev_rows, conv_key, gsw_m);

  // 3. BFV(1): a fresh encryption of zero plus Delta*1 in coefficient 0.
  RlweCt bfv_one;
  encrypt_zero(sk, n, q, sigma, rng, rng, bfv_one, /*ntt_form=*/false);
  bfv_one.b[0] = (bfv_one.b[0] + delta) % q;

  RlwePt pt;
  const int budget_fresh = decrypt_and_budget(bfv_one, sk, n, q, p, pt);
  BENCH_PRINT("noise budget, BFV(1) fresh:                  " << budget_fresh);

  // External product BFV(1) x RGSW(m) -> BFV(m), at the fold site (the rows
  // of gsw_m carry the fold gadget scaling).
  RlweCt prod;
  external_product(fold_gadget, gsw_m, bfv_one, prod);
  rlwe_ntt_inv_inplace(prod, q, n);
  const int budget_prod = decrypt_and_budget(prod, sk, n, q, p, pt);
  BENCH_PRINT("noise budget, after conversion + ext product: " << budget_prod
              << "  (drop " << budget_fresh - budget_prod << " bits)");

  run_case("conversion conversion: BFV(1) x converted RGSW(m) decrypts to m", [&] {
    CHECK(pt.data == msg, "decrypted polynomial does not equal the message");
    CHECK(budget_prod > 0, "non-positive noise budget after the conversion product");
  });
}
