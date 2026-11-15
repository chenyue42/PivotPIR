#include "rlwe.h"
#include "tests.h"
#include "hexl/hexl.hpp"
#include <algorithm>
#include <bit>
#include <cmath>

// ============================================================================
// The encryption primitives, checked bottom up.
//
// A ciphertext is a pair (a, b) with b = a*s + e + delta*m: a is the random
// mask polynomial, s the secret key, e fresh Gaussian noise, and delta = q/p
// lifts the message m above the noise. The phase b - a*s equals delta*m + e;
// decryption rounds the phase to the nearest multiple of delta, so it is
// correct while |e| stays below delta/2.
//
// Five sub-cases:
//   1. an encryption of zero decrypts to all zeros;
//   2. adding delta*m directly onto the b half of a zero encryption decrypts
//      to m, confirming the message scaling and the rounding;
//   3. the same zero round trip works when the ciphertext is produced in NTT
//      (transform) form;
//   4. the noise of a fresh ciphertext stays below a bound derived from sigma;
//   5. a larger sigma parameter measurably produces larger noise, confirming
//      the noise width is wired through to the sampler.
//
// A failure means encryption, decryption, or the noise sampling behind every
// ciphertext in the system is wrong.
// ============================================================================
void PirTest::test_rlwe_enc() {
  print_func_name(__FUNCTION__);

  PirParams pir_params;
  const size_t   n     = params::degree;
  const uint64_t q     = pir_params.get_q();
  const uint64_t p     = pir_params.get_plain_mod();
  const double   sigma = pir_params.get_noise_std_dev();

  rng::Csprng rng(12345);

  BENCH_PRINT("n=" << n << "  q=" << q << " (" << std::bit_width(q) << " bits)"
              << "  p=" << p << "  sigma=" << sigma);

  RlweSk sk = gen_secret_key(n, q, rng);
  BENCH_PRINT("Secret key: " << sk.data.size() << " NTT-form coefficients");

  // Decryption phase b - a*s of a coefficient-form ciphertext (a*s computed
  // through the transform). Shared by the two noise sub-cases below.
  auto phase_of = [&](const RlweCt &ct) {
    std::vector<uint64_t> as = ct.a;
    poly::ntt_fwd(as.data(), n, q);
    intel::hexl::EltwiseMultMod(as.data(), as.data(), sk.data.data(), n, q, 1);
    poly::ntt_inv(as.data(), n, q);
    std::vector<uint64_t> phase(n);
    intel::hexl::EltwiseSubMod(phase.data(), ct.b.data(), as.data(), n, q);
    return phase;
  };
  // Largest |coefficient| after center-lifting to (-q/2, q/2].
  auto max_abs_of = [&](const std::vector<uint64_t> &phase) {
    uint64_t max_abs = 0;
    for (size_t i = 0; i < n; i++) {
      const int64_t c = arith::center(phase[i], q);
      const uint64_t abs_val = (c < 0) ? static_cast<uint64_t>(-c) : static_cast<uint64_t>(c);
      if (abs_val > max_abs) max_abs = abs_val;
    }
    return max_abs;
  };

  run_case("encrypt_zero (coefficient form) decrypts to all zeros", [&] {
    RlweCt ct;
    encrypt_zero(sk, n, q, sigma, /*a_rng=*/rng, /*noise_rng=*/rng, ct, /*ntt_form=*/false);
    RlwePt pt;
    const int budget = decrypt_and_budget(ct, sk, n, q, p, pt);
    const size_t nonzero = std::count_if(pt.data.begin(), pt.data.end(),
                                         [](uint64_t v) { return v != 0; });
    BENCH_PRINT("    nonzero coeffs after decrypt: " << nonzero << " / " << n
                << ", budget=" << budget << " bits");
    CHECK(budget > 0, "fresh encryption of zero must have a positive noise budget");
    CHECK(nonzero == 0, "encryption of zero must decrypt to the zero polynomial");
  });

  run_case("encrypt(zero) + delta*m on b decrypts to m", [&] {
    RlweCt ct;
    encrypt_zero(sk, n, q, sigma, /*a_rng=*/rng, /*noise_rng=*/rng, ct, /*ntt_form=*/false);

    const uint64_t delta = q / p;
    const std::vector<uint64_t> m = {1, 2, 42, 0, 7, p - 1, p / 2, 3};
    for (size_t i = 0; i < m.size(); i++) {
      ct.b[i] = (ct.b[i] + (delta * m[i]) % q) % q;
    }

    RlwePt pt;
    const int budget = decrypt_and_budget(ct, sk, n, q, p, pt);
    BENCH_PRINT("    round-trip on " << m.size() << " coefficients, budget="
                << budget << " bits");
    CHECK(budget > 0, "noise budget must stay positive after adding delta*m");
    for (size_t i = 0; i < n; i++) {
      const uint64_t want = (i < m.size()) ? m[i] : 0;
      CHECK(pt.data[i] == want,
            "coefficient " + std::to_string(i) + " decrypted to the wrong value");
    }
  });

  run_case("encrypt_zero (NTT form) decrypts to all zeros", [&] {
    RlweCt ct;
    encrypt_zero(sk, n, q, sigma, /*a_rng=*/rng, /*noise_rng=*/rng, ct, /*ntt_form=*/true);

    RlwePt pt;
    const int budget = decrypt_and_budget(ct, sk, n, q, p, pt);
    const size_t nonzero = std::count_if(pt.data.begin(), pt.data.end(),
                                         [](uint64_t v) { return v != 0; });
    BENCH_PRINT("    ntt_form flag set: " << (ct.ntt_form ? "YES" : "NO")
                << ", nonzero coeffs: " << nonzero << ", budget=" << budget << " bits");
    CHECK(ct.ntt_form, "the ciphertext must carry the NTT-form flag");
    CHECK(budget > 0, "fresh NTT-form encryption must have a positive noise budget");
    CHECK(nonzero == 0, "NTT-form encryption of zero must decrypt to the zero polynomial");
  });

  run_case("fresh-ciphertext noise stays below a sigma-derived bound", [&] {
    // For an encryption of zero the phase b - a*s is the noise e itself.
    RlweCt ct;
    encrypt_zero(sk, n, q, sigma, /*a_rng=*/rng, /*noise_rng=*/rng, ct, /*ntt_form=*/false);
    const std::vector<uint64_t> phase = phase_of(ct);
    const uint64_t max_abs = max_abs_of(phase);
    const int budget = noise_budget(phase.data(), n, q, p);
    BENCH_PRINT("    max |phase| = " << max_abs
                << "  invariant noise budget = " << budget << " bits");

    // The expected maximum of n centered Gaussian draws is about
    // sigma * sqrt(2 ln n); 12 sigma sits far above that, so a correct sampler
    // stays below the bound except with negligible probability.
    const uint64_t bound = static_cast<uint64_t>(std::ceil(12.0 * sigma));
    CHECK(max_abs < bound, "fresh noise exceeds the 12-sigma bound");
    CHECK(budget > 0, "fresh encryption must have a positive noise budget");
  });

  run_case("larger sigma produces larger measured noise", [&] {
    auto max_noise_for_sigma = [&](double s) {
      RlweCt ct;
      encrypt_zero(sk, n, q, s, /*a_rng=*/rng, /*noise_rng=*/rng, ct, /*ntt_form=*/false);
      return max_abs_of(phase_of(ct));
    };
    // The three sigmas are separated by factors of 3.2 and ~9.4, wide enough
    // that sampling variation cannot reorder the measured maxima.
    const uint64_t e_small = max_noise_for_sigma(1.0);
    const uint64_t e_med   = max_noise_for_sigma(3.2);
    const uint64_t e_big   = max_noise_for_sigma(30.0);
    BENCH_PRINT("    sigma=1.0  -> max|e|=" << e_small);
    BENCH_PRINT("    sigma=3.2  -> max|e|=" << e_med);
    BENCH_PRINT("    sigma=30.0 -> max|e|=" << e_big);
    CHECK(e_small < e_med && e_med < e_big,
          "measured noise must grow monotonically with sigma");
  });
}
