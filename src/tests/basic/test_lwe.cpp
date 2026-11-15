#include "lwe.h"
#include "rlwe.h"
#include "tests.h"
#include <cmath>

// ============================================================================
// Unit test: the plain LWE encryption layer.
//
// PivotPIR's first dimension works on LWE ciphertexts. An LWE ciphertext of
// a message m is a mask vector a together with the scalar
// b = <a, s> + e + delta*m, where s is the secret vector, e is small noise,
// and delta = q/p scales the message from the plaintext modulus p up to the
// ciphertext modulus q. Decryption computes the phase b - <a, s> and rounds
// it to the nearest multiple of delta. The LWE secret is defined as the
// coefficient vector of the RLWE ring secret, so LWE and RLWE ciphertexts
// interoperate throughout the pipeline.
//
// Three sub-tests:
//   1. encrypt/decrypt round trip over edge-case and random messages;
//   2. fresh noise size: encrypting m = 0 makes the phase equal -e, so the
//      phase directly shows the noise, which must be tiny compared to q;
//   3. the shared secret: an RLWE ciphertext under the ring secret and LWE
//      ciphertexts under its coefficient vector must both decrypt.
//
// A failure means the base encryption layer is broken, and with it the
// whole PivotPIR path.
// ============================================================================
void PirTest::test_lwe() {
  print_func_name(__FUNCTION__);

  PirParams pir_params;
  const size_t   n     = params::degree;   // LWE dim n = ring degree n
  const uint64_t q     = pir_params.get_q();
  const uint64_t p     = pir_params.get_plain_mod();
  const double   sigma = pir_params.get_noise_std_dev();
  rng::Csprng rng(2024);

  BENCH_PRINT("LWE dim n=" << n << "  q=" << q << " (" << std::ceil(std::log2(q))
              << " bits)  p=" << p << "  sigma=" << sigma);

  // The LWE secret is the coefficient vector of the RLWE ring secret.
  RlweSk sk = gen_secret_key(n, q, rng);
  LweSk  s  = lwe_key_from_sk(sk, n, q);

  run_case("encrypt/decrypt round-trip over edge + random messages", [&] {
    constexpr size_t random_msgs = 128;
    std::vector<uint64_t> msgs = {0, 1, 2, p / 2, p - 1};
    std::uniform_int_distribution<uint64_t> md(0, p - 1);
    for (size_t i = 0; i < random_msgs; i++) msgs.push_back(md(rng));

    size_t mismatches = 0;
    for (uint64_t m : msgs) {
      LweCt ct;
      lwe_encrypt(m, s, n, q, p, sigma, rng, ct);
      uint64_t dec = lwe_decrypt(ct, s, q, p);
      if (dec != m) { BENCH_PRINT("  MISMATCH m=" << m << " dec=" << dec); mismatches++; }
    }
    BENCH_PRINT("    round-trip on " << msgs.size() << " messages, "
                << mismatches << " mismatches");
    CHECK(mismatches == 0, "LWE round-trip mismatch");
  });

  run_case("fresh noise magnitude (m=0 => phase = -e)", [&] {
    LweCt ct;
    lwe_encrypt(0, s, n, q, p, sigma, rng, ct);
    const uint64_t ph = lwe_phase(ct, s, q);
    const uint64_t abs_phase = (ph > q / 2) ? (q - ph) : ph;
    const double noise_bits =
        (abs_phase > 0) ? std::log2(static_cast<double>(abs_phase)) : 0.0;
    BENCH_PRINT("    fresh |phase(m=0)| = " << abs_phase << " (~" << noise_bits
                << " bits), budget ~"
                << (std::log2(static_cast<double>(q) / 2.0) - noise_bits) << " bits");
    // A fresh sample beyond 30 standard deviations is essentially impossible,
    // so exceeding this bound indicates a broken sampler or phase.
    const double noise_bound = 30.0 * sigma;
    BENCH_PRINT("    bound 30*sigma = " << noise_bound);
    CHECK(static_cast<double>(abs_phase) < noise_bound,
          "fresh LWE noise larger than 30 standard deviations");
  });

  run_case("RLWE and LWE decrypt under the shared ring secret", [&] {
    std::vector<uint64_t> m(n, 0);
    std::uniform_int_distribution<uint64_t> md(0, p - 1);
    for (size_t i = 0; i < n; i++) m[i] = md(rng);

    RlweCt rct; encrypt_message(m, sk, n, q, p, sigma, rng, rct);
    RlwePt rpt; decrypt_and_budget(rct, sk, n, q, p, rpt);
    const bool rlwe_ok = (rpt.data == m);

    bool lwe_ok = true;
    const std::vector<size_t> sample_idx = {0, 1, n / 2, n - 1};
    for (size_t k : sample_idx) {
      LweCt ct; lwe_encrypt(m[k], s, n, q, p, sigma, rng, ct);
      if (lwe_decrypt(ct, s, q, p) != m[k]) lwe_ok = false;
    }
    BENCH_PRINT("    RLWE decrypt " << (rlwe_ok ? "OK" : "FAIL")
                << ", LWE under same ring key " << (lwe_ok ? "OK" : "FAIL"));
    CHECK(rlwe_ok, "RLWE decryption under the ring secret failed");
    CHECK(lwe_ok, "LWE decryption under the shared coefficient vector failed");
  });
}
