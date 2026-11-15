#include "lwe.h"
#include "packing_inspiring.h"
#include "rlwe.h"
#include "tests.h"
#include <cmath>

// ============================================================================
// Gadget sweep and round-trip test of the InspiRING-style flat pack: n LWE
// ciphertexts merged into one RLWE ciphertext (coefficient i holds message
// i) in a single linear pass. Two similar names appear in this file:
// InspiRING is the packing algorithm implemented here; InsPIRe is a
// different PIR system whose pack benchmark is used as a timing comparison
// point below.
//
// The pack splits into an offline half over the mask halves of the inputs
// (query-independent digit tables, reusable across queries on the same
// database) and an online half over the data halves (per query). The gadget
// (ell digits of B bits) controls its noise/speed trade; B = 0 means the
// exact signed decomposition, B > 0 means the approximate decomposition
// that drops the lowest bits of each mask coefficient.
//
// The test:
//   1. sweeps a grid of (ell, B) settings and prints correctness, noise
//      budget, and keygen / offline / online times per row;
//   2. times the steady-state online cost for two settings;
//   3. re-runs keygen twice and demands BIT-IDENTICAL offline digit tables,
//      which is what makes the tables per-database.
//
// A FAILURE on the ell=8 exact baseline means the pack itself is broken; a
// FAILURE on the default (params::inspiring_pack.ell/params::inspiring_pack.log_B) means the committed operating point
// no longer decrypts; a determinism FAILURE means the packing-key mask
// halves are no longer derived from the shared public seed.
// ============================================================================
void PirTest::test_packing_inspiring() {
  print_func_name(__FUNCTION__);

  PirParams pir_params;
  const size_t   n     = params::degree;
  const uint64_t q     = pir_params.get_q();
  const uint64_t p     = pir_params.get_plain_mod();
  const double   sigma = pir_params.get_noise_std_dev();
  const size_t   q_bits = pir_params.get_ct_mod_width();
  rng::Csprng rng(2024);

  BENCH_PRINT("flat pack n=" << n << " LWE -> 1 RLWE   q=" << q << " ("
              << std::ceil(std::log2(q)) << " bits)  p=" << p
              << "  (config pack gadget L=" << params::inspiring_pack.ell << "/B=" << params::inspiring_pack.log_B << ")");

  RlweSk sk = gen_secret_key(n, q, rng);
  LweSk  s  = lwe_key_from_sk(sk, n, q);

  // Distinct messages m[i] = i mod p, so any permutation or scaling of the
  // packed coefficients is visible after decryption.
  std::vector<uint64_t> m(n);
  for (size_t i = 0; i < n; i++) m[i] = i % p;

  std::vector<LweCt> lwes(n);
  for (size_t i = 0; i < n; i++) lwe_encrypt(m[i], s, n, q, p, sigma, rng, lwes[i]);

  // Split each input into the two halves the packing consumes: the mask half
  // (the LWE "a" vector rearranged into a polynomial by lwe_to_trivial_rlwe)
  // and the data half (the scalar b). These do not depend on the gadget, so
  // they are built once for the whole sweep.
  std::vector<std::vector<uint64_t>> pack_a_inputs(n);
  std::vector<uint64_t> b_values(n);
  for (size_t j = 0; j < n; j++) {
    RlweCt triv = lwe_to_trivial_rlwe(lwes[j], n, q);
    pack_a_inputs[j] = std::move(triv.a);
    b_values[j] = lwes[j].b % q;
  }

  auto ms = [](auto a, auto b) { return static_cast<long>(MS_BETWEEN(a, b)); };

  // Sweep grid of (ell, B). B = 0 selects the exact signed decomposition;
  // B > 0 selects the approximate decomposition, which keeps only the top
  // ell*B bits of each mask coefficient and drops the remaining q_bits - ell*B.
  struct GadgetPt { size_t L, B; };
  const std::vector<GadgetPt> sweep = {
      {8, 0}, {6, 0}, {4, 0}, {3, 0}, {3, 16}, {3, 14}, {3, 12},
      {2, 0}, {2, 22}, {2, 20}, {2, 18},   // ell=2 approx: candidates for smaller
                                           // online digit tables
      {1, 32}, {1, 31}, {1, 30}, {1, 29}, {1, 28}, {1, 27},
      {1, 26}, {1, 25}, {1, 24}, {1, 22}}; // ell=1 approx: B swept around the
      // point where the gadget-digit noise (grows with B) equals the
      // dropped-bits rounding noise (shrinks with B):
      // 2B ~ q_bits + log2(sqrt(2/3)/sigma)

  BENCH_PRINT("  L   B  base  drop  approx | match/n   budget | keygen  offline  online (ms)");
  BENCH_PRINT("  --------------------------+------------------+---------------------------");

  bool baseline_ok = false, default_ok = false;
  int default_budget = 0;
  for (const auto &g : sweep) {
    const size_t base = params::resolve_base(g.L, g.B);
    const bool   approx = params::is_approx(g.L, g.B);
    const size_t drop = (g.B && g.L * g.B < q_bits) ? (q_bits - g.L * g.B) : 0;

    STOPWATCH(t0);
    InspiringKeys keys = gen_inspiring_keys(pir_params, sk, n, g.L, g.B);
    STOPWATCH(t1);
    InspiringTables off = inspiring_offline(pack_a_inputs, keys, pir_params);
    STOPWATCH(t2);
    RlweCt packed = inspiring_online(b_values, off, keys, pir_params);
    STOPWATCH(t3);

    RlwePt pt;
    int budget = decrypt_and_budget(packed, sk, n, q, p, pt);
    size_t match = 0;
    for (size_t i = 0; i < n; i++) if (pt.data[i] == m[i]) match++;
    if (g.L == 8 && g.B == 0) baseline_ok = (match == n);
    const bool is_default = (g.L == params::inspiring_pack.ell && g.B == params::inspiring_pack.log_B);
    if (is_default) { default_ok = (match == n); default_budget = budget; }

    char line[256];
    std::snprintf(line, sizeof(line),
                  "  %zu  %2zu  %4zu  %4zu   %-5s | %5zu/%zu  %3d bits | %5ld  %6ld  %5ld %s",
                  g.L, g.B, base, drop, approx ? "yes" : "no", match, n, budget,
                  ms(t0, t1), ms(t1, t2), ms(t2, t3), is_default ? " <- default" : "");
    BENCH_PRINT(line);
  }

  // Steady-state online cost per n->1 batch. The first (untimed) call
  // fills an internal per-key cache; the timed loop then measures the cost a
  // long-running server pays per batch. This is the number comparable to the
  // per-batch time of InsPIRe's own `pack` benchmark.
  constexpr int online_reps = 8;
  for (const auto &g : {GadgetPt{params::inspiring_pack.ell, params::inspiring_pack.log_B}, GadgetPt{3, 0}}) {
    InspiringKeys keys = gen_inspiring_keys(pir_params, sk, n, g.L, g.B);
    InspiringTables off = inspiring_offline(pack_a_inputs, keys, pir_params);
    (void)inspiring_online(b_values, off, keys, pir_params);  // warm the cache
    STOPWATCH(t0);
    for (int r = 0; r < online_reps; r++)
      (void)inspiring_online(b_values, off, keys, pir_params);
    STOPWATCH(t1);
    const double per_batch = MS_BETWEEN(t0, t1) / online_reps;
    BENCH_PRINT("online steady-state L=" << g.L << ": " << per_batch
                << " ms per " << n << "->1 batch");
  }

  BENCH_PRINT("default packing gadget: L=" << params::inspiring_pack.ell << " B=" << params::inspiring_pack.log_B
              << " -> " << default_budget << "-bit budget");
  CHECK(baseline_ok, "flat pack (L=8 exact) did not round-trip to m (scale-Δ)");
  CHECK(default_ok, "flat pack at the default (params::inspiring_pack.ell/params::inspiring_pack.log_B) gadget did not round-trip");

  // Partial pack at gamma = n/2 = 1024 (single-generator path), mirroring the
  // full-pack round trip at the default gadget: the first gamma inputs must
  // land at coefficients 0..gamma-1 (block layout) with a positive budget.
  {
    const size_t gamma = 1024;
    InspiringKeys gkeys = gen_inspiring_keys(pir_params, sk, gamma);
    const std::vector<std::vector<uint64_t>> a_part(
        pack_a_inputs.begin(), pack_a_inputs.begin() + gamma);
    const std::vector<uint64_t> b_part(b_values.begin(), b_values.begin() + gamma);
    InspiringTables goff = inspiring_offline(a_part, gkeys, pir_params);
    RlweCt gpacked = inspiring_online(b_part, goff, gkeys, pir_params);
    RlwePt gpt;
    const int gbudget = decrypt_and_budget(gpacked, sk, n, q, p, gpt);
    size_t gmatch = 0;
    for (size_t j = 0; j < gamma; j++)
      if (gpt.data[j] == m[j]) gmatch++;
    BENCH_PRINT("gamma=" << gamma << " partial pack (default gadget): "
                << gmatch << "/" << gamma << " recovered, budget "
                << gbudget << " bits");
    run_case("partial pack gamma=1024 round-trips at the default gadget", [&] {
      CHECK(gmatch == gamma, std::to_string(gamma - gmatch) +
            " coefficient(s) wrong in the gamma=1024 pack");
    });
  }

  // Per-database determinism: the mask halves of the packing keys are derived
  // from a public seed both sides share (seeds::inspiring_key_mask), so two independent
  // keygens must produce BIT-IDENTICAL offline digit tables on the same
  // database input. That reproducibility is what makes the tables
  // per-database and reusable across queries; only the data halves of the
  // keys (the part carrying fresh noise) differ per keygen.
  {
    InspiringKeys ka = gen_inspiring_keys(pir_params, sk, n, params::inspiring_pack.ell, params::inspiring_pack.log_B);
    InspiringKeys kb = gen_inspiring_keys(pir_params, sk, n, params::inspiring_pack.ell, params::inspiring_pack.log_B);
    InspiringTables oa = inspiring_offline(pack_a_inputs, ka, pir_params);
    InspiringTables ob = inspiring_offline(pack_a_inputs, kb, pir_params);
    // Compare every u64 field of the offline state; the u32 limb planes are
    // derived from these tables, so equality here covers them as well.
    const bool det = (oa.a_hat == ob.a_hat) && (oa.bold_t == ob.bold_t) &&
                     (oa.bold_t_bar == ob.bold_t_bar) &&
                     (oa.bold_t_hat == ob.bold_t_hat) &&
                     (oa.tabs32[0] == ob.tabs32[0]) && (oa.tabs32[1] == ob.tabs32[1]);
    CHECK(det, "packing digit tables not reproducible across keygens (seed-derived mask halves broken)");
    BENCH_PRINT("per-DB determinism: two keygens -> identical a_hat + digit tables [OK]");
  }
}
