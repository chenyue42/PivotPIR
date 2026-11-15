#include "lwe.h"
#include "packing_inspiring.h"
#include "rlwe.h"
#include "tests.h"
#include "hexl/hexl.hpp"
#include <cmath>
#include <map>

// ============================================================================
// Parameter sweep for the packing gadget, and the plaintext-width staircase
// it implies.
//
// Packing merges n LWE ciphertexts into one RLWE ciphertext whose coefficient
// i holds message i. Inside the packing, each mask polynomial is cut into ell
// digits of B bits each (the gadget decomposition) and multiplied against a
// packing key. ell and B trade noise against speed: more digits give less noise
// and more work per input.
//
// Stage 1 measures, for a grid of (ell, B) candidates, the real packed noise
// and the keygen / offline / online times. The inputs encrypt zero, so the
// phase of the packed ciphertext (data half minus mask half times the secret
// key) is exactly the packing noise; the largest phase coefficient is the
// measured noise.
//
// Stage 2 turns those measurements into a feasibility table over the
// plaintext-modulus width w. Decryption divides by the scaling factor
// Delta = q/p and succeeds while the noise stays below Delta/2, so wider
// plaintexts leave less noise headroom. A width is feasible at a given ell if
// at least MARGIN bits of headroom remain after packing; the cost of one raw
// data bit is the online packing time divided by the raw bits one slot
// carries.
//
// The CHECKs pin the claims made from this table: width 12 packs with a
// single digit (ell = 1); the minimum feasible ell never decreases as w grows;
// and the cheapest cost per raw bit sits at the largest width that still
// packs with ell = 1. A FAILURE means the measured noise moved enough to break
// one of these claims on this parameter set.
// ============================================================================
void PirTest::test_pack_pl_sweep() {
  print_func_name(__FUNCTION__);

  PirParams pir_params;
  const size_t   n      = params::degree;
  const uint64_t q      = pir_params.get_q();
  const double   sigma  = pir_params.get_noise_std_dev();
  const size_t   q_bits = pir_params.get_ct_mod_width();
  rng::Csprng rng(2024);

  RlweSk sk = gen_secret_key(n, q, rng);
  LweSk  s  = lwe_key_from_sk(sk, n, q);

  // Zero-message LWEs: the packed phase is then exactly the pack noise.
  std::vector<LweCt> lwes(n);
  for (size_t i = 0; i < n; i++) lwe_encrypt(0, s, n, q, /*p=*/2, sigma, rng, lwes[i]);
  // Split each input into the two halves the packing consumes: the mask half
  // (the LWE "a" vector rearranged into a polynomial by lwe_to_trivial_rlwe)
  // and the data half (the single scalar b).
  std::vector<std::vector<uint64_t>> pack_a_inputs(n);
  std::vector<uint64_t> b_values(n);
  for (size_t j = 0; j < n; j++) {
    RlweCt triv = lwe_to_trivial_rlwe(lwes[j], n, q);
    pack_a_inputs[j] = std::move(triv.a);
    b_values[j] = lwes[j].b % q;
  }

  auto phase_max = [&](const RlweCt &ct) {  // max |centered phase coeff|
    std::vector<uint64_t> a_ntt(ct.a.begin(), ct.a.begin() + n);
    poly::ntt_fwd(a_ntt.data(), n, q);
    std::vector<uint64_t> ph(n);
    intel::hexl::EltwiseMultMod(ph.data(), a_ntt.data(), sk.data.data(), n, q, 1);
    poly::ntt_inv(ph.data(), n, q);
    intel::hexl::EltwiseSubMod(ph.data(), ct.b.data(), ph.data(), n, q);
    uint64_t mx = 0;
    for (size_t i = 0; i < n; i++) {
      const uint64_t v = ph[i] > q / 2 ? q - ph[i] : ph[i];
      mx = std::max(mx, v);
    }
    return mx;
  };
  auto ms = [](auto a, auto b) { return static_cast<long>(MS_BETWEEN(a, b)); };

  // ---- Stage 1: measure (noise, time) per gadget length; best B per ell. ----
  // The B candidates bracket, for each ell, the balance point between the two
  // noise sources: the gadget-digit noise (grows with B) and the rounding
  // noise of the dropped low bits (shrinks with B).
  struct Pt { size_t L, B; };
  const std::vector<Pt> candidates = {{1, 27}, {1, 28}, {1, 29},
                                      {2, 19}, {2, 20}, {2, 21},
                                      {3, 14}, {3, 15}, {4, 12}};
  // log2_noise starts at a sentinel larger than any real measurement, so the
  // first candidate at each ell always replaces it.
  struct Meas { double log2_noise = 1e9; long onl_ms = 0; size_t B = 0; };
  std::map<size_t, Meas> best;  // lowest-noise measurement per ell

  BENCH_PRINT("stage 1: measured pack noise (m=0 phase) + time, n=" << n
              << " slots, q=" << q_bits << " bits");
  BENCH_PRINT("  ell  B | max|noise| (log2) | keygen  offline  online (ms)");
  for (const auto &g : candidates) {
    STOPWATCH(t0);
    InspiringKeys keys = gen_inspiring_keys(pir_params, sk, n, g.L, g.B);
    STOPWATCH(t1);
    InspiringTables off = inspiring_offline(pack_a_inputs, keys, pir_params);
    STOPWATCH(t2);
    RlweCt packed = inspiring_online(b_values, off, keys, pir_params);
    STOPWATCH(t3);
    const double measured_log2_noise =
        std::log2(static_cast<double>(phase_max(packed)));
    char line[128];
    std::snprintf(line, sizeof(line), "  %3zu %2zu |       %6.2f      | %5ld  %6ld  %5ld",
                  g.L, g.B, measured_log2_noise, ms(t0, t1), ms(t1, t2), ms(t2, t3));
    BENCH_PRINT(line);
    Meas &m = best[g.L];
    if (measured_log2_noise < m.log2_noise)
      m = {measured_log2_noise, ms(t2, t3), g.B};
  }

  // ---- Stage 2: derive the staircase over p and the cost per raw bit. ----
  // A width-w plaintext modulus in prime form stores w-1 raw data bits per
  // slot (a power-of-two form would store w). The decryption headroom for
  // width w is Delta/2, about 2^(q_bits - w - 1); a width is feasible at a
  // given ell if the measured noise leaves at least MARGIN bits of headroom.
  const int MARGIN = 2;
  constexpr size_t w_min = 8, w_max = 16;  // swept plaintext widths, inclusive
  BENCH_PRINT("\nstage 2: derived staircase (margin " << MARGIN
              << " bits after packing)   [pipeline note: the CMux fold caps w <= ~13;"
              << "]");
  BENCH_PRINT("  p width w | ell_min (B) | budget | raw bits (prime/pow2) | pack online per raw bit, rel");
  double best_cost = 1e18;
  size_t best_w = 0, ell_min_at_12 = 0;
  std::vector<size_t> ell_mins;
  for (size_t w = w_min; w <= w_max; w++) {
    const double delta_half = std::pow(2.0, static_cast<double>(q_bits - w) - 1.0);
    size_t ell_min = 0;         // smallest gadget length ell that still packs at width w
    int budget_bits = 0;     // headroom left at that ell
    for (auto &[L, m] : best) {
      const int b = static_cast<int>(std::floor(std::log2(delta_half) - m.log2_noise));
      if (b >= MARGIN) { ell_min = L; budget_bits = b; break; }  // map is ordered by ell
    }
    ell_mins.push_back(ell_min);
    if (ell_min == 0) {
      char line[80];
      std::snprintf(line, sizeof(line), "  %2zu        |  none feasible at this q", w);
      BENCH_PRINT(line);
      continue;
    }
    if (w == 12) ell_min_at_12 = ell_min;
    // Raw bits per slot follow the active plaintext-modulus form: a prime
    // modulus of width w stores w - 1 raw bits, a power-of-two form stores
    // the full w. The table row still shows both forms side by side.
    const double raw_bits =
        static_cast<double>(w);
    const double cost = static_cast<double>(best[ell_min].onl_ms) / raw_bits;  // per slot-bit
    if (cost < best_cost) { best_cost = cost; best_w = w; }
    char line[160];
    std::snprintf(line, sizeof(line),
                  "  %2zu        |  %zu (2^%zu)    |  %3d   |      %zu / %zu          |  %6.3f",
                  w, ell_min, best[ell_min].B, budget_bits, w - 1, w, cost);
    BENCH_PRINT(line);
  }
  // Guard before indexing with best_w: if no swept width was feasible,
  // best_w is still 0 and best_w - w_min would wrap around.
  CHECK(best_w >= w_min, "no swept plaintext width packs at this q");
  BENCH_PRINT("\ncost-per-raw-bit minimum at width " << best_w
              << " (largest width still packing with ell=" << ell_mins[best_w - w_min] << ")");
  BENCH_PRINT("the InsPIRe operating point (w=16) needs ell=" << ell_mins[w_max - w_min]
              << "; ours (w=12) needs ell=" << ell_min_at_12);

  // ---- The claims, machine-checked. ----
  CHECK(ell_min_at_12 == 1, "adopted width 12 no longer packs at ell=1");
  // Staircase monotone in w: ell_min never decreases as the width grows.
  // An infeasible width (ell_min 0) ranks as infinity, so it only ever appears
  // at the wide end and never makes the check pass vacuously.
  auto ell_min_rank = [](size_t ell) { return ell == 0 ? SIZE_MAX : ell; };
  for (size_t i = 1; i < ell_mins.size(); i++)
    CHECK(ell_min_rank(ell_mins[i]) >= ell_min_rank(ell_mins[i - 1]),
          "ell_min(p) not monotone -- measurement inconsistent");
  // The paper claim: the minimum sits at the LARGEST ell=1-feasible width.
  size_t largest_l1 = 0;
  for (size_t w = w_min; w <= w_max; w++) if (ell_mins[w - w_min] == 1) largest_l1 = w;
  CHECK(best_w == largest_l1,
        "cost-per-raw-bit minimum is not at the largest ell=1-feasible width");
}
