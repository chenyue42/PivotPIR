#include "arith.h"
#include "bv_keyswitch.h"
#include "compress_expand.h"
#include "rlwe.h"
#include "tests.h"

// ============================================================================
// Expansion time against the generator count, one root, several tree heights.
//
// One compressed root is expanded through a full tree of height h with the
// best G-generator set (found by tools/mhks_gens.py; the sets below are its
// output at n = 2048 and must be regenerated if the search or the relaxation
// changes). Per (h, G) the row prints the predicted key-switch count
// (sum over levels of chain length times node count) and the measured b-side
// expansion time, so one log carries both panels of the paper's figure:
// predicted counts on the left, measured times on the right.
//
// Protocol: the a-side cache is built once per key set (per-database work);
// the timed section is the per-query b-side pass, repeated until at least
// 200 ms have elapsed and averaged. The root packs 2^h distinct constants
// scaled by 2^{-h} (the Compress convention); at h = 5 every leaf of every
// key set is decrypted and must return its constant (the expansion returns
// the constants in bit-reversed order), which gates all G sets on one height
// while the deeper heights are timed only.
// ============================================================================
void PirTest::test_expand_g_sweep() {
  print_func_name(__FUNCTION__);
  PirParams pir_params;
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const uint64_t p = pir_params.get_plain_mod();
  const double sigma = pir_params.get_noise_std_dev();
  rng::Csprng rng(2024);
  RlweSk sk = gen_secret_key(n, q, rng);

  // Best generating sets per (height, G) from tools/mhks_gens.py, with the
  // predicted whole-tree key-switch count.
  struct Row { size_t h, G; std::vector<uint32_t> gens; size_t switches; };
  const std::vector<Row> rows = {
      {5, 1, {129u}, 80},
      {5, 2, {257u, 897u}, 43},
      {5, 3, {513u, 257u, 897u}, 35},
      {5, 4, {1025u, 513u, 257u, 129u}, 32},
      {5, 5, {2049u, 1025u, 513u, 257u, 129u}, 31},
      {6, 1, {65u}, 192},
      {6, 2, {129u, 449u}, 92},
      {6, 3, {513u, 129u, 961u}, 75},
      {6, 4, {513u, 257u, 129u, 961u}, 67},
      {6, 5, {1025u, 513u, 257u, 129u, 65u}, 64},
      {6, 6, {2049u, 1025u, 513u, 257u, 129u, 65u}, 63},
      {7, 1, {33u}, 448},
      {7, 2, {65u, 225u}, 195},
      {7, 3, {257u, 65u, 481u}, 155},
      {7, 4, {513u, 129u, 65u, 481u}, 139},
      {7, 5, {513u, 257u, 129u, 65u, 481u}, 131},
      {7, 6, {1025u, 513u, 257u, 129u, 65u, 33u}, 128},
      {7, 7, {2049u, 1025u, 513u, 257u, 129u, 65u, 33u}, 127},
      {8, 1, {17u}, 1024},
      {8, 2, {33u, 1265u}, 403},
      {8, 3, {129u, 33u, 881u}, 316},
      {8, 4, {257u, 65u, 33u, 881u}, 284},
      {8, 5, {513u, 129u, 65u, 33u, 17u}, 268},
      {8, 6, {1025u, 257u, 129u, 65u, 33u, 17u}, 260},
      {8, 7, {1025u, 513u, 257u, 129u, 65u, 33u, 17u}, 256},
      {9, 1, {9u}, 2304},
      {9, 2, {33u, 25u}, 828},
      {9, 3, {65u, 17u, 89u}, 643},
      {9, 4, {129u, 33u, 17u, 281u}, 576},
      {9, 5, {257u, 65u, 33u, 17u, 57u}, 540},
      {9, 6, {513u, 129u, 65u, 33u, 17u, 9u}, 524},
      {9, 7, {1025u, 257u, 129u, 65u, 33u, 17u, 9u}, 516},
  };

  // One compressed root per height: constants c_j = (j*7 + 1) mod p in the
  // low 2^h coefficients, scaled by Delta * 2^{-h} (Compress divides by 2^h;
  // every expansion level doubles, so the leaves return to scale Delta).
  auto make_root = [&](size_t h) {
    const uint64_t delta = q / p;
    const uint64_t inv2h = arith::invmod(uint64_t{1} << h, q);
    RlweCt root;
    encrypt_zero(sk, n, q, sigma, rng, rng, root, /*ntt_form=*/false);
    for (size_t j = 0; j < (size_t{1} << h); ++j) {
      const uint64_t c = (j * 7 + 1) % p;
      const uint64_t f = arith::mulmod(arith::mulmod(c, delta, q), inv2h, q);
      root.b[j] = (root.b[j] + f) % q;
    }
    return root;
  };
  auto bitrev = [&](size_t x, size_t bits) {
    size_t r = 0;
    for (size_t b = 0; b < bits; ++b)
      if (x & (size_t{1} << b)) r |= size_t{1} << (bits - 1 - b);
    return r;
  };

  BENCH_PRINT("one-root expansion, full tree, n=" << n << "  key_switch.ell="
              << params::key_switch.ell << " key_switch.log_B=2^" << params::key_switch.log_B);
  BENCH_PRINT("      h   G | switches | b-side ms | leaves");
  BENCH_PRINT("  ------------------------------------------");
  for (const auto &row : rows) {
    const size_t leaves = size_t{1} << row.h;
    std::vector<RlweCt> roots{make_root(row.h)};
    bvks::KeySwitchKeySet keys =
        bvks::gen_expand_keys(pir_params, sk, row.gens, row.h, rng);
    ExpandASideCache cache =
        expand_a_side(roots, keys, pir_params, row.h, leaves);

    // Timed per-query pass: repeat until 200 ms, report the average.
    std::vector<RlweCt> out;
    size_t reps = 0;
    STOPWATCH(t0);
    double elapsed = 0.0;
    do {
      out = expand_b_side(roots, cache, keys, pir_params);
      ++reps;
      elapsed = ELAPSED_MS(t0);
    } while (elapsed < 200.0);
    const double ms = elapsed / static_cast<double>(reps);

    char line[128];
    std::snprintf(line, sizeof(line), "  ###GS %2zu  %2zu | %8zu | %9.2f | %6zu",
                  row.h, row.G, row.switches, ms, out.size());
    BENCH_PRINT(line);

    // Decode gate on the shallowest height, every G set: each leaf holds its
    // constant (bit-reversed order), all other coefficients cancel.
    if (row.h == 5) {
      CHECK(out.size() == leaves, "wrong leaf count at h=5");
      size_t match_nat = 0, match_rev = 0;
      for (size_t j = 0; j < leaves; ++j) {
        RlwePt pt;
        decrypt_and_budget(out[j], sk, n, q, p, pt);
        const uint64_t nat = (j * 7 + 1) % p;
        const uint64_t rev = (bitrev(j, row.h) * 7 + 1) % p;
        if (pt.data[0] == nat) ++match_nat;
        if (pt.data[0] == rev) ++match_rev;
      }
      CHECK(match_nat == leaves || match_rev == leaves,
            "expansion at h=5 G=" + std::to_string(row.G) +
                " does not return the packed constants");
    }
  }
}
