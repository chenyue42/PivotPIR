#include "lwe.h"
#include "packing_pivotpack.h"
#include "packing_inspiring.h"
#include "rlwe.h"
#include "tests.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <cstdlib>
#include <string>

// Second packing generator next to 5: params::pivotpack_gens[1] unless
// PACK_PAIR sets another (see params.h for the choice).
static uint32_t pack_partner() {
  const char *e = std::getenv("PACK_PAIR");
  return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) : params::pivotpack_gens[1];
}

// ============================================================================
// Experiment (2026-10-12): does the CDKS pack with Lee and
// Yoon's halving (MS-PackLWEs, TCHES 2026) run at one gadget digit, and does
// it then beat the InspiRING flat pack?
//
// Every row packs gamma LWE ciphertexts with the flat form and checks that all
// gamma values decrypt. The "paths" column is kept as "-" so the bench's table
// parser reads the same layout. Timings: the flat offline build per database,
// the per-query preparation, and the per-block online cost as the slope of a
// line through runs of 8 and 22 blocks (minimum of `rounds` repetitions).
// ============================================================================
void PirTest::test_packing_halving() {
  print_func_name(__FUNCTION__);

  PirParams pir_params;
  const size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const uint64_t p = pir_params.get_plain_mod();
  const double sigma = pir_params.get_noise_std_dev();
  rng::Csprng rng(2026);
  RlweSk sk = gen_secret_key(n, q, rng);
  LweSk s = lwe_key_from_sk(sk, n, q);
  constexpr size_t bytes_per_coeff = sizeof(uint64_t);
  const int rounds = 3;
  const size_t block_counts[3] = {1, 8, 22};

  auto budget_bits = [&](uint64_t norm) {
    return std::log2(static_cast<double>(q) / (2.0 * static_cast<double>(norm)));
  };
  auto slope = [&](const double t[3]) {
    return (t[2] - t[1]) / static_cast<double>(block_counts[2] - block_counts[1]);
  };

  struct Inputs {
    std::vector<uint64_t> m;
    std::vector<std::vector<uint64_t>> a;
    std::vector<uint64_t> b;
  };
  auto make_inputs = [&](size_t gamma) {
    Inputs in;
    in.m.resize(gamma);
    in.a.resize(gamma);
    in.b.resize(gamma);
    for (size_t j = 0; j < gamma; ++j) {
      in.m[j] = (j * 7 + 1) % p;
      LweCt lwe;
      lwe_encrypt(in.m[j], s, n, q, p, sigma, rng, lwe);
      RlweCt triv = lwe_to_trivial_rlwe(lwe, n, q);
      in.a[j] = std::move(triv.a);
      in.b[j] = lwe.b % q;
    }
    return in;
  };

  BENCH_PRINT("q=" << q << " (" << std::log2(static_cast<double>(q))
              << " bits)  p=" << p << "  n=" << n);
  BENCH_PRINT("  gamma  method                 keys keyKB | KS/blk | paths | match       budget | build ms  prep ms  online ms/blk | online MB  +u64 MB");
  BENCH_PRINT("  ----------------------------------------------------------------------------------------------------------------------------------");

  for (size_t gamma : {size_t{2048}, size_t{1024}}) {
    const Inputs in = make_inputs(gamma);
    const size_t stride = n / gamma;
    char line[320];

    // ---- InspiRING flat pack: the default gadget (params::inspiring_pack.ell, 2^params::inspiring_pack.log_B) and (2, 2^19) ----
    for (const auto &ip : std::vector<std::pair<size_t, size_t>>{{params::inspiring_pack.ell, params::inspiring_pack.log_B}, {2, 19}}) {
      InspiringKeys keys0 = gen_inspiring_keys(pir_params, sk, gamma, ip.first, ip.second);
      double build = 1e30;
      InspiringTables off;
      for (int r = 0; r < rounds; ++r) {
        STOPWATCH(u0);
        off = inspiring_offline(in.a, keys0, pir_params);
        build = std::min(build, MS_BETWEEN(u0, std::chrono::steady_clock::now()));
      }
      double best[3] = {1e30, 1e30, 1e30};
      RlweCt packed;
      for (int r = 0; r < rounds; ++r)
        for (size_t bi = 0; bi < 3; ++bi) {
          InspiringKeys keys = gen_inspiring_keys(pir_params, sk, gamma, ip.first, ip.second);
          STOPWATCH(t0);
          for (size_t b = 0; b < block_counts[bi]; ++b)
            packed = inspiring_online(in.b, off, keys, pir_params);
          best[bi] = std::min(best[bi], MS_BETWEEN(t0, std::chrono::steady_clock::now()));
        }
      const double per_block = slope(best);
      const double prep = best[1] - per_block * static_cast<double>(block_counts[1]);
      RlwePt pt;
      uint64_t norm = 0;
      decrypt_and_budget(packed, sk, n, q, p, pt, &norm, gamma, 1);
      size_t match = 0;
      for (size_t i = 0; i < gamma; ++i) match += (pt.data[i] == in.m[i]);
      size_t words = n + off.bold_t_hat.size();
      for (const auto &t : off.bold_t) words += t.size();
      for (const auto &t : off.bold_t_bar) words += t.size();
      size_t bytes = words * bytes_per_coeff;
      size_t bytes_online = n * bytes_per_coeff;  // a_hat + the limb planes the online pass reads
      for (const auto &t : off.tabs32) { bytes += t.size() * sizeof(uint32_t); bytes_online += t.size() * sizeof(uint32_t); }
      const size_t nkeys = (gamma == n) ? 2 : 1;
      std::snprintf(line, sizeof(line),
                    "  %5zu  %-22s %4zu %5zu | %6zu | %5s | %4zu/%-4zu %6.1f bits | %8.0f %8.1f %14.2f | %9.1f %9.1f",
                    gamma, ("inspiring l" + std::to_string(ip.first)).c_str(), nkeys,
                    nkeys * ip.first * n * bytes_per_coeff / 1024, gamma - 1, "-",
                    match, gamma, budget_bits(norm), build, prep, per_block,
                    static_cast<double>(bytes_online) / (1024.0 * 1024.0),
                    static_cast<double>(bytes) / (1024.0 * 1024.0));
      BENCH_PRINT(line);
      CHECK(match == gamma, "inspiring failed");
    }

    // ---- CDKS variants --------------------------------------------------------
    struct Variant {
      std::string name;
      std::vector<uint32_t> gens;  // empty: one direct key per level
      size_t ell, logB;
      bool halving;
    };
    const std::vector<Variant> variants = {
        {"cdks direct l2", {}, 2, 19, false},
        {"cdks direct l1", {}, 1, 29, false},
        {"cdks direct l2 +halv", {}, 2, 19, true},
        {"cdks direct l1 +halv", {}, 1, 29, true},
        {"cdks {5," + std::to_string(pack_partner()) + "} l2", {5u, pack_partner()}, 2, 19, false},
        {"cdks {5," + std::to_string(pack_partner()) + "} l1", {5u, pack_partner()}, 1, 29, false},
        {"cdks {5," + std::to_string(pack_partner()) + "} l2 +halv", {5u, pack_partner()}, 2, 19, true},
        {"cdks {5," + std::to_string(pack_partner()) + "} l1 +halv", {5u, pack_partner()}, 1, 29, true},
        {"cdks {5,2n-1} l1 +halv", {5u, static_cast<uint32_t>(2 * n - 1)}, 1, 29, true},
    };

    for (const auto &v : variants) {
      bvks::KeySwitchKeySet keys;
      if (v.gens.empty()) {
        keys = gen_pivotpack_keys(pir_params, sk, rng, v.ell, v.logB);
      } else {
        keys = gen_pivotpack_keys(pir_params, sk, v.gens, rng, v.ell, v.logB);
      }
      const size_t ks_per_block =
          v.gens.empty() ? gamma - 1 : pivotpack_key_switches(v.gens, gamma, n);

      double build = 1e30;
      PivotPackTables foff;
      for (int r = 0; r < rounds; ++r) {
        STOPWATCH(f0);
        foff = pivotpack_offline(in.a, keys, gamma, pir_params, v.halving);
        build = std::min(build, MS_BETWEEN(f0, std::chrono::steady_clock::now()));
      }
      double best[3] = {1e30, 1e30, 1e30};
      RlweCt flat;
      for (int r = 0; r < rounds; ++r)
        for (size_t bi = 0; bi < 3; ++bi) {
          PivotPackQueryBuffer buf;
          STOPWATCH(t0);
          for (size_t b = 0; b < block_counts[bi]; ++b)
            flat = pivotpack_online(in.b, foff, keys, buf, pir_params);
          best[bi] = std::min(best[bi], MS_BETWEEN(t0, std::chrono::steady_clock::now()));
        }
      double prep = 1e30;
      for (int r = 0; r < rounds; ++r) {
        PivotPackQueryBuffer buf;
        STOPWATCH(w0);
        pivotpack_prepare_query(foff, keys, buf, pir_params);
        prep = std::min(prep, MS_BETWEEN(w0, std::chrono::steady_clock::now()));
      }
      const double per_block = slope(best);

      RlwePt pt;
      uint64_t norm = 0;
      decrypt_and_budget(flat, sk, n, q, p, pt, &norm, gamma, stride);
      size_t match = 0;
      for (size_t i = 0; i < gamma; ++i) match += (pt.data[i * stride] == in.m[i]);
      // What the online pass reads (a_hat + limb planes), and that plus the
      // 64-bit copy of the rows an updatable database keeps.
      const double mb =
          static_cast<double>(n * bytes_per_coeff + foff.rows32[0].size() * sizeof(uint32_t) * 2) /
          (1024.0 * 1024.0);
      const double mb_all =
          mb + static_cast<double>(foff.rows32[0].size() * sizeof(uint64_t)) / (1024.0 * 1024.0);
      const size_t nkeys = keys.keys.size();
      std::snprintf(line, sizeof(line),
                    "  %5zu  %-22s %4zu %5zu | %6zu | %5s | %4zu/%-4zu %6.1f bits | %8.0f %8.1f %14.2f | %9.1f %9.1f",
                    gamma, v.name.c_str(), nkeys,
                    nkeys * v.ell * n * bytes_per_coeff / 1024, ks_per_block,
                    "-", match, gamma, budget_bits(norm), build,
                    prep, per_block, mb, mb_all);
      BENCH_PRINT(line);
      // At one digit without halving the tree has no noise budget left
      // (about 0.1 bit); those rows show it and are not expected to decrypt.
      const bool expect_decrypt = v.halving || v.ell > 1;
      if (expect_decrypt) CHECK(match == gamma, v.name + ": packed slots decrypt wrong");
    }
  }

  // ---- One-entry updates of the flat pack, halving on ----------------------
  // 16 single-leaf updates with fresh mask inputs, then a full rebuild with the changed inputs must equal the
  // incrementally updated rows, limb planes and packed mask word for word.
  BENCH_PRINT("");
  BENCH_PRINT("One-entry updates of the flat pack (ell=1/B=2^29)");
  BENCH_PRINT("  gamma  keys                 halving | rows  planes  a_hat | ms/update  (batched)");
  BENCH_PRINT("  -----------------------------------------------------------------------------");
  for (size_t gamma : {size_t{1024}, size_t{2048}})
  for (int halv = 0; halv <= 1; ++halv)
    for (int chained = 0; chained <= 1; ++chained) {
      Inputs in = make_inputs(gamma);
      bvks::KeySwitchKeySet ukeys =
          chained ? gen_pivotpack_keys(pir_params, sk, std::vector<uint32_t>{5u, pack_partner()}, rng, 1, 29)
                  : gen_pivotpack_keys(pir_params, sk, rng, 1, 29);
      PivotPackUpdateState upd;
      PivotPackTables off =
          pivotpack_offline(in.a, ukeys, gamma, pir_params, halv != 0, &upd);
      constexpr size_t num_updates = 16;
      STOPWATCH(u0);
      for (size_t t = 0; t < num_updates; ++t) {
        const size_t leaf = rng() % gamma;
        for (size_t i = 0; i < n; ++i) in.a[leaf][i] = rng() % q;
        pivotpack_update_leaf(off, upd, leaf, in.a[leaf], ukeys, pir_params);
      }
      const double ms_upd = MS_BETWEEN(u0, std::chrono::steady_clock::now()) / num_updates;
      STOPWATCH(b0);
      for (size_t t = 0; t < num_updates; ++t) {
        const size_t leaf = rng() % gamma;
        for (size_t i = 0; i < n; ++i) in.a[leaf][i] = rng() % q;
        pivotpack_update_leaf(off, upd, leaf, in.a[leaf], ukeys, pir_params, false);
      }
      pivotpack_refresh_planes(off, upd, pir_params);
      const double ms_batch = MS_BETWEEN(b0, std::chrono::steady_clock::now()) / num_updates;
      PivotPackUpdateState ref_upd;
      PivotPackTables ref = pivotpack_offline(in.a, ukeys, gamma, pir_params, halv != 0, &ref_upd);
      const bool rows_eq = upd.rows == ref_upd.rows;
      const bool planes_eq = off.rows32[0] == ref.rows32[0] && off.rows32[1] == ref.rows32[1];
      const bool ahat_eq = off.a_hat == ref.a_hat;
      char uline[256];
      std::snprintf(uline, sizeof(uline), "  %5zu  %-20s %7s | %4s  %6s  %5s | %9.2f  (%6.2f)",
                    gamma, chained ? ("chained {5," + std::to_string(pack_partner()) + "}").c_str() : "direct keys", halv ? "on" : "off",
                    rows_eq ? "yes" : "NO", planes_eq ? "yes" : "NO",
                    ahat_eq ? "yes" : "NO", ms_upd, ms_batch);
      BENCH_PRINT(uline);
      CHECK(rows_eq && planes_eq && ahat_eq, "incremental update differs from rebuild");
    }
}
