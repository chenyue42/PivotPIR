#include "first_dim.h"
#include "lwe.h"
#include "packing_pivotpack.h"
#include "rlwe.h"
#include "tests.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// ============================================================================
// pivotpir-bench: database updates under PivotPIR's adopted pipeline
// (LWE first dimension + PivotPack = CDKS + halving + MHKS {5, partner},
// one digit, B = 2^29, full blocks gamma = n).
//
// The server's data-dependent state has three parts: the squished scan layout,
// the hint H = D * A (one row per database row) and PivotPack's flat tables
// (one set per block of n rows). A change of entry (r, k) changes word(s) of
// row r in the scan layout, row r of the hint by delta * A[k], and leaf r % n
// of block r / n in the packing tree.
//
// A record is what one query returns: column c of block b, i.e. one entry in
// each of the 2048 rows of the block. For each scenario the bench applies the
// changes in place with the cheapest exact path:
//   scan layout : re-squish every touched row;
//   hint        : per touched row, O(n) deltas per changed entry, or a fresh
//                 row of the hint when that is cheaper (threshold calibrated);
//   packing     : per touched block, one root-path update per changed leaf,
//                 or a full rebuild of the block when that is cheaper.
// After every scenario the first and the last touched block are checked
// bit-exactly against a full rebuild.
//
// Scenarios: "e" one random entry; "r" one random record; "b<k>" k random
// whole blocks rewritten; "ball" every block. The reference "full rebuild" is
// the second of two consecutive full builds (the first pays for fresh memory).
//
// Env knob: UPDATE_SCEN (comma list; default "e,r,b1,b2,b4,b8,b16,ball").
// ============================================================================

static uint32_t tpu_pack_partner() {
  const char *e = std::getenv("PACK_PAIR");
  return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) : params::pivotpack_gens[1];
}

void PirTest::test_pivotpack_update_bench() {
  print_func_name(__FUNCTION__);
  PirParams pir_params;
  rng::Csprng sk_rng = rng::Csprng::from_os();
  const RlweSk client_sk = gen_secret_key(params::degree, pir_params.get_q(), sk_rng);
  const size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const uint64_t p = pir_params.get_plain_mod();
  rng::Csprng rng(2024);
  std::mt19937_64 urng(7);
  const auto &crt = pir_params.get_composite_rns();
  const uint64_t q1 = crt.q1, q2 = crt.q2, q1inv = crt.q1_inv_mod_q2;
  const uint64_t off = pir_params.get_plain_offset();
  const size_t gamma = n;
  auto ms = [](auto a, auto b) { return MS_BETWEEN(a, b); };

  // ---- database shape: same rule as lwe_bench
  const size_t raw_bits = params::plain_width;
  const size_t want_entries = db_size_mb * (size_t{1} << 20) * 8 / raw_bits;
  size_t M = fst_dim;
  while (M > n && want_entries / M < n) M /= 2;
  const size_t rows = ((want_entries + M * n - 1) / M / n) * n;
  const size_t entries = rows * M;
  const size_t n_blocks = rows / gamma;
  const size_t W = squished_width(M);
  BENCH_PRINT("pivotpack update bench: DB " << rows << " x " << M << " ("
              << entries << " entries, " << n_blocks << " blocks)");

  std::vector<uint16_t> db(entries);
  {
    std::uniform_int_distribution<uint64_t> dd(0, p - 1);
    for (auto &x : db) x = static_cast<uint16_t>(dd(rng));
  }

  // ---- keys (public a-halves only matter offline; the b-halves are the
  // client's, regenerated per query, and never enter the tables)
  const RlweSk &sk = client_sk;
  const std::vector<uint32_t> gens{5u, tpu_pack_partner()};
  const bvks::KeySwitchKeySet keys = gen_pivotpack_keys(pir_params, sk, gens, rng, 1, 29);

  auto leaf_input = [&](const std::vector<uint64_t> &hrow) {
    LweCt lwe;
    lwe.a = hrow;
    lwe.b = 0;
    return lwe_to_trivial_rlwe(lwe, n, q).a;
  };

  // ---- full offline build (the reference cost of "rebuild everything"). It runs
  // twice. The first pass touches fresh memory and is slower, so the second is the
  // reference.
  std::vector<uint64_t> squished;
  decltype(fst_dim_hint(pir_params, db.data(), rows, M)) hint;
  std::vector<PivotPackTables> tabs(n_blocks);
  std::vector<PivotPackUpdateState> upds(n_blocks);
  std::vector<std::vector<uint64_t>> leafbuf(gamma);
  double full_squish = 0, full_hint = 0, full_pack = 0, full_total = 0, cold_total = 0;
  for (int pass = 0; pass < 2; pass++) {
    STOPWATCH(f0);
    squished = squish_db(db.data(), rows, M);
    STOPWATCH(f1);
    hint = fst_dim_hint(pir_params, db.data(), rows, M);
    STOPWATCH(f2);
    for (size_t blk = 0; blk < n_blocks; blk++) {
      for (size_t j = 0; j < gamma; j++) leafbuf[j] = leaf_input(hint[blk * gamma + j]);
      upds[blk] = PivotPackUpdateState{};
      tabs[blk] = pivotpack_offline(leafbuf, keys, gamma, pir_params, true, &upds[blk]);
    }
    STOPWATCH(f3);
    full_squish = ms(f0, f1);
    full_hint = ms(f1, f2);
    full_pack = ms(f2, f3);
    full_total = ms(f0, f3);
    if (pass == 0) cold_total = full_total;
    BENCH_PRINT("full build (" << (pass == 0 ? "first" : "second, reference") << "): squish "
                << full_squish << " ms, hint " << full_hint << " ms, pack " << full_pack
                << " ms (" << full_pack / n_blocks << " ms/block), total " << full_total << " ms");
  }

  // ---- calibration: one-row hint, one-entry hint delta, one-leaf pack update
  double row_hint_ms, entry_hint_ms, leaf_ms, block_ms = full_pack / n_blocks;
  {
    STOPWATCH(c0);
    auto one = fst_dim_hint(pir_params, db.data(), 1, M);
    STOPWATCH(c1);
    row_hint_ms = ms(c0, c1);
    CHECK(one[0] == hint[0], "one-row hint != full hint row 0");
    std::vector<uint64_t> tmp = hint[0];
    STOPWATCH(c2);
    for (size_t t = 0; t < 64; t++)
      fst_dim_hint_update_entry(pir_params, tmp.data(), (t * 977) % M, 0);
    STOPWATCH(c3);
    entry_hint_ms = ms(c2, c3) / 64;
    STOPWATCH(c4);
    for (size_t t = 0; t < 8; t++)
      pivotpack_update_leaf(tabs[0], upds[0], t, leaf_input(hint[t]), keys, pir_params, false);
    pivotpack_refresh_planes(tabs[0], upds[0], pir_params);
    STOPWATCH(c5);
    leaf_ms = ms(c4, c5) / 8;
  }
  BENCH_PRINT("calibration: hint row " << row_hint_ms << " ms, hint entry delta "
              << entry_hint_ms << " ms, pack leaf " << leaf_ms << " ms, pack block "
              << block_ms << " ms");

  // ---- scenarios
  std::string fr = std::getenv("UPDATE_SCEN") ? std::getenv("UPDATE_SCEN")
                                              : "e,r,b1,b2,b4,b8,b16,ball";
  std::vector<std::string> scen;
  {
    std::stringstream ss(fr);
    std::string tok;
    while (std::getline(ss, tok, ',')) scen.push_back(tok);
  }
  std::uniform_int_distribution<uint64_t> dval(0, p - 1);
  for (const auto &sc : scen) {
    // The changed entries are drawn row by row outside the timed regions.
    const bool single = (sc == "e");
    const bool record = (sc == "r");
    const bool blocks_sc = (sc[0] == 'b');
    size_t k_blocks = 0;
    if (blocks_sc)
      k_blocks = (sc == "ball") ? n_blocks : std::min(n_blocks, static_cast<size_t>(std::stoul(sc.substr(1))));
    CHECK(single || record || blocks_sc, "unknown scenario " + sc);
    const size_t one_r = urng() % rows, one_k = urng() % M;
    const size_t rec_blk = urng() % n_blocks, rec_col = urng() % M;
    std::vector<uint8_t> chosen(n_blocks, 0);
    if (blocks_sc) {
      std::vector<size_t> perm(n_blocks);
      for (size_t i = 0; i < n_blocks; i++) perm[i] = i;
      std::shuffle(perm.begin(), perm.end(), urng);
      for (size_t i = 0; i < k_blocks; i++) chosen[perm[i]] = 1;
    }
    const size_t hint_thresh =
        static_cast<size_t>(std::max(1.0, (full_hint / rows) / std::max(entry_hint_ms, 1e-6)));
    const size_t pack_thresh =
        static_cast<size_t>(std::max(1.0, block_ms / std::max(leaf_ms, 1e-6)));
    size_t n_changed = 0, rows_touched = 0, blocks_touched = 0, blocks_rebuilt = 0;
    std::vector<size_t> leaves_per_block(n_blocks, 0);
    std::vector<uint8_t> touched(rows, 0), recompute(rows, 0);
    std::vector<uint32_t> cols;
    std::vector<uint16_t> vals;
    double t_sq = 0, t_h = 0, t_p = 0;
    for (size_t r = 0; r < rows; r++) {
      cols.clear();
      vals.clear();
      if (single) {
        if (r == one_r) cols.push_back(static_cast<uint32_t>(one_k));
      } else if (record) {
        if (r / gamma == rec_blk) cols.push_back(static_cast<uint32_t>(rec_col));
      } else if (chosen[r / gamma]) {
        for (size_t k = 0; k < M; k++) cols.push_back(static_cast<uint32_t>(k));
      }
      if (cols.empty()) continue;
      for (size_t i = 0; i < cols.size(); i++) vals.push_back(static_cast<uint16_t>(dval(urng)));
      n_changed += cols.size();
      rows_touched++;
      touched[r] = 1;
      leaves_per_block[r / gamma]++;
      const bool rec = cols.size() > hint_thresh;
      recompute[r] = rec;
      // timed: write the data, re-squish the row, patch its hint row
      STOPWATCH(a0);
      uint16_t *drow = db.data() + r * M;
      if (rec) {
        for (size_t i = 0; i < cols.size(); i++) drow[cols[i]] = vals[i];
      } else {
        for (size_t i = 0; i < cols.size(); i++) {
          const uint64_t delta = (static_cast<uint64_t>(vals[i]) + q - drow[cols[i]]) % q;
          drow[cols[i]] = vals[i];
          fst_dim_hint_update_entry(pir_params, hint[r].data(), cols[i], delta);
        }
      }
      STOPWATCH(a1);
      const auto sq = squish_db(drow, 1, M);
      std::copy(sq.begin(), sq.end(), squished.begin() + r * W);
      STOPWATCH(a2);
      t_h += ms(a0, a1);
      t_sq += ms(a1, a2);
    }
    // timed: hint rows that are cheaper to recompute than to patch
    size_t rows_recomputed = 0;
    for (size_t r = 0; r < rows; r++) rows_recomputed += recompute[r];
    STOPWATCH(h0);
    if (rows_recomputed == rows) {
      hint = fst_dim_hint(pir_params, db.data(), rows, M);
    } else {
      // contiguous runs of rows share one call (the seed blocks are sampled
      // once per call, so batching rows is cheaper than one call per row)
      for (size_t r = 0; r < rows;) {
        if (!recompute[r]) { r++; continue; }
        size_t e = r;
        while (e < rows && recompute[e]) e++;
        auto part = fst_dim_hint(pir_params, db.data() + r * M, e - r, M);
        for (size_t i = r; i < e; i++) hint[i] = std::move(part[i - r]);
        r = e;
      }
    }
    STOPWATCH(h1);
    t_h += ms(h0, h1);
    // timed: packing tables
    STOPWATCH(p0);
    for (size_t blk = 0; blk < n_blocks; blk++) {
      const size_t k = leaves_per_block[blk];
      if (k == 0) continue;
      blocks_touched++;
      if (k > pack_thresh) {
        for (size_t j = 0; j < gamma; j++) leafbuf[j] = leaf_input(hint[blk * gamma + j]);
        upds[blk] = PivotPackUpdateState{};
        tabs[blk] = pivotpack_offline(leafbuf, keys, gamma, pir_params, true, &upds[blk]);
        blocks_rebuilt++;
      } else {
        for (size_t j = 0; j < gamma; j++) {
          const size_t r = blk * gamma + j;
          if (!touched[r]) continue;
          pivotpack_update_leaf(tabs[blk], upds[blk], j, leaf_input(hint[r]), keys,
                                pir_params, false);
        }
        pivotpack_refresh_planes(tabs[blk], upds[blk], pir_params);
      }
    }
    STOPWATCH(p1);
    t_p = ms(p0, p1);
    const double t_all = t_sq + t_h + t_p;

    {  // gate: the first and the last touched block equal a fresh build
      std::vector<size_t> to_check;
      for (size_t blk = 0; blk < n_blocks; blk++)
        if (leaves_per_block[blk] > 0) {
          if (to_check.empty()) to_check.push_back(blk);
          else to_check.assign({to_check[0], blk});
        }
      for (const size_t blk : to_check) {
        auto ref_hint = fst_dim_hint(pir_params, db.data() + blk * gamma * M, gamma, M);
        for (size_t j = 0; j < gamma; j++)
          CHECK(ref_hint[j] == hint[blk * gamma + j], "updated hint row != rebuild");
        std::vector<std::vector<uint64_t>> lb(gamma);
        for (size_t j = 0; j < gamma; j++) lb[j] = leaf_input(ref_hint[j]);
        auto ref = pivotpack_offline(lb, keys, gamma, pir_params, true);
        CHECK(ref.a_hat == tabs[blk].a_hat &&
                  ref.rows32[0] == tabs[blk].rows32[0] && ref.rows32[1] == tabs[blk].rows32[1],
              "updated packing tables != rebuild");
      }
      CHECK(squish_db(db.data(), rows, M) == squished, "scan layout != rebuild");
      BENCH_PRINT("scenario " << sc << ": update == full rebuild (bit-exact) [OK]");
    }
    BENCH_PRINT("scenario " << sc << ": " << n_changed << " entries, " << rows_touched
                << " rows (" << rows_recomputed << " hint rows recomputed), "
                << blocks_touched << " blocks (" << blocks_rebuilt << " rebuilt): squish "
                << t_sq << " ms, hint " << t_h << " ms, pack " << t_p << " ms, total "
                << t_all << " ms");
    std::printf("BENCH-JSON {\"bench\":\"pivotpack_update\",\"scenario\":\"%s\",\"M\":%zu,"
                "\"rows\":%zu,\"blocks\":%zu,\"entries\":%zu,\"changed\":%zu,"
                "\"rows_touched\":%zu,\"rows_recomputed\":%zu,\"blocks_touched\":%zu,"
                "\"blocks_rebuilt\":%zu,\"squish_ms\":%.3f,\"hint_ms\":%.3f,\"pack_ms\":%.3f,"
                "\"total_ms\":%.3f,\"full_rebuild_ms\":%.1f,\"full_hint_ms\":%.1f,"
                "\"full_pack_ms\":%.1f,\"full_cold_ms\":%.1f}\n",
                sc.c_str(), M, rows, n_blocks, entries, n_changed, rows_touched,
                rows_recomputed, blocks_touched, blocks_rebuilt, t_sq, t_h, t_p, t_all,
                full_total, full_hint, full_pack, cold_total);
    std::fflush(stdout);
  }
}
