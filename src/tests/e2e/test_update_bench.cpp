#include "first_dim.h"
#include "lwe.h"
#include "packing_inspiring.h"
#include "rlwe.h"
#include "tests.h"
#include <cmath>
#include <cstdio>

// ============================================================================
// Benchmark of database updates: how much of the offline (per-database)
// precompute must be redone when database entries change, for both
// constructions. Everything measured in this test is offline work; no client
// query runs here.
//
// Background: PivotPIR's per-database precompute has three data-dependent
// parts.
//   - The "hint": the database matrix times the public first-dimension
//     matrix, whose columns are derived from a public seed both sides share.
//     Each database row owns one hint row, and changing one entry changes
//     one hint row by a known additive delta.
//   - The "squished" scan layout: five 12-bit plaintext values packed into
//     each 64-bit machine word; the online scan reads this instead of the
//     raw entries.
//   - The packing tables, built per block of gamma database rows: an
//     aggregation state (a linear combination of the block's hint rows,
//     kept in memory precisely so it can be patched in place) and the digit
//     tables derived from it by a nonlinear conversion step. The conversion
//     must be rerun for any block whose aggregation state changed.
//
// Measurements: the full offline build; a single-entry update
// (patch one squished word, one hint row, one block's aggregation state,
// then rerun that one block's conversion); a batched update of 16 entries in
// distinct rows of one block; a full-block update (one entry in every row of
// one block); and a sweep of the per-block build/update cost over the block
// size gamma.
//
// Every update path is gated bit-exactly: the incrementally updated hint row
// and digit tables must equal a full rebuild. A failure means the
// incremental update formulas drift from the full recomputation, which
// would silently corrupt every later query against the updated entries.
// ============================================================================
void PirTest::test_update_bench() {
  print_func_name(__FUNCTION__);

  PirParams pir_params;
  const size_t   n     = params::degree;
  const uint64_t q     = pir_params.get_q();
  const uint64_t p     = pir_params.get_plain_mod();
  rng::Csprng rng(2024);
  // The composite modulus q = q1*q2 is split into its two prime factors so
  // the hint accumulation runs in ordinary 64-bit integers, recombined once
  // per output coefficient.
  const auto &crt = pir_params.get_composite_rns();
  const uint64_t q1 = crt.q1, q2 = crt.q2, q1inv = crt.q1_inv_mod_q2;
  // gamma = database rows per packed block; this test uses full blocks.
  const size_t gamma = n;
  // Batched-update size, shared by the same-block batch and the gamma sweep.
  const size_t kbatch = 16;

  // Database shape from the target raw size: --db_size_mb counts the user's
  // own bytes at raw_bits per entry. Rows are rounded UP to whole
  // gamma-blocks, so the actual raw size is at least the requested target.
  const size_t raw_bits = params::plain_width;
  const size_t want_entries = db_size_mb * (size_t{1} << 20) * 8 / raw_bits;
  size_t M = fst_dim;  // clamp: at least one gamma block of rows must exist
  while (M > n && want_entries / M < gamma) M /= 2;
  if (M != fst_dim)
    BENCH_PRINT("note: fst_dim " << fst_dim << " clamped to " << M
                << " so the DB fills one gamma block");
  const size_t rows = ((want_entries + M * gamma - 1) / M / gamma) * gamma;
  CHECK(rows >= gamma, "DB too small for one gamma block at this M");
  const size_t n_blocks = rows / gamma;

  BENCH_PRINT("update bench: DB " << rows << " x " << M << " slots ("
              << static_cast<double>(rows) * M * raw_bits / 8 / (1 << 20)
              << " MiB RAW), gamma=" << gamma << ", " << n_blocks << " blocks");

  // Random database, one value per cell.
  std::vector<uint16_t> db(rows * M);
  std::uniform_int_distribution<uint64_t> dd(0, p - 1);
  for (auto &x : db) x = static_cast<uint16_t>(dd(rng));

  // Milliseconds between two stopwatch points, as double.
  auto ms = [](auto a, auto b) { return MS_BETWEEN(a, b); };

  // ============ PivotPIR: full offline build, start to finish ============
  // (offline, per-database)
  const RlweSk sk = gen_secret_key(n, q, rng);
  STOPWATCH(t0);
  InspiringKeys keys = gen_inspiring_keys(pir_params, sk, params::degree);
  STOPWATCH(t1);
  auto db_squished = squish_db(db.data(), rows, M);
  STOPWATCH(t2);
  auto hint = fst_dim_hint(pir_params, db.data(), rows, M);
  STOPWATCH(t3);
  // Rearrange one block's hint rows into the polynomial form the packing
  // consumes (each row reversed and negated -- the negacyclic ring's
  // inner-product form).
  auto embed_block = [&](size_t blk) {
    std::vector<std::vector<uint64_t>> pack_a_inputs(gamma, std::vector<uint64_t>(n));
    for (size_t j = 0; j < gamma; j++) {
      const auto &h = hint[blk * gamma + j];
      auto &a = pack_a_inputs[j];
      a[0] = h[0];
      for (size_t k = 1; k < n; k++) a[k] = (q - h[n - k]) % q;
    }
    return pack_a_inputs;
  };
  // Per block: aggregation (linear; its state is kept so updates can patch
  // it), then conversion into the digit tables the online packing reads.
  std::vector<InspiringAggState> states(n_blocks);
  std::vector<InspiringTables> tables(n_blocks);
  double agg_ms = 0, conv_ms = 0;
  for (size_t blk = 0; blk < n_blocks; blk++) {
    STOPWATCH(e0);
    const auto pack_inputs = embed_block(blk);
    states[blk] = inspiring_aggregate(pack_inputs, keys, pir_params);
    STOPWATCH(e1);
    tables[blk] = inspiring_convert(states[blk], keys, pir_params);
    STOPWATCH(e2);
    agg_ms += ms(e0, e1);
    conv_ms += ms(e1, e2);
  }
  STOPWATCH(t4);
  BENCH_PRINT("PivotPIR offline (start to finish):");
  BENCH_PRINT("  pack keygen           " << ms(t0, t1) << " ms");
  BENCH_PRINT("  squish scan form      " << ms(t1, t2) << " ms");
  BENCH_PRINT("  hint D*A (NTT)        " << ms(t2, t3) << " ms");
  // State per block = two tables of gamma/2 polynomials each, i.e. gamma
  // polynomials of n 64-bit words; double math so small sizes print as
  // fractions instead of 0.
  BENCH_PRINT("  aggregation (linear)  " << agg_ms << " ms  (state retained: "
              << static_cast<double>(n_blocks) * gamma * n * 8 / (1 << 20)
              << " MiB)");
  BENCH_PRINT("  conversion (nonlin)   " << conv_ms << " ms");
  BENCH_PRINT("  TOTAL                 " << ms(t0, t4) << " ms  (amortized "
              << ms(t0, t4) / rows << " ms/row over " << rows << " rows)");

  // ================= PivotPIR: update ONE entry =================
  // (offline, per-database maintenance)
  // Change one database cell, then patch the three derived structures
  // instead of rebuilding them.
  const size_t upd_row = rows / 2 + 3, upd_col = M / 2 + 7;  // arbitrary target
  const size_t upd_blk = upd_row / gamma, upd_row_in_blk = upd_row % gamma;
  const uint16_t old_val = db[upd_row * M + upd_col];
  const uint16_t new_val = static_cast<uint16_t>((old_val + 1) % p);
  const std::vector<uint64_t> old_row = hint[upd_row];

  // Patch one value in the squished layout. The layout is strided: value k
  // of a row lives in 64-bit word k % words_per_row, in 12-bit lane
  // k / words_per_row.
  const size_t words_per_row = squished_width(M);
  auto poke_squished = [&](size_t row, size_t col, uint16_t val) {
    const size_t lane = col / words_per_row, word_idx = col % words_per_row;
    uint64_t &w = db_squished[row * words_per_row + word_idx];
    w = (w & ~(uint64_t{0xFFF} << (12 * lane))) |
        (static_cast<uint64_t>(val) << (12 * lane));
  };

  STOPWATCH(u0);
  // 1. Raw entry + its squished word.
  db[upd_row * M + upd_col] = new_val;
  poke_squished(upd_row, upd_col, new_val);
  STOPWATCH(u1);
  // 2. Hint row: add the value delta times the changed column's
  //    contribution. The column of the public matrix is derived from the
  //    public seed, so this costs O(n), independent of the database size.
  const uint64_t d_val = (new_val + q - old_val) % q;
  fst_dim_hint_update_entry(pir_params, hint[upd_row].data(), upd_col, d_val);
  STOPWATCH(u2);
  // 3. Packing: patch the block's aggregation state with the (old, new) pair
  //    of embedded hint rows (a linear operation), then rerun that block's
  //    conversion.
  std::vector<uint64_t> old_input(n), new_input(n);
  old_input[0] = old_row[0];
  new_input[0] = hint[upd_row][0];
  for (size_t k = 1; k < n; k++) {
    old_input[k] = (q - old_row[n - k]) % q;
    new_input[k] = (q - hint[upd_row][n - k]) % q;
  }
  inspiring_aggregate_update(states[upd_blk], keys, pir_params,
                       {{upd_row_in_blk, old_input, new_input}});
  STOPWATCH(u3);
  tables[upd_blk] = inspiring_convert(states[upd_blk], keys, pir_params);
  STOPWATCH(u4);
  BENCH_PRINT("PivotPIR single-entry update:");
  BENCH_PRINT("  squished word         " << ms(u0, u1) << " ms");
  BENCH_PRINT("  hint row (O(n))       " << ms(u1, u2) << " ms");
  BENCH_PRINT("  aggregation patch     " << ms(u2, u3) << " ms");
  BENCH_PRINT("  conversion (1 block)  " << ms(u3, u4) << " ms");
  BENCH_PRINT("  TOTAL                 " << ms(u0, u4) << " ms  ("
              << n_blocks << " blocks in the DB; only 1 rebuilt)");

  // Correctness gate: the incremental result must equal a full
  // rebuild, bit for bit. The reference rebuilds the FULL hint (the whole
  // database), so this check costs far more than the update it verifies; it
  // sits outside every timed section.
  {
    const auto ref_hint = fst_dim_hint(pir_params, db.data(), rows, M);
    CHECK(hint[upd_row] == ref_hint[upd_row], "patched hint row != rebuilt hint row");
    const auto ref_tables =
        inspiring_offline(embed_block(upd_blk), keys, pir_params);
    CHECK(tables[upd_blk].bold_t == ref_tables.bold_t && tables[upd_blk].tabs32[0] == ref_tables.tabs32[0] && tables[upd_blk].tabs32[1] == ref_tables.tabs32[1] &&
              tables[upd_blk].bold_t_hat == ref_tables.bold_t_hat &&
              tables[upd_blk].a_hat == ref_tables.a_hat,
          "incrementally updated digit tables != full rebuild");
    BENCH_PRINT("incremental update == full rebuild (bit-exact) [OK]");
  }

  // ================= PivotPIR: batched same-block update =================
  // (offline, per-database maintenance)
  // kbatch entries in kbatch distinct rows of ONE block. The conversion rerun
  // is per-block, and the aggregation patch shares its normalization and
  // automorphism passes across the whole batch, so the cost stays far below
  // kbatch single updates.
  {
    std::vector<size_t> upd_rows(kbatch);
    std::vector<std::vector<uint64_t>> old_hint_rows(kbatch);
    for (size_t u = 0; u < kbatch; u++) {
      // Distinct rows of one block; the +5 offset is arbitrary.
      upd_rows[u] = upd_blk * gamma + u * (gamma / kbatch) + 5;
      old_hint_rows[u] = hint[upd_rows[u]];
    }
    STOPWATCH(b0);
    std::vector<InspiringRowUpdate> ups(kbatch);
    for (size_t u = 0; u < kbatch; u++) {
      // Change one cell in this row: raw entry, squished word, hint row, and
      // the (old, new) embedded rows for the aggregation patch. The column
      // varies per row; the +11 offset is arbitrary.
      const size_t j = upd_rows[u], k = (M / kbatch) * u + 11;
      const uint16_t old_v = db[j * M + k];
      const uint16_t new_v = static_cast<uint16_t>((old_v + 3) % p);
      db[j * M + k] = new_v;
      poke_squished(j, k, new_v);
      fst_dim_hint_update_entry(pir_params, hint[j].data(), k,
                                (new_v + q - old_v) % q);
      ups[u].j = j % gamma;  // row index within the block
      ups[u].old_row.resize(n);
      ups[u].new_row.resize(n);
      ups[u].old_row[0] = old_hint_rows[u][0];
      ups[u].new_row[0] = hint[j][0];
      for (size_t coeff = 1; coeff < n; coeff++) {
        ups[u].old_row[coeff] = (q - old_hint_rows[u][n - coeff]) % q;
        ups[u].new_row[coeff] = (q - hint[j][n - coeff]) % q;
      }
    }
    STOPWATCH(b1);
    inspiring_aggregate_update(states[upd_blk], keys, pir_params, ups);
    STOPWATCH(b2);
    tables[upd_blk] = inspiring_convert(states[upd_blk], keys, pir_params);
    STOPWATCH(b3);
    BENCH_PRINT("PivotPIR batched update, " << kbatch << " entries in "
                << kbatch << " rows of ONE block:");
    BENCH_PRINT("  squish + hint rows    " << ms(b0, b1) << " ms");
    BENCH_PRINT("  aggregation patch (b) " << ms(b1, b2) << " ms");
    BENCH_PRINT("  conversion (1 block)  " << ms(b2, b3) << " ms");
    // The per-entry figure amortizes the ONE shared conversion rerun over the
    // whole batch; a lone entry pays the full conversion (see above).
    BENCH_PRINT("  TOTAL                 " << ms(b0, b3) << " ms  ("
                << ms(b0, b3) / kbatch << " ms/entry amortized)");
    const auto ref_tables = inspiring_offline(embed_block(upd_blk), keys, pir_params);
    CHECK(tables[upd_blk].bold_t == ref_tables.bold_t && tables[upd_blk].tabs32[0] == ref_tables.tabs32[0] && tables[upd_blk].tabs32[1] == ref_tables.tabs32[1] &&
              tables[upd_blk].bold_t_hat == ref_tables.bold_t_hat &&
              tables[upd_blk].a_hat == ref_tables.a_hat,
          "batched update != full rebuild");
    BENCH_PRINT("batched update == full rebuild (bit-exact) [OK]");
  }

  // ============== PivotPIR: FULL-BLOCK update (gamma rows) ==============
  // (offline, per-database maintenance)
  // One entry changes in EVERY row of one block. The batched aggregation
  // patch then does the same amount of work as building the block's
  // aggregation in full (one row update per row, plus the shared
  // normalization and automorphism passes), so the amortized per-row cost
  // printed here is expected to land near the full offline build's per-row
  // cost above (compare the two in the log; the times are not gated).
  {
    const size_t full_blk = (n_blocks > 1) ? (upd_blk + 1) % n_blocks : upd_blk;
    std::vector<std::vector<uint64_t>> old_hint_rows(gamma);
    for (size_t j = 0; j < gamma; j++) old_hint_rows[j] = hint[full_blk * gamma + j];
    STOPWATCH(g0);
    std::vector<InspiringRowUpdate> ups(gamma);
    for (size_t j = 0; j < gamma; j++) {
      // Change one cell per row (the column varies row to row; the stride 37
      // and offset 5 are arbitrary).
      const size_t row = full_blk * gamma + j, k = (j * 37 + 5) % M;
      const uint16_t old_v = db[row * M + k];
      const uint16_t new_v = static_cast<uint16_t>((old_v + 5) % p);
      db[row * M + k] = new_v;
      poke_squished(row, k, new_v);
      fst_dim_hint_update_entry(pir_params, hint[row].data(), k, (new_v + q - old_v) % q);
      ups[j].j = row % gamma;  // row index within the block
      ups[j].old_row.resize(n);
      ups[j].new_row.resize(n);
      ups[j].old_row[0] = old_hint_rows[j][0];
      ups[j].new_row[0] = hint[row][0];
      for (size_t coeff = 1; coeff < n; coeff++) {
        ups[j].old_row[coeff] = (q - old_hint_rows[j][n - coeff]) % q;
        ups[j].new_row[coeff] = (q - hint[row][n - coeff]) % q;
      }
    }
    STOPWATCH(g1);
    inspiring_aggregate_update(states[full_blk], keys, pir_params, ups);
    STOPWATCH(g2);
    tables[full_blk] = inspiring_convert(states[full_blk], keys, pir_params);
    STOPWATCH(g3);
    BENCH_PRINT("PivotPIR FULL-BLOCK update (" << gamma << " rows of one block):");
    BENCH_PRINT("  squish + hint rows    " << ms(g0, g1) << " ms");
    BENCH_PRINT("  aggregation patch     " << ms(g1, g2) << " ms");
    BENCH_PRINT("  conversion (1 block)  " << ms(g2, g3) << " ms");
    BENCH_PRINT("  TOTAL                 " << ms(g0, g3) << " ms  (amortized "
                << ms(g0, g3) / gamma << " ms/row)");
    const auto ref = inspiring_offline(embed_block(full_blk), keys, pir_params);
    CHECK(tables[full_blk].bold_t == ref.bold_t && tables[full_blk].tabs32[0] == ref.tabs32[0] && tables[full_blk].tabs32[1] == ref.tabs32[1] &&
              tables[full_blk].bold_t_hat == ref.bold_t_hat &&
              tables[full_blk].a_hat == ref.a_hat,
          "full-block update != full rebuild");
    BENCH_PRINT("full-block update == full rebuild (bit-exact) [OK]");
  }

  // ============ gamma sweep: per-block build + update cost ============
  // (offline, per-database)
  // Both update pieces scale about linearly with the block size gamma: the
  // aggregation patch touches gamma positions and the conversion runs
  // gamma-1 steps. For each gamma value: build one block from the first
  // gamma hint rows (aggregation + conversion), then time a 1-row patch and
  // a 16-row batched patch, each followed by the conversion rerun, and gate
  // the result bit-exactly against a full build.
  BENCH_PRINT("gamma sweep (per-block; update = aggregation patch + conversion rerun):");
  BENCH_PRINT("  gamma | aggregation | conversion | upd 1 row | upd 16 rows (amortized)");
  for (const size_t g : {n / 4, n / 2, n}) {
    CHECK(rows >= g, "gamma sweep needs at least gamma rows in the DB");
    InspiringKeys gkeys = gen_inspiring_keys(pir_params, sk, g);
    std::vector<std::vector<uint64_t>> pack_inputs(g, std::vector<uint64_t>(n));
    // Same embedding as embed_block, for a single row.
    auto embed_row = [&](size_t j, std::vector<uint64_t> &a) {
      const auto &h = hint[j];
      a[0] = h[0];
      for (size_t k = 1; k < n; k++) a[k] = (q - h[n - k]) % q;
    };
    for (size_t j = 0; j < g; j++) embed_row(j, pack_inputs[j]);

    STOPWATCH(s0);
    InspiringAggState agg_state = inspiring_aggregate(pack_inputs, gkeys, pir_params);
    STOPWATCH(s1);
    // Full conversion, timed only for the table row; the update
    // paths below overwrite digit_tables.
    InspiringTables digit_tables = inspiring_convert(agg_state, gkeys, pir_params);
    STOPWATCH(s2);

    // Bump one hint row by a small additive change and record the
    // (old, new) embedded pair for the aggregation patch. The raw db is
    // deliberately left unchanged: the packing consumes only the hint rows,
    // and the bit-exact gate below compares against pack_inputs, so db
    // consistency is not needed in this sweep.
    auto perturb = [&](size_t j, std::vector<InspiringRowUpdate> &ups) {
      InspiringRowUpdate up;
      up.j = j;
      up.old_row = pack_inputs[j];
      fst_dim_hint_update_entry(pir_params, hint[j].data(), j % M, 7);
      embed_row(j, pack_inputs[j]);
      up.new_row = pack_inputs[j];
      ups.push_back(std::move(up));
    };
    std::vector<InspiringRowUpdate> single_update;
    perturb(g / 2, single_update);
    STOPWATCH(s3);
    inspiring_aggregate_update(agg_state, gkeys, pir_params, single_update);
    digit_tables = inspiring_convert(agg_state, gkeys, pir_params);
    STOPWATCH(s4);

    std::vector<InspiringRowUpdate> batch;
    for (size_t u = 0; u < kbatch; u++) perturb(u * (g / kbatch) + 1, batch);
    STOPWATCH(s5);
    inspiring_aggregate_update(agg_state, gkeys, pir_params, batch);
    digit_tables = inspiring_convert(agg_state, gkeys, pir_params);
    STOPWATCH(s6);

    const auto ref = inspiring_offline(pack_inputs, gkeys, pir_params);
    CHECK(digit_tables.bold_t == ref.bold_t && digit_tables.tabs32[0] == ref.tabs32[0] && digit_tables.tabs32[1] == ref.tabs32[1] && digit_tables.bold_t_hat == ref.bold_t_hat &&
              digit_tables.a_hat == ref.a_hat,
          "gamma-sweep incremental != full rebuild");
    char line[160];
    std::snprintf(line, sizeof(line),
                  "  %5zu | %8.1f ms | %7.1f ms | %6.1f ms | %6.1f ms (%.1f ms/row)  [bit-exact OK]",
                  g, ms(s0, s1), ms(s1, s2), ms(s3, s4), ms(s5, s6),
                  ms(s5, s6) / kbatch);
    BENCH_PRINT(line);
  }
}
