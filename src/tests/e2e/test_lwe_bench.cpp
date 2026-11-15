#include "first_dim.h"
#include "lwe.h"
#include "pivotpir.h"
#include "tests.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

namespace {

// The first dimension's matrix A, materialized: the reference the hint check
// below compares against. Same sampling as first_dim.cpp.
std::vector<std::vector<uint64_t>> dense_first_dim_matrix(size_t M, size_t n, uint64_t q) {
    rng::Csprng rng(seeds::first_dim_matrix);
    const size_t blocks = (M + n - 1) / n;  // last block may be partial (M < n ok)
    std::vector<std::vector<uint64_t>> A(M, std::vector<uint64_t>(n));
    std::vector<uint64_t> a_b(n);
    for (size_t b = 0; b < blocks; b++) {
        sample_uniform_poly(a_b.data(), n, q, rng);
        const size_t rows_here = std::min(n, M - b * n);
        for (size_t r = 0; r < rows_here; r++) {
            // row = coefficients of X^r * a_b mod (X^n + 1)
            uint64_t *row = A[b * n + r].data();
            for (size_t i = r; i < n; i++) row[i] = a_b[i - r];
            for (size_t i = 0; i < r; i++)
                row[i] = a_b[n + i - r] ? q - a_b[n + i - r] : 0;
        }
    }
    return A;
}

}  // namespace

// ============================================================================
// PivotPIR end to end at a target database size, through the library entry
// points (pivotpir.h), with per-stage timings.
//
// Offline (once per database): the hint and the squished database, the
// packing tables, and the expansion's mask side. Online, per measured run, in
// protocol order: the client's query (fresh secret, first-dimension vector,
// selectors, expansion and conversion keys) and its packing keys; then the
// server's stages (expand, convert, first dimension, packing, fold, modulus
// switch); then the client decrypts and the block is compared with the
// database. Timings are means over --experiments runs after --warmup runs.
//
// Knobs: --db_size_mb, --fst_dim (M); PACK_GAMMA (rows per packing block,
// default n).
// The last line is BENCH-JSON for the pivotpir-bench table script.
// ============================================================================
void PirTest::test_lwe_bench() {
  print_func_name(__FUNCTION__);
  PirParams pir_params;
  pir_params.print_params();
  const size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const uint64_t p = pir_params.get_plain_mod();
  rng::Csprng rng(pick_seed(2024));
  auto ms = [](auto a, auto b) { return MS_BETWEEN(a, b); };

  // num_experiments includes the warmups (main.cpp adds them); split back out.
  const size_t warm = std::min(warmup, num_experiments > 0 ? num_experiments - 1 : 0);
  const size_t runs = std::max<size_t>(1, num_experiments - warm);

  // ---- Database shape. M comes from --fst_dim; the row count from the
  // requested raw size, rounded up to whole blocks of gamma rows.
  const char *pg = std::getenv("PACK_GAMMA");
  const size_t gamma = pg ? static_cast<size_t>(std::strtoul(pg, nullptr, 10)) : n;
  CHECK(std::has_single_bit(gamma) && gamma <= n, "PACK_GAMMA must be a power of two up to n");
  const size_t raw_bits = params::plain_width;
  const size_t want_entries = db_size_mb * (size_t{1} << 20) * 8 / raw_bits;
  size_t M = fst_dim;  // at least one block of rows must exist
  while (M > n && want_entries / M < gamma) M /= 2;
  if (M != fst_dim) BENCH_PRINT("note: fst_dim " << fst_dim << " clamped to " << M);
  PivotPirShape shape;
  shape.gamma = gamma;
  shape.M = M;
  shape.rows = (want_entries + M * gamma - 1) / (M * gamma) * gamma;
  const size_t rows = shape.rows, blocks = shape.blocks();
  const double raw_mb = static_cast<double>(rows * M) * raw_bits / 8 / (1 << 20);
  const double squished_mb = static_cast<double>(rows * squished_width(M) * 8) / (1 << 20);
  PRINT_BAR;
  BENCH_PRINT("lwe bench: DB " << rows << " x " << M << " (" << raw_mb << " MiB raw, "
              << squished_mb << " MiB squished), gamma=" << gamma << ", " << blocks
              << " blocks, " << shape.fold_levels() << " fold levels");
  BENCH_PRINT("  timing: mean of " << runs << " measured run(s) after " << warm << " warmup(s)");
  PRINT_BAR;

  std::vector<uint16_t> db(rows * M);
  for (auto &x : db) x = static_cast<uint16_t>(rng() % p);
  // Three rows kept for the bit-exact hint and scan checks below.
  const size_t check_rows[3] = {0, 1, rows - 1};
  std::vector<std::vector<uint16_t>> kept(3);
  for (int i = 0; i < 3; ++i)
    kept[i].assign(db.begin() + check_rows[i] * M, db.begin() + (check_rows[i] + 1) * M);

  // ---- OFFLINE (once per database)
  PivotPirServer server(pir_params, shape);
  STOPWATCH(h0);
  server.setup_first_dimension(std::move(db));
  STOPWATCH(h1);
  server.setup_packing();
  STOPWATCH(h2);
  server.setup_expansion();
  STOPWATCH(h3);
  const double hint_ms = ms(h0, h1), pack_off_ms = ms(h1, h2), aside_ms = ms(h2, h3);
  BENCH_PRINT("  OFFLINE per DB");
  BENCH_PRINT("    hint and squished DB    : " << std::lround(hint_ms) << " ms");
  BENCH_PRINT("    packing tables          : " << std::lround(pack_off_ms) << " ms ("
              << std::lround(pack_off_ms / blocks) << " ms/block)");
  BENCH_PRINT("    expansion mask side     : " << std::lround(aside_ms) << " ms");

  {  // Bit-exact checks of the structured hint and the scan kernel against
     // wide-integer references, on the kept rows.
    const uint64_t offset = pir_params.get_plain_offset();
    const auto A = dense_first_dim_matrix(M, n, q);
    std::vector<uint128_t> colsum(n, 0), acc(n);
    for (size_t k = 0; k < M; k++)
      for (size_t i = 0; i < n; i++) colsum[i] += A[k][i];
    for (int r = 0; r < 3; ++r) {
      std::fill(acc.begin(), acc.end(), uint128_t{0});
      for (size_t k = 0; k < M; k++)
        for (size_t i = 0; i < n; i++) acc[i] += static_cast<uint128_t>(kept[r][k]) * A[k][i];
      for (size_t i = 0; i < n; i++) {
        const uint128_t want =
            (acc[i] % q + q - static_cast<uint128_t>(offset) * (colsum[i] % q) % q) % q;
        CHECK(server.hint()[check_rows[r]][i] == static_cast<uint64_t>(want),
              "structured hint != wide-integer reference");
      }
    }
    PivotPirClient probe_client(pir_params, shape);
    probe_client.new_secret();
    PivotPirRequest probe;
    probe.query = probe_client.first_dimension_query(M - 2, rng);
    const std::vector<uint64_t> out = server.first_dimension(probe);
    for (int r = 0; r < 2; ++r) {
      uint128_t a = 0, bsum = 0;
      for (size_t k = 0; k < M; k++) {
        a += static_cast<uint128_t>(kept[r][k]) * probe.query[k];
        bsum += probe.query[k];
      }
      a = (a % q + q - static_cast<uint128_t>(offset) * (bsum % q) % q) % q;
      CHECK(out[check_rows[r]] == static_cast<uint64_t>(a), "scan != wide-integer reference");
    }
  }

  // The squished database holds the entries; the round-trip check reads them back.
  const size_t W = squished_width(M);
  auto entry = [&](size_t row, size_t col) {
    return (server.squished_db()[row * W + col % W] >> (12 * (col / W))) & 0xFFF;
  };

  // ---- ONLINE: the full flow per run
  const size_t target_block = blocks - 1, target_col = M - 2;
  PivotPirClient client(pir_params, shape);
  double c_query = 0, c_packkeys = 0, c_decrypt = 0;
  double t_expand = 0, t_convert = 0, t_scan = 0, t_pack = 0, t_fold = 0, t_switch = 0;
  int min_budget = std::numeric_limits<int>::max();
  uint64_t max_norm = 0;
  size_t verified = 0;
  for (size_t run = 0; run < warm + runs; run++) {
    const bool measured = run >= warm;
    PivotPirRequest req;
    STOPWATCH(c0);
    client.new_secret();
    req.query = client.first_dimension_query(target_col, rng);
    client.add_selectors(req, target_block, rng);
    client.add_expand_keys(req, rng);
    client.add_conv_key(req, rng);
    STOPWATCH(c1);
    client.add_packing_keys(req, rng);
    STOPWATCH(c2);

    STOPWATCH(s0);
    std::vector<RlweCt> slots = server.expand_selectors(req);
    STOPWATCH(s1);
    std::vector<RgswCt> sel = server.convert_selectors(std::move(slots), req);
    STOPWATCH(s2);
    const std::vector<uint64_t> scan = server.first_dimension(req);
    STOPWATCH(s3);
    std::vector<RlweCt> packed = server.pack(scan, req);
    STOPWATCH(s4);
    RlweCt answer = server.fold(std::move(packed), sel);
    STOPWATCH(s5);
    server.switch_modulus(answer);
    STOPWATCH(s6);

    int budget = 0;
    uint64_t norm = 0;
    STOPWATCH(d0);
    const std::vector<uint64_t> got = client.decode(answer, &budget, &norm);
    STOPWATCH(d1);
    if (measured) {
      c_query += ms(c0, c1);
      c_packkeys += ms(c1, c2);
      c_decrypt += ms(d0, d1);
      t_expand += ms(s0, s1);
      t_convert += ms(s1, s2);
      t_scan += ms(s2, s3);
      t_pack += ms(s3, s4);
      t_fold += ms(s4, s5);
      t_switch += ms(s5, s6);
    }
    min_budget = std::min(min_budget, budget);
    max_norm = std::max(max_norm, norm);
    size_t match = 0;
    for (size_t j = 0; j < gamma; j++)
      match += got[j] == entry(target_block * gamma + j, target_col);
    verified += match == gamma;
    CHECK(match == gamma, "lwe bench round-trip failed");
  }

  // ---- Report. Keys ship only their b-halves (one polynomial at the ciphertext
  // width each); the compressed selectors ship as a 32-byte seed plus b-half.
  const size_t levels = shape.fold_levels();
  // One compressed selector ciphertext: its b-half and the 32-byte seed of its mask.
  constexpr size_t seeded_ct_bytes = 32 + params::q_width * params::degree / 8;
  const size_t poly_bytes = params::q_width * params::degree / 8;
  const size_t pack_key_polys = params::pivotpack_gens.size() * params::pivotpack.ell;
  const size_t query_kb = (M * 8 + (levels ? seeded_ct_bytes : 0)) / 1024;
  const size_t key_kb = (pack_key_polys * poly_bytes +
                         (levels ? params::key_switch.ell * poly_bytes +
                                       pir_params.get_ell_conv() * poly_bytes
                                 : 0)) / 1024;
  const double online_ms = (t_expand + t_convert + t_scan + t_pack + t_fold + t_switch) / runs;
  BENCH_PRINT("  request size              : query " << query_kb << " KB + keys " << key_kb
              << " KB (b-halves; " << pack_key_polys << " pack rows)");
  BENCH_PRINT("  response size             : " << pir_params.get_response_size() / 1024 << " KB");
  BENCH_PRINT("  ONLINE per query (mean of " << runs << ")");
  BENCH_PRINT("    query gen (client)      : " << c_query / runs
              << " ms (first-dimension vector, selectors, expansion and conversion keys)");
  BENCH_PRINT("    packing keys (client)   : " << c_packkeys / runs << " ms");
  BENCH_PRINT("    decrypt (client)        : " << c_decrypt / runs << " ms");
  BENCH_PRINT("    expand selectors        : " << t_expand / runs << " ms");
  BENCH_PRINT("    convert to RGSW         : " << t_convert / runs << " ms");
  BENCH_PRINT("    first dimension         : " << t_scan / runs << " ms (" << squished_mb
              << " MiB scanned)");
  BENCH_PRINT("    packing                 : " << t_pack / runs << " ms ("
              << t_pack / runs / blocks << " ms/block)");
  BENCH_PRINT("    fold (CMux tree)        : " << t_fold / runs << " ms");
  BENCH_PRINT("    modulus switch          : " << t_switch / runs << " ms");
  BENCH_PRINT("    ONLINE total            : " << online_ms << " ms");
  if (online_ms > 0)
    BENCH_PRINT("  throughput                : " << raw_mb / (online_ms / 1000.0) << " MiB/s raw");
  BENCH_PRINT("  correctness               : " << verified << "/" << warm + runs
              << " runs verified; response noise norm (max) 2^"
              << std::log2(static_cast<double>(max_norm)) << "; response budget (min) "
              << min_budget << " bits");

  {  // pivotpir-bench: one machine-readable line
    auto vbytes = [](const auto &v) { return v.size() * sizeof(v[0]); };
    size_t pack_bytes = 0;
    for (const auto &f : server.pivotpack_tables())
      pack_bytes += vbytes(f.a_hat) + vbytes(f.rows32[0]) + vbytes(f.rows32[1]);
    size_t exp_bytes = 0;
    for (const auto &v : server.expansion_cache().node_digits) exp_bytes += vbytes(v);
    for (const auto &v : server.expansion_cache().leaf_a) exp_bytes += vbytes(v);
    const size_t db_bytes = vbytes(server.squished_db());
    const size_t hint_bytes = server.hint().size() * n * sizeof(uint64_t);
    std::printf("BENCH-JSON {\"bench\":\"lwe_bench\",\"variant\":\"%s\",\"gamma\":%zu,"
        "\"M\":%zu,\"rows\":%zu,\"blocks\":%zu,\"raw_mib\":%.2f,\"scan_mib\":%.2f,"
        "\"query_kb\":%zu,\"keys_kb\":%zu,\"response_kb\":%zu,"
        "\"client_query_ms\":%.3f,\"client_packkeys_ms\":%.3f,\"client_decrypt_ms\":%.3f,"
        "\"offline_hint_ms\":%.1f,\"offline_pack_ms\":%.1f,\"offline_expand_ms\":%.1f,"
        "\"expand_ms\":%.3f,\"convert_ms\":%.3f,\"firstdim_ms\":%.3f,\"pack_ms\":%.3f,"
        "\"fold_ms\":%.3f,\"modswitch_ms\":%.3f,\"online_ms\":%.3f,"
        "\"db_bytes\":%zu,\"hint_bytes\":%zu,\"pack_bytes\":%zu,\"pack_bytes_online\":%zu,"
        "\"expand_cache_bytes\":%zu,\"verified\":%zu,\"runs\":%zu,\"min_budget\":%d}\n",
        "pivotpack", gamma, M, rows, blocks, raw_mb, squished_mb,
        query_kb, key_kb, (size_t)(pir_params.get_response_size() / 1024),
        c_query / runs, c_packkeys / runs, c_decrypt / runs,
        hint_ms, pack_off_ms, aside_ms,
        t_expand / runs, t_convert / runs, t_scan / runs, t_pack / runs,
        t_fold / runs, t_switch / runs, online_ms,
        db_bytes, hint_bytes, pack_bytes, pack_bytes, exp_bytes,
        verified, warm + runs, min_budget);
    std::fflush(stdout);
  }
}
