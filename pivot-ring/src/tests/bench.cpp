#include "tests.h"
#include "pivot_ring.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif

// The share of the process's memory that is on the NUMA node of the running
// core, in percent, or -1 where it cannot be read. The kernel places memory on
// another node when the core's node is full, and the first dimension then
// reads the database at a lower rate.
static double local_memory_percent() {
#ifdef __linux__
  unsigned cpu = 0, node = 0;
  if (syscall(SYS_getcpu, &cpu, &node, nullptr) != 0) return -1;
  const std::string local_key = "N" + std::to_string(node) + "=";
  // Each mapping's line lists its pages per node as N<node>=<pages>.
  std::ifstream maps("/proc/self/numa_maps");
  double local = 0, total = 0;
  for (std::string line; std::getline(maps, line);) {
    std::istringstream words(line);
    for (std::string word; words >> word;) {
      const size_t eq = word.find('=');
      if (word[0] != 'N' || eq == std::string::npos || eq < 2 ||
          word.find_first_not_of("0123456789", 1) != eq)
        continue;
      const double pages = std::stod(word.substr(eq + 1));
      total += pages;
      if (word.compare(0, local_key.size(), local_key) == 0) local += pages;
    }
  }
  return total > 0 ? 100 * local / total : -1;
#else
  return -1;
#endif
}

// Pivot-Ring end to end at a target database size, with per-stage timings.
//
// Offline, once per database: the encoding of the database, the mask side of
// the expansion and the mask side of the first dimension. Online, per
// measured run, in protocol order: the client's query, the server's stages,
// the client's decoding; the answer is compared with the database. Timings
// are means over --experiments runs after --warmup runs. Then one changed
// entry and one changed record are timed, and a query checks each.
// The last line is BENCH-JSON for the table scripts.
int ring_bench(const Options &opt) {
  constexpr size_t n = params::degree;
  using clock = std::chrono::steady_clock;
  PirParams pir_params;
  const uint64_t p = pir_params.get_plain_mod();
  // The ring is PivotPIR's. The tree and the gadgets below are Pivot-Ring's.
  std::printf("ring: n = %zu, q of %zu bits, p = 2^%zu, q_res of %zu bits, error width %.2f, "
              "dense ternary secret\n",
              n, params::q_width, params::plain_width, params::q_res_width, params::noise_std_dev);

  // One polynomial holds n entries of plain_width bits.
  const size_t poly_bytes = n * params::plain_width / 8;
  const size_t target_polys = (opt.db_size_mb * (size_t{1} << 20) + poly_bytes - 1) / poly_bytes;
  const RingShape shape = RingShape::plan(target_polys);
  const double raw_mib = static_cast<double>(shape.polys() * poly_bytes) / (1 << 20);
  std::printf("ring bench: %zu records of %zu bytes (%.2f MiB raw), first dimension %zu, "
              "%zu rows, %zu fold levels\n",
              shape.polys(), poly_bytes, raw_mib, shape.first_dim, shape.rest, shape.fold_levels());
  std::printf("  query: %zu roots, tree height %zu, %zu of %zu leaves used\n", shape.roots(),
              ring_params::tree_height, shape.leaves(), ring_params::leaf_capacity);
  std::printf("  gadgets (ell, log2 B): expansion key (%zu, %zu), conversion (%zu, %zu), "
              "fold (%zu, %zu)\n",
              ring_params::key_switch.ell, ring_params::log_base(ring_params::key_switch),
              ring_params::conversion.ell, ring_params::log_base(ring_params::conversion),
              ring_params::fold.ell, ring_params::log_base(ring_params::fold));
  std::printf("  timing: mean of %zu measured run(s) after %zu warmup(s)\n", opt.experiments,
              opt.warmup);

  std::vector<uint16_t> db = random_database(shape.polys() * n, p, opt.seed);

  // ---- Offline
  PivotRingServer server(pir_params, shape);
  auto t = clock::now();
  server.encode_database(db);
  const double encode_ms = ms_since(t);
  t = clock::now();
  server.setup_expansion();
  const double expand_off_ms = ms_since(t);
  t = clock::now();
  server.setup_first_dimension();
  const double first_off_ms = ms_since(t);
  std::printf("  OFFLINE per database\n");
  std::printf("    encode database         : %.0f ms\n", encode_ms);
  std::printf("    expansion mask side     : %.0f ms\n", expand_off_ms);
  std::printf("    first-dim mask side     : %.0f ms\n", first_off_ms);

  // ---- Online
  PivotRingClient client(pir_params, shape);
  rng::Csprng index_rng(opt.seed, /*label=*/2);
  double query_ms = 0, expand_ms = 0, convert_ms = 0, first_ms = 0, fold_ms = 0, switch_ms = 0,
         decode_ms = 0;
  size_t verified = 0;
  int min_budget = 1 << 20;
  double largest = 0, sum_squares = 0;
  const size_t runs = opt.warmup + opt.experiments;
  for (size_t run = 0; run < runs; ++run) {
    const bool timed = run >= opt.warmup;
    const size_t index = index_rng() % shape.polys();
    t = clock::now();
    const PivotRingRequest req = client.query(index);
    const double q_ms = ms_since(t);

    t = clock::now();
    std::vector<RlweCt> leaves = server.expand(req);
    const double e_ms = ms_since(t);
    t = clock::now();
    const std::vector<RgswCt> selectors = server.convert(leaves, req);
    const double c_ms = ms_since(t);
    t = clock::now();
    std::vector<RlweCt> rows = server.first_dimension(leaves);
    const double f_ms = ms_since(t);
    t = clock::now();
    RlweCt response = server.fold(std::move(rows), selectors);
    const double d_ms = ms_since(t);
    t = clock::now();
    server.switch_modulus(response);
    const double s_ms = ms_since(t);

    t = clock::now();
    int budget = 0;
    const std::vector<uint16_t> record = client.decode(response, &budget);
    const double dec_ms = ms_since(t);
    const ResponseNoise noise = client.noise(response);
    largest = std::max(largest, noise.largest);
    sum_squares += noise.sum_squares;
    const bool ok = std::equal(record.begin(), record.end(), db.begin() + index * n);
    verified += ok;
    min_budget = std::min(min_budget, budget);
    if (!ok) std::printf("    run %zu: WRONG ANSWER for record %zu\n", run, index);
    if (timed) {
      query_ms += q_ms; expand_ms += e_ms; convert_ms += c_ms; first_ms += f_ms;
      fold_ms += d_ms; switch_ms += s_ms; decode_ms += dec_ms;
    }
  }
  const double k = static_cast<double>(std::max<size_t>(opt.experiments, 1));
  query_ms /= k; expand_ms /= k; convert_ms /= k; first_ms /= k; fold_ms /= k; switch_ms /= k;
  decode_ms /= k;
  const double online_ms = expand_ms + convert_ms + first_ms + fold_ms + switch_ms;

  const double query_kb = ring_query_bytes(shape) / 1024.0, keys_kb = ring_key_bytes() / 1024.0;
  const double response_kb = ring_response_bytes(pir_params) / 1024.0;
  std::printf("  request size              : query %.1f KB + keys %.1f KB = %.1f KB\n", query_kb,
              keys_kb, query_kb + keys_kb);
  std::printf("  response size             : %.1f KB\n", response_kb);
  std::printf("  server keeps              : database %.1f MiB + tables %.1f MiB\n",
              server.database_bytes() / 1048576.0, server.table_bytes() / 1048576.0);
  const double local_pct = local_memory_percent();
  if (local_pct >= 0)
    std::printf("  memory placement          : %.0f%% on the NUMA node of the core\n", local_pct);
  std::printf("  ONLINE per query (mean of %zu)\n", opt.experiments);
  std::printf("    query gen (client)      : %.3f ms\n", query_ms);
  std::printf("    expand                  : %.3f ms\n", expand_ms);
  std::printf("    convert                 : %.3f ms\n", convert_ms);
  std::printf("    first dimension         : %.3f ms\n", first_ms);
  std::printf("    fold                    : %.3f ms\n", fold_ms);
  std::printf("    modulus switch          : %.3f ms\n", switch_ms);
  std::printf("    server total            : %.3f ms (%.0f MiB/s)\n", online_ms,
              raw_mib / online_ms * 1e3);
  std::printf("    decode (client)         : %.3f ms\n", decode_ms);
  // Noise against the decryption gap q_res / 2, in the unit of noise_budget.
  // The failure bound is the Gaussian tail of the measured rms with a union
  // bound over the n coefficients.
  const double gap = static_cast<double>(pir_params.get_q_res()) / 2;
  const double rms = std::sqrt(sum_squares / static_cast<double>(runs * n));
  const double log2_fail =
      std::log2(2.0 * n) - gap * gap / (2 * rms * rms) / std::log(2.0);
  const double max_norm_log2 = std::log2(std::max(largest, 1.0));
  std::printf("  correctness               : %zu/%zu runs verified; response budget (min) %d bits\n",
              verified, runs, min_budget);
  std::printf("  response noise            : largest 2^%.3f, rms 2^%.3f, gap 2^%.3f; "
              "failure probability below 2^%.0f\n",
              max_norm_log2, std::log2(rms), std::log2(gap), log2_fail);

  // ---- Updates, each followed by a query for the changed record. The two
  // records are far apart, so that neither update finds the other's memory in
  // the cache.
  size_t update_ok = 0;
  const size_t changed = shape.polys() / 2, replaced = shape.polys() / 4;
  const uint16_t value = static_cast<uint16_t>((db[changed * n + 5] + 1) % p);
  db[changed * n + 5] = value;
  t = clock::now();
  server.update_entry(changed, 5, value);
  const double entry_ms = ms_since(t);
  const std::vector<uint16_t> record = random_database(n, p, opt.seed + 3);
  std::copy(record.begin(), record.end(), db.begin() + replaced * n);
  t = clock::now();
  server.update_record(replaced, record);
  const double record_ms = ms_since(t);
  for (size_t index : {changed, replaced}) {
    const std::vector<uint16_t> got = client.decode(server.answer(client.query(index)));
    update_ok += std::equal(got.begin(), got.end(), db.begin() + index * n);
  }
  std::printf("  UPDATE\n");
  std::printf("    one entry               : %.4f ms\n", entry_ms);
  std::printf("    one record              : %.4f ms\n", record_ms);
  std::printf("    queries after updates   : %zu/2 verified\n", update_ok);

  std::printf("BENCH-JSON {\"bench\":\"ring_bench\",\"raw_mib\":%.2f,\"polys\":%zu,"
              "\"first_dim\":%zu,\"rows\":%zu,\"fold_levels\":%zu,\"roots\":%zu,"
              "\"query_kb\":%.2f,\"keys_kb\":%.2f,\"response_kb\":%.2f,"
              "\"client_query_ms\":%.3f,\"client_decode_ms\":%.3f,"
              "\"offline_encode_ms\":%.1f,\"offline_expand_ms\":%.1f,\"offline_firstdim_ms\":%.1f,"
              "\"expand_ms\":%.3f,\"convert_ms\":%.3f,\"firstdim_ms\":%.3f,\"fold_ms\":%.3f,"
              "\"modswitch_ms\":%.3f,\"online_ms\":%.3f,\"db_bytes\":%zu,\"table_bytes\":%zu,"
              "\"local_memory_pct\":%.0f,"
              "\"update_entry_ms\":%.4f,\"update_record_ms\":%.4f,\"update_verified\":%zu,"
              "\"verified\":%zu,\"runs\":%zu,\"min_budget\":%d,\"noise_norm_log2\":%.4f,"
              "\"noise_rms_log2\":%.4f,\"log2_fail\":%.1f}\n",
              raw_mib, shape.polys(), shape.first_dim, shape.rest, shape.fold_levels(),
              shape.roots(), query_kb, keys_kb, response_kb, query_ms, decode_ms, encode_ms,
              expand_off_ms, first_off_ms, expand_ms, convert_ms, first_ms, fold_ms, switch_ms,
              online_ms, server.database_bytes(), server.table_bytes(), local_pct, entry_ms,
              record_ms,
              update_ok, verified, runs, min_budget, max_norm_log2, std::log2(rms), log2_fail);
  return (verified == runs && update_ok == 2) ? 0 : 1;
}
