#include "bv_keyswitch.h"
#include "packing_pivotpack.h"
#include "tests.h"
#include <algorithm>
#include <cstdlib>

// ============================================================================
// PivotPack's generator pair: which second generator g goes next to 5.
//
// PivotPack merges gamma = n inputs in log2(n) levels. Level l needs one
// automorphism from a coset of 2^l indices, realized as a chain of key
// switches over the generators (pivotpack_level_targets). For every pair
// {5, g} with g odd in [3, 2n), this scores
//   key switches = sum over levels of (gamma >> l) * chain length, the work
//                  of one pack (pivotpack_key_switches);
//   path hops    = sum over levels of chain length, the key switches on one
//                  leaf's path, which the noise grows with;
// and prints the best pairs, fewest key switches first, then fewest hops.
// Several pairs can tie; the check is that params::pivotpack_gens scores as
// well as the top row. Run this again after changing the degree or the
// packing tree, and copy the result to params.h.
// PACK_FIRST sets a first generator other than 5; PACK_TOP the row count.
// ============================================================================
void PirTest::test_pivotpack_pair_sweep() {
  print_func_name(__FUNCTION__);
  constexpr size_t n = params::degree, gamma = n;
  const uint32_t two_n = static_cast<uint32_t>(2 * n);
  const char *f = std::getenv("PACK_FIRST");
  const uint32_t first = f ? static_cast<uint32_t>(std::strtoul(f, nullptr, 10)) : 5u;
  const char *t = std::getenv("PACK_TOP");
  const size_t top = t ? std::strtoul(t, nullptr, 10) : 10;

  struct Row { uint32_t g; size_t key_switches, hops; };
  std::vector<Row> rows;
  for (uint32_t g = 3; g < two_n; g += 2) {
    if (g == first) continue;
    const std::vector<uint32_t> gens{first, g};
    const std::vector<uint32_t> lvl = pivotpack_level_targets(gens, gamma, n);
    if (lvl.empty()) continue;  // some level's coset is unreachable
    const std::vector<int> len = bvks::mhks_chain_lengths(gens, two_n);
    size_t hops = 0;
    for (uint32_t target : lvl) hops += static_cast<size_t>(len[target >> 1]);
    rows.push_back({g, pivotpack_key_switches(gens, gamma, n), hops});
  }
  std::sort(rows.begin(), rows.end(), [](const Row &a, const Row &b) {
    return a.key_switches != b.key_switches ? a.key_switches < b.key_switches
           : a.hops != b.hops               ? a.hops < b.hops
                                            : a.g < b.g;
  });

  BENCH_PRINT("n = " << n << ", gamma = " << gamma << ", first generator " << first << ", "
                     << rows.size() << " pairs reach every level");
  BENCH_PRINT("  pair            key switches   path hops");
  for (size_t i = 0; i < std::min(top, rows.size()); ++i)
    BENCH_PRINT("  {" << first << ", " << rows[i].g << "}" << std::string(12 - std::to_string(rows[i].g).size() - std::to_string(first).size(), ' ')
                      << rows[i].key_switches << "           " << rows[i].hops);
  CHECK(!rows.empty(), "no pair reaches every level");
  if (first != params::pivotpack_gens[0]) return;
  const auto ours = std::find_if(rows.begin(), rows.end(), [](const Row &r) {
    return r.g == params::pivotpack_gens[1];
  });
  CHECK(ours != rows.end(), "params::pivotpack_gens does not reach every level");
  BENCH_PRINT("params::pivotpack_gens = {" << first << ", " << ours->g << "}: "
                                           << ours->key_switches << " key switches, "
                                           << ours->hops << " path hops");
  CHECK(ours->key_switches == rows[0].key_switches && ours->hops == rows[0].hops,
        "params::pivotpack_gens is not among the best pairs; update params.h");
}
