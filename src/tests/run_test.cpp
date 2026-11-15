#include "params.h"
#include "tests.h"
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

TestTally g_test_tally;

// ============================================================================
// The test catalog. Every test is registered once here with its category and
// a one-line purpose; run_test, run_all and the catalog listing all read it.
// ============================================================================
namespace {

// Basic = self-contained primitives (rng, arithmetic, NTT, encryption);
// Unit = PIR building-block algorithms composed from those primitives.
enum class Cat { Basic, Unit, E2E, Bench, Sweep, Tool };

const char *cat_name(Cat c) {
  switch (c) {
    case Cat::Basic: return "basic";
    case Cat::Unit:  return "unit";
    case Cat::E2E:   return "e2e";
    case Cat::Bench: return "bench";
    case Cat::Sweep: return "sweep";
    case Cat::Tool:  return "tool";
  }
  return "?";
}

struct TestInfo {
  const char *name;
  void (PirTest::*fn)();
  Cat cat;
  const char *desc;
};

// clang-format off
const std::vector<TestInfo> registry = {
  // ---- basic: primitives (config-independent) ----
  {"utils_arith",    &PirTest::test_utils_arith,      Cat::Basic, "integer/poly arithmetic helpers"},
  {"barrett",        &PirTest::test_barrett,          Cat::Basic, "Barrett modular reduction"},
  {"csprng",         &PirTest::test_csprng,           Cat::Basic, "ChaCha20 CSPRNG: deterministic reproducibility + domain separation"},
  {"hexl_ntt",       &PirTest::test_hexl_ntt,         Cat::Basic, "HEXL NTT round-trip"},
  {"rlwe_enc",       &PirTest::test_rlwe_enc,         Cat::Basic, "RLWE encrypt/decrypt"},
  {"lwe",            &PirTest::test_lwe,              Cat::Basic, "LWE encrypt/decrypt (the first dimension)"},
  {"packing_inspiring",&PirTest::test_packing_inspiring, Cat::Bench, "LWE->RLWE flat-trace 2-key a/b pack (InspiRING)"},
  {"packing_halving", &PirTest::test_packing_halving,  Cat::Bench, "CDKS pack with halving (MS-PackLWEs) at one digit vs InspiRING"},
  {"packing_decrypt", &PirTest::test_packing_decrypt,  Cat::Basic, "PivotPack, CDKS and InspiRING decrypt every slot (random seed)"},
  {"selector_compare", &PirTest::test_selector_compare, Cat::Bench, "CMux selectors: derived (packed query) vs fresh (client RGSWs); grid points are PivotPIR operating points"},
  {"noise_sampling", &PirTest::test_noise_sampling,   Cat::Basic, "Gaussian noise sampler"},
  {"bfv",            &PirTest::test_bfv,              Cat::Basic, "BFV add / plaintext-mult"},

  // ---- unit: core algorithms (mostly config-independent) ----
  {"ext_prod",       &PirTest::test_external_product, Cat::Unit, "RGSW x RLWE external product"},
  {"cmux",   &PirTest::test_cmux,     Cat::Unit, "RGSW mux(bit, a, b) selector"},
  {"bv_ks",          &PirTest::test_bv_keyswitch,     Cat::Unit, "BV galois key-switch"},
  {"mod_switch",     &PirTest::test_mod_switch,       Cat::Unit, "modulus switching round-trip"},
  {"expand_g_sweep", &PirTest::test_expand_g_sweep,   Cat::Sweep, "one-root expansion time per (tree height, generator count)"},
  {"decomp",         &PirTest::test_decomp,           Cat::Unit, "gadget decomposition: exact + approximate + reconstruction round trips"},
  {"conversion",            &PirTest::test_conversion,              Cat::Unit, "RLWE->RGSW conversion: RLev(m) -> RGSW(m) -> external product with BFV(1) recovers m"},
  {"mhks_split",      &PirTest::test_mhks_split,        Cat::Unit, "MHKS a/b-separated key-switch == combined (bit-exact)"},
  {"mhks_rotkey",     &PirTest::test_mhks_rotkey,       Cat::Unit, "MHKS rotate-key (WhisPIR) b-side == chain b-side (bit-exact)"},
  {"compress_expand_roundtrip", &PirTest::test_compress_expand_roundtrip, Cat::Unit, "pack constants -> expand -> recover each leaf constant"},
  {"fresh_secret",   &PirTest::test_fresh_secret,     Cat::Unit, "double-stateless: fresh secret hides equal queries, reuse exposes them"},

  // ---- e2e: full PIR, config-specific ----
  {"lwe_bench",   &PirTest::test_lwe_bench,     Cat::Bench, "PivotPIR end to end at --db_size_mb: per-stage timings, every run decrypted"},
  {"pivotpir_e2e", &PirTest::test_pivotpir_e2e, Cat::E2E, "PivotPIR through the library, PivotPack and InspiRING: queries and updates decode (random seed)"},
  {"update_bench",   &PirTest::test_update_bench,     Cat::Bench, "InspiRING offline start-to-finish + single-entry update (bit-exact check)"},
  {"pivotpack_update_bench", &PirTest::test_pivotpack_update_bench, Cat::Bench, "PivotPIR (PivotPack) updates: one entry and random fractions, bit-exact gate"},

  // ---- sweep: parameter selection (config-specific) ----
  {"pivotpack_pair_sweep", &PirTest::test_pivotpack_pair_sweep, Cat::Sweep, "rank PivotPack's generator pairs {5, g} by key switches and path hops"},
  {"pack_pl_sweep",   &PirTest::test_pack_pl_sweep,     Cat::Sweep, "p-ell tradeoff: measured pack noise/time -> ell_min(p) staircase + cost/raw-bit"},

  // ---- tool: calculators / info (no asserts) ----
  {"cpu_info",       &PirTest::print_cpu_info,        Cat::Tool, "CPU / feature info"},
};
// clang-format on

const TestInfo *find_test(const std::string &name) {
  for (const auto &t : registry)
    if (name == t.name) return &t;
  return nullptr;
}

void print_banner(const TestInfo &t) {
  std::cout << "\n[" << cat_name(t.cat) << "] " << t.name << " — " << t.desc << "\n";
}

void print_catalog() {
  // Pad every name to the longest one so the descriptions line up.
  size_t name_width = 0;
  for (const auto &t : registry) name_width = std::max(name_width, std::strlen(t.name));
  std::cout << "\nTest catalog  (run: --test <name> | --test <group> | --test all | --test list)\n";
  for (Cat c : {Cat::Basic, Cat::Unit, Cat::E2E, Cat::Bench, Cat::Sweep, Cat::Tool}) {
    std::cout << "\n" << cat_name(c) << ":\n";
    for (const auto &t : registry) {
      if (t.cat != c) continue;
      std::cout << "  " << t.name;
      for (size_t i = std::strlen(t.name); i < name_width + 1; ++i) std::cout << ' ';
      std::cout << t.desc << "\n";
    }
  }
  std::cout << "\ngroups: basic  unit  e2e  bench  sweep  tool  all (= basic unit e2e)  list\n";
}

}  // namespace

void PirTest::run_all() {
  // CI suite: the basic, unit and end-to-end tests. Benches, sweeps and tools
  // build large databases or sweep parameters; they run only by name or group.
  num_experiments = 2;
  for (const auto &t : registry) {
    if (t.cat == Cat::Tool || t.cat == Cat::Sweep || t.cat == Cat::Bench) continue;
    std::cout << "\n========== " << t.name << " ==========" << std::endl;
    try {
      (this->*t.fn)();
    } catch (const std::exception &e) {
      // A top-level throw is counted in files_threw only; it did not run as a
      // sub-case, so the run/failed pair must stay untouched to keep the
      // sub-case pass count correct. main() checks both counters.
      ++g_test_tally.files_threw;
      std::cout << "  [FAIL] " << t.name << " threw: " << e.what() << std::endl;
    }
  }
  const int passed = g_test_tally.run - g_test_tally.failed;
  std::cout << "\n==================== SUMMARY ====================\n"
            << "sub-cases: " << passed << "/" << g_test_tally.run << " passed";
  if (g_test_tally.failed) std::cout << "   (" << g_test_tally.failed << " FAILED)";
  std::cout << "\nfiles that threw at top level: " << g_test_tally.files_threw << "\n"
            << (g_test_tally.failed == 0 && g_test_tally.files_threw == 0
                    ? "ALL TESTS PASSED"
                    : "*** THERE WERE FAILURES ***")
            << std::endl;
}

void PirTest::run_test(const std::string &test_name) {
  if (test_name == "all")  { run_all(); return; }
  if (test_name == "list") { print_catalog(); return; }

  // Group runners: --test basic | unit | e2e | bench | sweep | tool.
  for (Cat c : {Cat::Basic, Cat::Unit, Cat::E2E, Cat::Bench, Cat::Sweep, Cat::Tool}) {
    if (test_name != cat_name(c)) continue;
    for (const auto &t : registry) {
      if (t.cat != c) continue;
      print_banner(t);
      (this->*t.fn)();
    }
    return;
  }

  if (const TestInfo *t = find_test(test_name)) {
    print_banner(*t);
    (this->*t->fn)();
    return;
  }
  // One error path only: the throw carries the message; main() prints it.
  print_catalog();
  throw std::runtime_error("unknown test: " + test_name);
}
