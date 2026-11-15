#pragma once

#include "csprng.h"
#include "rgsw.h"
#include "pir.h"
#include "reference.h"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#define BENCH_PRINT(s) std::cout << s << std::endl;
#define PRINT_BAR                                                              \
  BENCH_PRINT("==============================================================" \
              "================");
// Stopwatch: STOPWATCH(t0); ...work...; ELAPSED_MS(t0) is the milliseconds
// since t0, MS_BETWEEN(t0, t1) the milliseconds between two points.
#define STOPWATCH(t) auto t = std::chrono::steady_clock::now()
#define ELAPSED_MS(t) \
  (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - (t)).count())
#define MS_BETWEEN(t_from, t_to) \
  (std::chrono::duration<double, std::milli>((t_to) - (t_from)).count())

inline void print_func_name(std::string func_name) {
  PRINT_BAR;
  #ifdef _DEBUG
    std::cout << "                    "<< func_name << "(Debug build)" << std::endl;
  #endif
  #ifdef _BENCHMARK
    std::cout << "                    "<< func_name << "(Benchmark build)" << std::endl;
  #endif
  PRINT_BAR;
}



// ===========================================================================
// Lightweight test harness
// ---------------------------------------------------------------------------
// Each test file is a PirTest method. Inside it, wrap small independent checks
// in run_case("description", [&]{ ... }) and assert with CHECK(cond, "msg").
//   - CHECK throws TestFailure (with file:line) when cond is false.
//   - run_case runs one labeled sub-case, catches a failure so sibling cases in
//     the same file still run, prints [PASS]/[FAIL], and records it in the
//     per-process tally.
//   - `--test all` runs every correctness test; main() returns non-zero if any
//     sub-case failed (so a regression actually fails CI, not just prints red).
// A test may also CHECK at top level (outside run_case); main()/run_all() catch
// that throw and count the whole file as failed.
// ===========================================================================
struct TestFailure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

#define CHECK(cond, msg)                                                        \
  do {                                                                          \
    if (!(cond))                                                                \
      throw TestFailure(std::string(__FILE__ ":") + std::to_string(__LINE__) +  \
                        ": CHECK(" #cond ") failed -- " + (msg));               \
  } while (0)

// run/failed count run_case sub-cases; files_threw counts test files that threw
// at top level (outside any run_case), kept separate so the sub-case pass count
// stays correct. main() exits non-zero if either failure counter is positive.
struct TestTally { int run = 0; int failed = 0; int files_threw = 0; };
extern TestTally g_test_tally;  // defined in run_test.cpp

// Run one labeled sub-case; returns true on pass. Catches std::exception so the
// remaining sub-cases in the same test still execute.
template <typename Fn>
inline bool run_case(const std::string &name, Fn &&body) {
  ++g_test_tally.run;
  try {
    std::forward<Fn>(body)();
    std::cout << "  [PASS] " << name << std::endl;
    return true;
  } catch (const std::exception &e) {
    ++g_test_tally.failed;
    std::cout << "  [FAIL] " << name << "\n         " << e.what() << std::endl;
    return false;
  }
}

class PirTest {
  public:
    // Timing repetitions for the benches. main() overwrites this with
    // --experiments + --warmup; the value here only applies when a PirTest is
    // constructed directly. run_all() lowers it to keep the CI suite cheap.
    size_t num_experiments = 10;
    // Leading repetitions discarded from averages (--warmup). num_experiments
    // above INCLUDES these; benches that average by hand subtract it.
    size_t warmup = 0;
    size_t db_size_mb = 128;  // overridable via --db_size_mb (used by the e2e benches)
    size_t fst_dim = 16384;                    // first-dimension width M (--fst_dim)
    uint64_t seed = 0;           // --seed: RNG seed for the tests (0 = the test's own choice)

    // The RNG seed a test runs with: --seed if given, else `fallback`, else a
    // fresh random seed. Printed, so a failing run can be repeated with --seed.
    uint64_t pick_seed(uint64_t fallback) const {
      uint64_t s = seed ? seed : fallback;
      if (s == 0) {
        rng::Csprng os = rng::Csprng::from_os();
        while (s == 0) s = os();
      }
      std::cout << "  seed " << s << " (rerun with --seed " << s << ")" << std::endl;
      return s;
    }

    void run_test(const std::string &test_name);
    // Run every correctness test in sequence and print a pass/fail summary.
    // Invoked by `--test all`. Each test is isolated (a throw fails only that
    // file); the per-process tally drives main()'s exit code.
    void run_all();

    // ======================== BFV tests ========================
    void test_bfv();

    // ======================== GSW tests ========================
    void test_external_product();
    void test_cmux();
    void test_expand_g_sweep();


    // ======================== System Information ========================
    void print_cpu_info();

    // ======================== Other tests ========================
    void test_mod_switch();
    void test_bv_keyswitch();
    void test_hexl_ntt();
    void test_utils_arith();
    void test_noise_sampling();
    void test_rlwe_enc();
    void test_lwe();
    // PivotPIR bench: full data path at --db_size_mb, per-stage timings.
    void test_lwe_bench();
    // PivotPIR through the library entry points: queries and updates decode.
    void test_pivotpir_e2e();
    // InspiRING baseline: offline start-to-finish and single-entry update
    // cost; the incremental update is checked bit-exact against a rebuild.
    void test_update_bench();
    void test_pivotpack_update_bench();
    void test_packing_inspiring();
    // p-ell tradeoff experiment: measured pack noise/time per gadget length ->
    // derived ell_min(p) staircase + cost-per-raw-bit; machine-checks the
    // "largest p that still packs at ell=1" claim (paper experiment).
    void test_pack_pl_sweep();
    void test_pivotpack_pair_sweep();
    // CDKS pack with Lee-Yoon halving at one digit vs InspiRING (experiment).
    void test_packing_halving();
    // Every packing of the paper's packing table decrypts every slot (random seed).
    void test_packing_decrypt();
    // Oblivious slot-selective merge: RGSW-offset rotation + stride projection
    // + interleave; wanted values exact, junk zeroed, budget measured.
    void test_selector_compare();
    // Double-stateless unlinkability: a fresh secret separates equal queries,
    // reusing one leaves only fresh noise between their transmitted halves.
    void test_fresh_secret();
    // Cryptographic RNG: deterministic reproducibility + domain separation.
    void test_csprng();
    void test_barrett();
    // Gadget decomposition, exact and approximate: single-value base sweep,
    // digit/gadget order convention, fold-site poly round trip, and the
    // KS-site (params::key_switch) signed decomposition, all with no external-product
    // noise accumulation.
    void test_decomp();
    // RLWE->RGSW conversion: RLev(m) -> RGSW(m) via the conversion key, then an
    // external product with BFV(1) must recover m; prints the per-stage
    // noise budgets so the conversion's noise cost is visible.
    void test_conversion();

    // MHKS online-precompute: a/b-separated key-switch is bit-exact vs combined.
    void test_mhks_split();
    // MHKS "rotate the key" (WhisPIR Alg 2/3): rotate-key b-side == chain b-side.
    void test_mhks_rotkey();
    // Expansion round trip: pack constants, expand, recover each leaf's constant.
    void test_compress_expand_roundtrip();

};
