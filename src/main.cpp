#include "tests.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char *argv[]) {
  std::string test_name = "lwe_bench";
  size_t num_experiments = 10;
  size_t warmup = 3;
  size_t db_size_mb = 128;                    // --db_size_mb
  size_t fst_dim = 16384;                     // --fst_dim: first-dimension width M
  uint64_t seed = 0;                          // --seed: RNG seed for the tests (0 = test default)

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--test") == 0 && i + 1 < argc) {
      test_name = argv[++i];
    } else if (strcmp(argv[i], "--experiments") == 0 && i + 1 < argc) {
      num_experiments = std::atoi(argv[++i]);
    } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      warmup = std::atoi(argv[++i]);
    } else if (strcmp(argv[i], "--db_size_mb") == 0 && i + 1 < argc) {
      db_size_mb = std::atoi(argv[++i]);
    } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
      seed = std::strtoull(argv[++i], nullptr, 10);
    } else if (strcmp(argv[i], "--fst_dim") == 0 && i + 1 < argc) {
      fst_dim = std::strtoull(argv[++i], nullptr, 10);
    } else {
      std::cerr << "Unknown or malformed argument: " << argv[i] << std::endl;
      return 2;
    }
  }

  PirTest test;
  test.num_experiments = num_experiments + warmup;
  test.warmup = warmup;
  test.db_size_mb = db_size_mb;
  test.fst_dim = fst_dim;
  test.seed = seed;

  // A test fails by throwing (top-level CHECK), by recording a failed sub-case
  // in g_test_tally, or by throwing at file level inside run_all (files_threw).
  // Return non-zero in every case so a regression actually fails CI instead of
  // just printing red text.
  int rc = 0;
  try {
    test.run_test(test_name);
  } catch (const std::exception &e) {
    std::cerr << "TEST ERROR: " << e.what() << std::endl;
    rc = 1;
  }
  if (g_test_tally.failed > 0 || g_test_tally.files_threw > 0) rc = 1;
  return rc;
}