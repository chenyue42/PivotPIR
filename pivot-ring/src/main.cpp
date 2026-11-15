// PivotRing --test NAME [--db_size_mb N] [--experiments N] [--warmup N] [--seed N]
//
//   kernels      the first-dimension kernel against a wide-integer reference
//   end_to_end   queries on small databases
//   updates      updated servers against rebuilt ones
//   all          the three tests above
//   ring_bench   end-to-end timings at --db_size_mb (default 32)
#include "tests/tests.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char **argv) {
  Options opt;
  std::string test = "all";
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> const char * {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", arg.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--test") test = value();
    else if (arg == "--db_size_mb") opt.db_size_mb = std::strtoull(value(), nullptr, 10);
    else if (arg == "--experiments") opt.experiments = std::strtoull(value(), nullptr, 10);
    else if (arg == "--warmup") opt.warmup = std::strtoull(value(), nullptr, 10);
    else if (arg == "--seed") opt.seed = std::strtoull(value(), nullptr, 10);
    else {
      std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
      return 2;
    }
  }
  if (test == "kernels") return test_kernels(opt);
  if (test == "end_to_end") return test_end_to_end(opt);
  if (test == "updates") return test_updates(opt);
  if (test == "ring_bench") return ring_bench(opt);
  if (test == "all") return test_kernels(opt) + test_end_to_end(opt) + test_updates(opt);
  std::fprintf(stderr, "unknown test %s\n", test.c_str());
  return 2;
}
