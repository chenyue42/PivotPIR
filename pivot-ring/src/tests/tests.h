#pragma once
// Tests and the benchmark of Pivot-Ring. Each returns 0 on success.
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

struct Options {
  size_t db_size_mb = 32;   // raw database size for the benchmark
  size_t experiments = 5;   // measured queries
  size_t warmup = 1;        // untimed queries before them
  uint64_t seed = 2026;     // database contents
};

// The first-dimension kernel against a wide-integer reference.
int test_kernels(const Options &opt);
// Queries on small databases decrypt to the right record.
int test_end_to_end(const Options &opt);
// Updated servers equal servers built from the changed database.
int test_updates(const Options &opt);
// End-to-end timings at --db_size_mb, every answer checked.
int ring_bench(const Options &opt);

// A database of `entries` values below p, deterministic in the seed.
std::vector<uint16_t> random_database(size_t entries, uint64_t p, uint64_t seed);

inline double ms_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
      .count();
}
