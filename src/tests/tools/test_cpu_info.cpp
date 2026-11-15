#include "tests.h"
#include <fstream>
#include <thread>

void PirTest::print_cpu_info() {
  print_func_name(__FUNCTION__);

  PRINT_BAR;
  BENCH_PRINT("CPU Information:");
  PRINT_BAR;

  // Model and vendor from /proc/cpuinfo; the logical CPU count comes from the
  // standard library (counting "processor" lines here would stop at the first
  // "model name" match).
  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  std::string model_name;
  std::string vendor_id;
  if (cpuinfo.is_open()) {
    while (std::getline(cpuinfo, line)) {
      if (line.find("vendor_id") != std::string::npos && vendor_id.empty()) {
        vendor_id = line.substr(line.find(":") + 2);
      }
      if (line.find("model name") != std::string::npos) {
        model_name = line.substr(line.find(":") + 2);
        break;
      }
    }
    cpuinfo.close();
  }

  BENCH_PRINT("Vendor ID: " << vendor_id);
  BENCH_PRINT("Model Name: " << model_name);
  BENCH_PRINT("Logical CPU Count: " << std::thread::hardware_concurrency());

  // Shell out for the remaining details; report a failed command instead of
  // silently printing nothing.
  auto run = [](const char *cmd) {
    if (system(cmd) != 0) BENCH_PRINT("  (command failed: " << cmd << ")");
  };

  BENCH_PRINT("\nDetailed CPU Information:");
  run("lscpu | grep -E 'Model name|Architecture|CPU op-mode|Thread|Core|Socket|NUMA|L1d|L1i|L2|L3'");

  BENCH_PRINT("\nMemory Information:");
  run("free -h");

  // The instruction sets the kernels depend on (AVX-512 integer/IFMA paths).
  // grep exits nonzero when nothing matches, so that case gets its own line.
  BENCH_PRINT("\nRelevant CPU Flags (avx512f / avx512dq / avx512ifma / vaes):");
  if (system("lscpu | tr ' ' '\\n' | grep -xE 'avx512f|avx512dq|avx512ifma|vaes' | sort -u") != 0)
    BENCH_PRINT("  (none present)");

  PRINT_BAR;
}
