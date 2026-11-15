#!/usr/bin/env python3
"""Make Intel HEXL v1.2.6 compile on a non-x86 host (e.g. Apple Silicon).

HEXL's kernels already select their scalar fallbacks with `#ifdef HEXL_HAS_AVX512*`,
but two things are still x86-only at *compile* time and break the build on ARM:

  1. the AVX-512 sources include <immintrin.h> unconditionally;
  2. util/cpu-features.hpp includes cpuinfo_x86.h and calls GetX86Info().

This script guards both on the target architecture. Idempotent: files already
carrying the PIVOTPIR_ARCH_GUARD marker are left alone.

Usage: python3 tools/patch_hexl_arm.py <path-to-hexl-source-tree>
"""

import sys
from pathlib import Path

MARKER = "PIVOTPIR_ARCH_GUARD"
IS_X86 = ("#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \\\n"
          "    defined(_M_IX86)\n")

IMMINTRIN_FILES = [
    "hexl/eltwise/eltwise-cmp-add-avx512.cpp",
    "hexl/eltwise/eltwise-sub-mod-avx512.cpp",
    "hexl/eltwise/eltwise-mult-mod-avx512ifma.cpp",
    "hexl/eltwise/eltwise-cmp-sub-mod-avx512.hpp",
    "hexl/ntt/inv-ntt-avx512.cpp",
    "hexl/eltwise/eltwise-fma-mod-avx512.cpp",
    "hexl/eltwise/eltwise-add-mod-avx512.cpp",
    "hexl/eltwise/eltwise-mult-mod-avx512dq.cpp",
    "hexl/ntt/ntt-avx512-util.hpp",
    "hexl/util/avx512-util.hpp",
]

CPU_FEATURES_OLD = '''#include "cpuinfo_x86.h"  // NOLINT(build/include_subdir)
'''

CPU_FEATURES_NEW = f'''// {MARKER}: x86 CPU detection is unavailable on non-x86 targets
{IS_X86}#define HEXL_CPU_IS_X86 1
#include "cpuinfo_x86.h"  // NOLINT(build/include_subdir)
#endif
'''

FEATURES_OLD = """static const cpu_features::X86Features features =
    cpu_features::GetX86Info().features;

static const bool has_avx512dq = features.avx512f && features.avx512dq &&
                                 features.avx512vl && !disable_avx512dq;

static const bool has_avx512ifma = features.avx512ifma && !disable_avx512ifma;

static const bool has_avx512vbmi2 =
    features.avx512vbmi2 && !disable_avx512vbmi2;
"""

FEATURES_NEW = """#ifdef HEXL_CPU_IS_X86

static const cpu_features::X86Features features =
    cpu_features::GetX86Info().features;

static const bool has_avx512dq = features.avx512f && features.avx512dq &&
                                 features.avx512vl && !disable_avx512dq;

static const bool has_avx512ifma = features.avx512ifma && !disable_avx512ifma;

static const bool has_avx512vbmi2 =
    features.avx512vbmi2 && !disable_avx512vbmi2;

#else

static const bool has_avx512dq = false;
static const bool has_avx512ifma = false;
static const bool has_avx512vbmi2 = false;

#endif
"""


def patch(path, old, new, what):
    text = path.read_text()
    if MARKER in text:
        print(f"  [skip] {path.name}: already patched")
        return
    if old not in text:
        sys.exit(f"error: {path}: expected {what} not found (unexpected HEXL version?)")
    path.write_text(text.replace(old, new, 1))
    print(f"  [ok]   {path.name}: {what}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1]).resolve()
    if not (root / "hexl" / "util" / "cpu-features.hpp").is_file():
        sys.exit(f"error: {root} does not look like a HEXL source tree")

    print(f"patching HEXL at {root}")
    for rel in IMMINTRIN_FILES:
        patch(root / rel, "#include <immintrin.h>\n",
              f"// {MARKER}: x86-only intrinsics header\n"
              f"{IS_X86}#include <immintrin.h>\n#endif\n",
              "guarded <immintrin.h>")

    cpu = root / "hexl" / "util" / "cpu-features.hpp"
    text = cpu.read_text()
    if MARKER in text:
        print(f"  [skip] {cpu.name}: already patched")
    else:
        if CPU_FEATURES_OLD not in text or FEATURES_OLD not in text:
            sys.exit(f"error: {cpu}: unexpected contents (unexpected HEXL version?)")
        cpu.write_text(text.replace(CPU_FEATURES_OLD, CPU_FEATURES_NEW, 1)
                           .replace(FEATURES_OLD, FEATURES_NEW, 1))
        print(f"  [ok]   {cpu.name}: guarded x86 CPU detection")
    print("done")


if __name__ == "__main__":
    main()
