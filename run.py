#!/usr/bin/env python3
"""Build PivotPIR with CMake and run one test, group or the whole suite.

  python3 run.py -t list            # print the test catalog
  python3 run.py -t all             # the CI suite
  python3 run.py -t lwe_bench -d 1024 --fst_dim 30720
"""
import argparse
import os
import subprocess

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(PROJECT_DIR, "build")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
BINARY = os.path.join(BUILD_DIR, "PivotPIR")


def build(build_type: str, jobs: int, portable: bool = False):
    """Configure and build with the given CMake build type.

    portable=True builds without any AVX (baseline x86-64), exercising every
    scalar fallback. The flag is passed on every configure so the CMake cache
    never keeps a stale value.
    """
    os.makedirs(BUILD_DIR, exist_ok=True)
    subprocess.run(["cmake", f"-DCMAKE_BUILD_TYPE={build_type}",
                    f"-DNOAVX={'ON' if portable else 'OFF'}", PROJECT_DIR],
                   cwd=BUILD_DIR, check=True)
    subprocess.run(["make", f"-j{jobs}"], cwd=BUILD_DIR, check=True)


def main():
    parser = argparse.ArgumentParser(description="Build & run PivotPIR")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Build in Debug mode (enables DEBUG_PRINT)")
    parser.add_argument("-t", "--test", default="lwe_bench",
                        help="Test, group, or 'list'/'all' (default: lwe_bench). "
                             "Groups: basic, unit, e2e, sweep, tool.")
    parser.add_argument("-o", "--output", metavar="FILE",
                        help="Write results to FILE (a bare name goes to outputs/)")
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count(),
                        help="Parallel make jobs (default: all cores)")
    parser.add_argument("-n", "--experiments", type=int, default=10,
                        help="Measured repetitions (default: 10)")
    parser.add_argument("-w", "--warmup", type=int, default=3,
                        help="Warmup repetitions, not measured (default: 3)")
    parser.add_argument("-d", "--db_size_mb", type=int, default=None,
                        help="Database size in MB for the end-to-end tests (default 128)")
    parser.add_argument("--fst_dim", type=int, default=None,
                        help="First-dimension width M (default 16384)")
    parser.add_argument("--seed", type=int, default=None,
                        help="RNG seed for the tests that print one")
    parser.add_argument("--build-only", action="store_true", help="Build without running")
    parser.add_argument("--portable", action="store_true",
                        help="Build without any AVX (baseline x86-64)")
    args = parser.parse_args()

    build("Debug" if args.verbose else "Benchmark", args.jobs, portable=args.portable)
    if args.build_only:
        return

    run_cmd = [BINARY, "--test", args.test,
               "--experiments", str(args.experiments), "--warmup", str(args.warmup)]
    for flag in ("db_size_mb", "fst_dim", "seed"):
        if getattr(args, flag) is not None:
            run_cmd += [f"--{flag}", str(getattr(args, flag))]

    output_file = None
    if args.output:
        path = args.output
        if "/" not in path:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            path = os.path.join(OUTPUT_DIR, path)
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        output_file = open(path, "w")
        print(f"Writing output to {path}")
    try:
        subprocess.run(run_cmd, cwd=BUILD_DIR, check=True, stdout=output_file)
    finally:
        if output_file:
            output_file.close()


if __name__ == "__main__":
    main()
