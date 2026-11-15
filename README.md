# PivotPIR

> **WARNING:** This repository is research code. Do not use it in production directly.

Single-server private information retrieval (PIR) that is doubly stateless: the server keeps no per-client state, and the client keeps no state between queries. Every request carries fresh keys, and the server's only stored work is per-database preprocessing.

One query runs these stages:

1. **Client.** It builds the LWE query vector for the first dimension, one compressed RLWE ciphertext for the fold selectors, and fresh keys: one expansion key (MHKS), one conversion key $K_{\mathrm{conv}}$ and two PivotPack keys.
2. **First dimension.** The server multiplies the squished database by the query vector (SimplePIR style). The output is one LWE ciphertext per database row.
3. **PivotPack.** The server packs each block of $\gamma$ LWE ciphertexts into one RLWE ciphertext.
4. **Expansion and conversion.** The server expands the compressed selector ciphertext with multi-hop key switching (MHKS) and converts the result to RGSW selectors.
5. **Fold.** A binary CMux tree selects the client's block.
6. **Response.** The server switches the survivor to a small modulus. The client decrypts it.

The per-database preprocessing is the hint $D \cdot A$, the PivotPack tables and the expansion's mask side. A changed entry patches one hint row and the PivotPack rows on one leaf's path.

## Paper names in the code

| paper | code |
|---|---|
| PivotPIR | the whole repository; parameters and public seeds in `src/includes/params.h` |
| PivotPack | `packing_pivotpack.{h,cpp}`: `gen_pivotpack_keys`, `pivotpack_offline`, `pivotpack_online`, `pivotpack_update_leaf` |
| MHKS (multi-hop key switching) | `bv_keyswitch.{h,cpp}`: a key set with `chained = true`, `mhks_shortest_chain` |
| expansion generator $1 + n/2^{h-1}$ | `bvks::expansion_generator` |
| $K_{\mathrm{conv}}$, RLWE-to-RGSW conversion | `gen_conv_key`, `rlwe_to_rgsw`, gadget `params::conversion` |
| fold (CMux tree) | `cmux`, gadget `params::fold` |
| $M$, first-dimension width | `M` in the code, `--fst_dim` on the command line |
| $\gamma$, rows per packing block | `gamma` |
| $\tau_\alpha$ | `alpha` |
| InspiRING (baseline) | `packing_inspiring.{h,cpp}`, kept unchanged for comparison |

A ciphertext is $(a, b)$ with phase $b - a \cdot s$. The mask $a$ comes from public seeds wherever the server precomputes, and the functions that work on one half are named `*_a_side` and `*_b_side`. A gadget site is a pair `ELL_*`/`B_*`: `B = 0` is exact decomposition, and `B > 0` is approximate with base $2^B$ and the low bits dropped.

## Repository layout

| path | contents |
|---|---|
| `src/lib/` | the protocol (`pivotpir.cpp`) and the primitives (table below) |
| `src/includes/` | all headers; parameters and public seeds in `params.h` |
| `src/tests/` | `basic/` `unit/` `e2e/` `sweep/` `tools/`, registered in `src/tests/run_test.cpp`; `tests.h` (the harness) and `reference.{h,cpp}` (slow reference versions of library kernels) |
| `tools/` | `mhks_gens.py` (expansion generator search), `noise_estimator.py`, `security_estimate.py` |
| `experiments/` | scripts behind the paper's generator-sweep figure |
| `pivot-ring/` | Pivot-Ring, the ring variant, built on the library above; see `pivot-ring/README.md` |
| `scripts/` | `get_hexl.sh`, which builds Intel HEXL into `third_party/hexl` |

| primitive | file |
|---|---|
| RLWE ciphertexts, samplers, noise budget, modulus switch | `rlwe.cpp` |
| NTT, automorphisms (coefficient and NTT form), negacyclic shift | `poly.cpp` |
| modular arithmetic, Barrett reduction, NTT-friendly primes | `arith.{h,cpp}` |
| RGSW and RLev, external product, `rlwe_to_rgsw`, `cmux`, $K_{\mathrm{conv}}$ | `rgsw.cpp` |
| gadget decomposition (exact and approximate) | `gadget.cpp` |
| key switching and MHKS chains | `bv_keyswitch.cpp` |
| query compression and the expansion tree | `compress_expand.cpp` |
| LWE ciphertexts | `lwe.cpp` |
| the first dimension: query, hint, squished database, scan | `first_dim.cpp` |
| PivotPack | `packing_pivotpack.cpp` |
| InspiRING (baseline) | `packing_inspiring.cpp` |
| residue-plane kernels shared by both packings | `limb_planes.cpp` |
| parameters and moduli | `pir.cpp`, `params.h` |

The protocol itself is `src/includes/pivotpir.h`: `PivotPirClient` builds a query under a fresh secret and decodes the response, and `PivotPirServer` runs the offline setup, answers a query in named stages and updates one entry. `src/tests/e2e/test_pivotpir_e2e.cpp` is the shortest complete example.

## Building

C++20 with GCC 11.4, CMake 3.13 or later, [Intel HEXL](https://github.com/IntelLabs/hexl) 1.2 and OpenSSL's libcrypto. HEXL has C++ fallbacks for every kernel, so it also builds without AVX-512. `scripts/get_hexl.sh` builds HEXL 1.2.6 into `third_party/hexl`, where the build looks first. For an existing installation, configure once with `cmake -S . -B build -DHEXL_DIR=<prefix>/lib/cmake/hexl-1.2.6`; `run.py` keeps that setting.

```bash
scripts/get_hexl.sh                # once: Intel HEXL into third_party/hexl
python3 run.py --build-only        # CMake Benchmark build in build/
python3 run.py -t list             # the test catalog
python3 run.py -t all              # the CI suite: basic, unit, e2e (about 1 minute)
python3 run.py -t bench            # the benchmarks behind the paper's tables
python3 run.py -t lwe_bench -d 1024 --fst_dim 30720 -n 5 -w 1
```

The repository's own SIMD kernels have AVX-512, AVX2 and scalar paths. `python3 run.py --portable` builds without any AVX. The Benchmark build turns `assert` off. For a build with asserts on, configure with any other build type, for example `-DCMAKE_BUILD_TYPE=Check`.

`run.py` options: `-t` test or group (`basic`, `unit`, `e2e`, `bench`, `sweep`, `tool`, `all`, `list`), `-n` measured runs, `-w` warmup runs, `-d` database size in MB, `--fst_dim` the width $M$, `--seed` the RNG seed, `-v` Debug build, `-o` output file.

`lwe_bench` reads one environment variable, `PACK_GAMMA` (rows per packing block, $n$ by default). PivotPack's generators and gadget are in `params.h`; `--test pivotpack_pair_sweep` ranks the generator pairs.

Tests that print a seed draw it at random; rerun a failure with `--seed`. The groups `bench` and `sweep` build large databases or sweep parameters and run only by name.

## Measurement

Reference hardware is an Intel Xeon Platinum 8358 (AVX-512 with IFMA). Every timing is single-threaded and pinned to one physical core. Sizes, generator sets and noise budgets do not depend on the machine.

## Tips

- `clangd` works out of the box with the `compile_commands.json` that CMake writes.
