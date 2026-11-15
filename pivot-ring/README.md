# Pivot-Ring

Pivot-Ring is the ring variant of PivotPIR: a single-server PIR scheme in which the server keeps nothing per client and every request carries its own keys. Its first dimension is a product of the database with expanded ring ciphertexts, where PivotPIR scans with an LWE vector and packs the result. This directory holds only the ring-specific code. Everything else comes from the PivotPIR library at the top of the repository, which is used unmodified.

This is research code. Do not use it in production.

## Protocol

A database is a matrix of polynomials. One polynomial holds 2048 entries of 12 bits and is one record.

| step | who | what |
|---|---|---|
| query | client | a few compressed ciphertexts (the one-hot vector of the first dimension and the fold selectors), one MHKS expansion key, the conversion key |
| expand | server | compressed ciphertexts to one ciphertext per leaf |
| convert | server | selector leaves to one RGSW ciphertext per fold level |
| first dimension | server | for every row, the sum over the columns of (database polynomial) times (one-hot leaf) |
| fold | server | CMux tree over the rows |
| modulus switch | server | to the response modulus |

The masks of the compressed query and of the expansion key come from public seeds. The mask side of the expansion and of the first dimension therefore does not depend on the query. The server computes it once per database, and online it works on the body side only. A changed record changes one stored polynomial and the mask of one row.

## Layout

```
../src/                the PivotPIR library
src/ring_params.h      Pivot-Ring's parameters: tree height, roots, gadgets
src/ring_shape.h       the shape of a database and its planner
src/ring_kernels.*     the first-dimension matrix-vector kernel
src/pivot_ring.h       request, client and server
src/client.cpp         query generation and decoding
src/server.cpp         setup, the online stages, updates
src/tests/             tests and the benchmark
tools/noise_model.py   the response noise as a sum of terms, and a parameter search
```

The ring (degree, ciphertext modulus, error width, secret), the plaintext modulus and the response modulus are those of PivotPIR's `params.h`, so both schemes have the same security level. `src/ring_params.h` holds what Pivot-Ring chooses itself.

## Build and run

HEXL must be built for the machine that runs the binary. `scripts/get_hexl.sh`, at the top of the repository, builds it into `third_party/hexl`, where the build looks first. For an existing installation pass `-DHEXL_DIR=<prefix>/lib/cmake/hexl-1.2.6` to `cmake`. The commands below run in this directory.

```
../scripts/get_hexl.sh                                # once
cmake -S . -B build
make -C build -j
build/PivotRing --test all                            # kernel, end-to-end and update tests
build/PivotRing --test ring_bench --db_size_mb 1024   # timings; every answer is checked
python3 tools/noise_model.py                          # the noise budget of the current parameters
python3 tools/noise_model.py --search                 # leaner parameter sets
```

`ring_bench` prints the offline and online stage times, the request and response sizes, the measured response noise with its failure bound, and the time of one changed entry and one changed record. Its last line is `BENCH-JSON` for table scripts.

The first dimension reads the whole stored database once per query, and its time is the time of that read. `ring_bench` therefore also prints the share of its memory that is on the NUMA node of its core. When that node is full, the kernel places the database on another node and the read is slower. For a benchmark, pin the process to a core on the node with the most free memory and check the printed share.

## Results

One core of a Xeon Platinum 8358 with AVX-512, on a node with no other job, with all of the process's memory on the core's NUMA node. One warmup and five measured queries per run, every answer checked. The 1 GiB column is the mean of two runs.

| | 1 GiB | 8 GiB |
|---|---|---|
| records of 3,072 bytes | 349,920 | 2,796,528 |
| first dimension, rows | 480, 729 | 464, 6,027 |
| request | 150 KB (query 30 + keys 120) | 150 KB |
| response | 11 KB | 11 KB |
| offline: encode the database | 7.1 s | 55.2 s |
| offline: mask side of expansion and first dimension | 0.7 s | 3.7 s |
| online: expand | 45 ms | 47 ms |
| online: convert | 1.4 ms | 1.7 ms |
| online: first dimension | 427 ms | 3,437 ms |
| online: fold | 64 ms | 559 ms |
| online: server total | 537 ms (1,908 MiB/s) | 4,045 ms (2,026 MiB/s) |
| client: query and decode | 1.5 ms | 1.8 ms |
| failure probability, from the measured noise | below $2^{-143}$ | below $2^{-131}$ |
| update: one entry, one record | 0.23 ms, 0.19 ms | 0.62 ms, 1.02 ms |
| server memory: database, tables | 5.3 GiB, 0.2 GiB | 42.7 GiB, 0.3 GiB |

The first dimension reads the stored database at about 12.5 GiB/s, which is the rate of a plain read of that memory on this machine. The stored database is 5.3 times the raw data, because a coefficient in NTT form takes two 32-bit words for 12 bits of data.

The first dimension is bound by memory bandwidth, so on a shared node its time depends on what the other jobs do. Runs of the same binary on shared nodes took between 3,100 and 4,600 ms for the first dimension at 8 GiB.

## Parameters

A query has up to `num_roots * 2^tree_height` leaves. The planner gives the first dimension as many of them as the fold selectors leave. The gadgets are chosen with `tools/noise_model.py` so that the failure probability of a query stays below $2^{-40}$ with margin at 1 GiB and at 8 GiB; `ring_bench` measures the noise and prints the same bound.

The request is `num_roots` query polynomials, one key row per digit of the expansion key and one per digit of the conversion key, each 15 KB. The set in `src/ring_params.h` has ten of them, 150 KB, and is the fastest set of that size. `tools/noise_model.py --search` lists the neighbours:

| request | expansion key | conversion | fold | what changes |
|---|---|---|---|---|
| 135 KB | (5, 10) | (2, 21) | (4, 6) | one key row less; the leaves are noisier, so the fold needs four digits, which costs a third more fold time and 16 columns of the first dimension |
| 150 KB | (6, 9) | (2, 21) | (3, 8) | the set in use |
| 195 KB | (8, 7) | (3, 16) | (2, 11) | the smallest request that allows a fold with two digits |

One root instead of two saves a polynomial but halves the first dimension, which doubles the rows the fold has to go through.

The 135 KB and the 150 KB sets were measured in alternating runs on the same core of a shared node:

| | 135 KB | 150 KB |
|---|---|---|
| expand, 1 GiB and 8 GiB | 40 ms, 40 ms | 46 ms, 48 ms |
| fold, 1 GiB and 8 GiB | 97 ms, 793 ms | 73 ms, 617 ms |
| server total, 1 GiB | 544 ms | 525 ms |
| server total, 8 GiB | 4,178 ms | 3,996 ms |
| failure probability, 8 GiB | below $2^{-63}$ | below $2^{-131}$ |

The larger set answers 3 to 4 percent faster. The first dimension takes the same time with both.
