#pragma once
// PivotPIR's first dimension: an LWE matrix-vector product (SimplePIR style).
// Definitions in first_dim.cpp.
//
// The database D has `rows` rows of M entries in [0, p). The matrix A in
// Z_q^{M x n} is public and ring-structured: its M/n blocks are the negacyclic
// matrices of ring elements a_b drawn from seeds::first_dim_matrix, so row
// k = b*n + r of A is the coefficient vector of X^r * a_b mod (X^n + 1).
// Telling (A, As + e) from uniform is then Ring-LWE, the assumption the rest
// of the scheme makes.
//
//   client  query  b[k] = <A[k,:], s> + e_k + Delta * [k == col]  (M values)
//   server  hint   H[j] = sum_k D[j][k] * A[k,:]                   (offline)
//           scan   y[j] = sum_k D[j][k] * b[k]                     (online)
//
// (H[j], y[j]) is an LWE ciphertext of Delta * D[j][col]. The entries are
// centered, D[j][k] - p/2 (params::center_plaintext): the hint is built from
// centered entries and the scan subtracts (p/2) * sum_k b[k] once.
#include "lwe.h"
#include "pir.h"
#include <cstdint>
#include <vector>

// The query vector for column `col`, under the LWE secret s. A*s is M/n
// negacyclic products rev(a_b) * s (rev = the X -> X^{-1} reversal), computed
// with per-limb NTTs, so A is never materialized.
std::vector<uint64_t> fst_dim_query(const PirParams &pir_params, size_t M, const LweSk &s,
                                    size_t col, rng::Csprng &rng);

// The hint H = D*A mod q for `rows` rows of D (row-major, rows x M). Per row
// and block, the n-segment of the row times a_b in Z_q[X]/(X^n+1), with
// per-limb NTTs: about 10 NTTs of size n per row instead of M*n products.
std::vector<std::vector<uint64_t>> fst_dim_hint(const PirParams &pir_params, const uint16_t *D,
                                                 size_t rows, size_t M);

// Patch one hint row after D[j][k] changes by delta = new - old (mod q):
// H_j += delta * A[k,:], where A's row k is X^r * a_b (b = k/n, r = k%n), an
// O(n) negacyclic shift-and-scale. a_b is resampled from the seed.
void fst_dim_hint_update_entry(const PirParams &pir_params, uint64_t *hint_row, size_t k,
                               uint64_t delta);

// The squished database the scan reads: five 12-bit entries per 64-bit word
// (60 of 64 bits used). Word k of a row packs entries e[k], e[W+k], ...,
// e[4W+k], interleaved fifths, so each extracted lane pairs with a contiguous
// fifth of the query. squished_width is the packed row length W in words,
// padded to a multiple of 8 for the vector kernel; entries past M are zero.
inline size_t squished_width(size_t M) { return ((M + 4) / 5 + 7) & ~size_t{7}; }
std::vector<uint64_t> squish_db(const uint16_t *D, size_t rows, size_t M);

// The online scan y = D * b mod q over the squished database. The query is
// split once into its residues mod q1 and q2 (32-bit lanes), each row
// accumulates in plain 64-bit words without reductions (M <= 2^22), and one
// CRT composition per row gives the result. AVX-512, AVX2 or scalar kernel.
// rows must be a multiple of 4.
std::vector<uint64_t> fst_dim_scan(const PirParams &pir_params, const uint64_t *Dsq, size_t rows,
                                   size_t M, const std::vector<uint64_t> &b_vec);
