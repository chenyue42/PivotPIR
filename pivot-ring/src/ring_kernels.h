#pragma once
// The first-dimension kernel of Pivot-Ring: a matrix-vector product per NTT
// slot, modulo one limb of q.
//
// The database is stored in NTT form, limb by limb, slot-major:
//   db[slot * rows * cols + r * cols + c]  = slot `slot` of the polynomial at
//                                            row r, column c, mod the limb
// The query holds one polynomial per column, in the same form:
//   query[slot * cols + c]
// The product is one polynomial per row:
//   out[slot * rows + r] = sum_c db[slot][r][c] * query[slot][c]  mod q
//
// Inputs are reduced mod q, and q is below 2^32.
#include <cstddef>
#include <cstdint>

// AVX-512 when available, otherwise the portable loop.
void ring_matvec(const uint32_t *db, const uint32_t *query, uint64_t *out, size_t rows,
                 size_t cols, size_t slots, uint64_t q);

// The portable loop, which the compiler vectorizes. Also the reference the
// kernel test compares against.
void ring_matvec_portable(const uint32_t *db, const uint32_t *query, uint64_t *out, size_t rows,
                          size_t cols, size_t slots, uint64_t q);
