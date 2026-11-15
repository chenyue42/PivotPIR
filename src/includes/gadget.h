#pragma once
// Gadget decomposition. All gadget code is MSB first: digit r has weight
// B^(ell-1-r), so digit 0 is the highest power, matching table() and the rows
// of every RLev and key-switching key. Digits are balanced except the top
// one, which keeps the remainder. Approximate mode first rounds away the low
// q_bits - ell*base_log2 bits.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gadget {

// Gadget table: table[r] = B^(ell-1-r) mod q (MSB-first).
std::vector<uint64_t>
table(size_t ell, uint64_t base_log2, uint64_t q);

// Approximate (scaled) table: entries are the exact table times 2^drop mod q.
// Pair with decompose_poly/decompose_value at approx = true.
// Requires ell * base_log2 <= q_bits.
std::vector<uint64_t>
table_approx(size_t ell, uint64_t base_log2, size_t q_bits, uint64_t q);

// The table that pairs with a site's decomposition: table_approx when the
// site is approximate, else table.
std::vector<uint64_t> table_for(size_t ell, uint64_t base_log2, bool approx, size_t q_bits,
                                uint64_t q);

// Signed balanced decomposition of a whole length-n polynomial into ell digit
// rows. out_rows[r] = length-n array for digit r.
// `buffer` must hold >= n int64_t. The inner loops auto-vectorize.
void decompose_poly(const uint64_t *poly, size_t n, uint64_t q, size_t ell,
                    size_t base_log2, size_t q_bits, bool approx,
                    uint64_t *const *out_rows, int64_t *buffer);

// Scalar (single-value) forms: thin wrappers over decompose_poly with n = 1.
// out[i] = the B^(ell-1-i) digit of val, stored mod q.
void decompose_value(uint64_t val, size_t base_log2, uint64_t q, uint64_t *out,
                     size_t num_digits);
void decompose_value_approx(uint64_t val, size_t base_log2, uint64_t q,
                            size_t q_bits, uint64_t *out, size_t num_digits);

// decompose_poly into ell contiguous rows (row r at out + r*n, MSB-first), then
// a forward NTT of every row. ell <= 64.
void decompose_ntt(const uint64_t *poly, size_t n, uint64_t q, size_t ell,
                   size_t base_log2, size_t q_bits, bool approx, uint64_t *out,
                   int64_t *buffer);

}  // namespace gadget
