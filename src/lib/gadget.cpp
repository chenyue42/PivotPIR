#include "gadget.h"
#include "arith.h"
#include <cassert>
#include "poly.h"

using uint128_t = unsigned __int128;

namespace gadget {

std::vector<uint64_t> table(size_t ell, uint64_t base_log2, uint64_t q) {
  // Exact gadget table: powers of B, MSB-first (table[0] = B^(ell-1), table[ell-1] = 1).
  std::vector<uint64_t> gadget(ell);
  uint64_t pow = 1;
  for (int j = ell - 1; j >= 0; j--) {
    gadget[j] = pow;
    pow = static_cast<uint64_t>((static_cast<uint128_t>(pow) << base_log2) % q);
  }
  return gadget;
}

std::vector<uint64_t>
table_approx(size_t ell, uint64_t base_log2, size_t q_bits, uint64_t q) {
  const size_t rep_bits = ell * base_log2;
  assert(rep_bits <= q_bits);
  const size_t drop = q_bits - rep_bits;

  std::vector<uint64_t> gadget(ell);
  // Seed gadget[ell-1] = 2^drop mod q (bottom row is B^0 * 2^drop).
  uint64_t pow = 1 % q;
  for (size_t b = 0; b < drop; ++b) {
    pow = static_cast<uint64_t>((static_cast<uint128_t>(pow) << 1) % q);
  }
  for (int j = static_cast<int>(ell) - 1; j >= 0; j--) {
    gadget[j] = pow;
    // Next row up = previous * B (= 2^base_log2) mod q.
    for (size_t b = 0; b < base_log2; ++b) {
      pow = static_cast<uint64_t>((static_cast<uint128_t>(pow) << 1) % q);
    }
  }
  return gadget;
}

std::vector<uint64_t> table_for(size_t ell, uint64_t base_log2, bool approx, size_t q_bits,
                                uint64_t q) {
  return approx ? table_approx(ell, base_log2, q_bits, q) : table(ell, base_log2, q);
}

void decompose_poly(const uint64_t *poly, size_t n, uint64_t q,
                                  size_t ell, size_t base_log2, size_t q_bits,
                                  bool approx, uint64_t *const *out_rows,
                                  int64_t *buffer) {
  assert(base_log2 > 0 && base_log2 < 64 && "gadget base must be 1..63 bits");
  const int64_t qi = static_cast<int64_t>(q);
  const uint64_t half_q = q >> 1;
  // Mask of the low base_log2 bits, and the sign bit within that width, used to
  // sign-extend a digit to the balanced range [-B/2, B/2).
  const uint64_t digit_mask = (uint64_t{1} << base_log2) - 1;
  const uint64_t digit_sign = uint64_t{1} << (base_log2 - 1);
  const size_t drop = approx ? (q_bits - ell * base_log2) : 0;
  int64_t *const d = buffer;

  // Center [0, q) -> (-q/2, q/2].
  for (size_t k = 0; k < n; ++k) {
    const int64_t v = static_cast<int64_t>(poly[k]);
    d[k] = (poly[k] > half_q) ? v - qi : v;
  }
  // Approximate: round to nearest 2^drop, then divide (sign-preserving).
  if (drop > 0) {
    const int64_t half = int64_t(1) << (drop - 1);
    for (size_t k = 0; k < n; ++k) {
      const int64_t x = d[k];
      d[k] = (x >= 0) ? ((x + half) >> drop) : -(((-x) + half) >> drop);
    }
  }
  // Digit i is the B^i coefficient (extracted LSB-first); store MSB-first at
  // out_rows[ell-1-i] (out_rows[0] = highest power B^(ell-1)). The inner loops over
  // the n coefficients are independent and auto-vectorize.
  for (size_t i = 0; i < ell; ++i) {
    uint64_t *const outrow = out_rows[ell - 1 - i];
    if (i + 1 == ell) {
      // MS digit = full remainder (no balanced flip): a balanced top digit of
      // B/2 would carry out and be lost when B^ell ~= q.
      for (size_t k = 0; k < n; ++k) {
        const int64_t r = d[k];
        outrow[k] = (r >= 0) ? static_cast<uint64_t>(r)
                             : static_cast<uint64_t>(r + qi);
      }
    } else {
      for (size_t k = 0; k < n; ++k) {
        // Balanced low digit: take the low base_log2 bits and sign-extend them.
        const uint64_t low = static_cast<uint64_t>(d[k]) & digit_mask;
        const int64_t r = static_cast<int64_t>((low ^ digit_sign) - digit_sign);
        d[k] = (d[k] - r) >> static_cast<int64_t>(base_log2);
        outrow[k] = (r >= 0) ? static_cast<uint64_t>(r)
                             : static_cast<uint64_t>(r + qi);
      }
    }
  }
}

// Scalar wrappers: one value = a length-1 polynomial. Same digits, same
// rounding, same unbalanced-MS-digit behavior -- there is exactly ONE
// decomposition implementation in the codebase (decompose_poly above).
void decompose_value(uint64_t val, size_t base_log2, uint64_t q, uint64_t *out,
                     size_t num_digits) {
  uint64_t *rows[64];
  for (size_t i = 0; i < num_digits; ++i) rows[i] = out + i;
  int64_t buffer;
  decompose_poly(&val, 1, q, num_digits, base_log2, 64, /*approx=*/false, rows,
                 &buffer);
}

void decompose_value_approx(uint64_t val, size_t base_log2, uint64_t q,
                            size_t q_bits, uint64_t *out, size_t num_digits) {
  uint64_t *rows[64];
  for (size_t i = 0; i < num_digits; ++i) rows[i] = out + i;
  int64_t buffer;
  decompose_poly(&val, 1, q, num_digits, base_log2, q_bits, /*approx=*/true,
                 rows, &buffer);
}

void decompose_ntt(const uint64_t *poly, size_t n, uint64_t q, size_t ell,
                   size_t base_log2, size_t q_bits, bool approx, uint64_t *out,
                   int64_t *buffer) {
  assert(ell <= 64 && "decompose_ntt supports at most 64 digits");
  uint64_t *rows[64];
  for (size_t r = 0; r < ell; ++r) rows[r] = out + r * n;
  decompose_poly(poly, n, q, ell, base_log2, q_bits, approx, rows, buffer);
  for (size_t r = 0; r < ell; ++r) poly::ntt_fwd(rows[r], n, q);
}

}  // namespace gadget
