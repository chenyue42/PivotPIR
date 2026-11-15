#include "ring_kernels.h"
#include "arith.h"
#include <algorithm>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {

using arith::uint128_t;

// Barrett reduction of a 128-bit value modulo a 64-bit q. One setup per
// modulus; the reduction is three multiplications.
struct Barrett128 {
  uint64_t q;
  uint64_t mu_lo, mu_hi;  // floor(2^128 / q), low and high words
};

Barrett128 barrett128_setup(uint64_t q) {
  const uint128_t mu = (~static_cast<uint128_t>(0)) / q;
  return {q, static_cast<uint64_t>(mu), static_cast<uint64_t>(mu >> 64)};
}

inline uint64_t barrett128_reduce(uint128_t x, const Barrett128 &b) {
  const uint64_t x_lo = static_cast<uint64_t>(x), x_hi = static_cast<uint64_t>(x >> 64);
  // The low 64 bits of floor(x * mu / 2^128) are enough: the remainder is below 2^64.
  const uint64_t carry1 = static_cast<uint64_t>((static_cast<uint128_t>(x_lo) * b.mu_lo) >> 64);
  const uint128_t t1 = static_cast<uint128_t>(x_lo) * b.mu_hi + carry1;
  const uint128_t t2 = static_cast<uint128_t>(x_hi) * b.mu_lo + static_cast<uint64_t>(t1);
  const uint64_t quot =
      x_hi * b.mu_hi + static_cast<uint64_t>(t1 >> 64) + static_cast<uint64_t>(t2 >> 64);
  uint64_t r = x_lo - quot * b.q;
  while (r >= b.q) r -= b.q;
  return r;
}

// How many products below q^2 a 64-bit accumulator holds.
size_t products_per_word(uint64_t q) {
  const uint128_t square = static_cast<uint128_t>(q - 1) * (q - 1);
  return static_cast<size_t>((~static_cast<uint128_t>(0) >> 64) / square);
}

}  // namespace

void ring_matvec_portable(const uint32_t *db, const uint32_t *query, uint64_t *out, size_t rows,
                          size_t cols, size_t slots, uint64_t q) {
  const auto barrett = arith::barrett_u64_setup(q);
  // The running sum is below q + chunk * q^2, which must fit in 64 bits.
  const size_t chunk = std::max<size_t>(1, products_per_word(q) - 1);
  for (size_t slot = 0; slot < slots; ++slot) {
    const uint32_t *d = db + slot * rows * cols;
    const uint32_t *v = query + slot * cols;
    uint64_t *o = out + slot * rows;
    for (size_t r = 0; r < rows; ++r) {
      const uint32_t *row = d + r * cols;
      uint64_t sum = 0;  // below q between chunks
      for (size_t base = 0; base < cols; base += chunk) {
        const size_t end = std::min(base + chunk, cols);
        uint64_t acc = 0;
        for (size_t c = base; c < end; ++c) acc += static_cast<uint64_t>(row[c]) * v[c];
        sum = arith::barrett_reduce_u64(sum + acc, barrett);
      }
      o[r] = sum;
    }
  }
}

void ring_matvec(const uint32_t *db, const uint32_t *query, uint64_t *out, size_t rows,
                 size_t cols, size_t slots, uint64_t q) {
#if defined(__AVX512F__)
  const Barrett128 barrett = barrett128_setup(q);
  // Each vector step adds one product to every 64-bit lane, so a lane holds
  // `steps` steps. Then the lanes are split into their low and high halves,
  // which are summed in two more vectors and cannot overflow.
  const size_t steps = products_per_word(q);
  const size_t vec_cols = cols & ~size_t{15};
  const __m512i low_half = _mm512_set1_epi64(0xffffffff);
  // The database is read once, front to back, and the read is what bounds
  // the kernel. Requesting each cache line this far ahead of its use keeps
  // the memory busy while the arithmetic runs.
  constexpr size_t prefetch_bytes = 4096;
  for (size_t slot = 0; slot < slots; ++slot) {
    const uint32_t *d = db + slot * rows * cols;
    const uint32_t *v = query + slot * cols;
    uint64_t *o = out + slot * rows;
    for (size_t r = 0; r < rows; ++r) {
      const uint32_t *row = d + r * cols;
      __m512i low = _mm512_setzero_si512(), high = _mm512_setzero_si512();
      for (size_t base = 0; base < vec_cols; base += steps * 16) {
        const size_t end = std::min(base + steps * 16, vec_cols);
        __m512i even = _mm512_setzero_si512(), odd = _mm512_setzero_si512();
        for (size_t c = base; c < end; c += 16) {
          _mm_prefetch(reinterpret_cast<const char *>(row + c) + prefetch_bytes, _MM_HINT_T0);
          const __m512i a = _mm512_loadu_si512(row + c);
          const __m512i b = _mm512_loadu_si512(v + c);
          even = _mm512_add_epi64(even, _mm512_mul_epu32(a, b));
          odd = _mm512_add_epi64(
              odd, _mm512_mul_epu32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32)));
        }
        low = _mm512_add_epi64(low, _mm512_add_epi64(_mm512_and_si512(even, low_half),
                                                     _mm512_and_si512(odd, low_half)));
        high = _mm512_add_epi64(
            high, _mm512_add_epi64(_mm512_srli_epi64(even, 32), _mm512_srli_epi64(odd, 32)));
      }
      uint128_t total =
          static_cast<uint128_t>(static_cast<uint64_t>(_mm512_reduce_add_epi64(low))) +
          (static_cast<uint128_t>(static_cast<uint64_t>(_mm512_reduce_add_epi64(high))) << 32);
      for (size_t c = vec_cols; c < cols; ++c) total += static_cast<uint128_t>(row[c]) * v[c];
      o[r] = barrett128_reduce(total, barrett);
    }
  }
#else
  ring_matvec_portable(db, query, out, rows, cols, slots, q);
#endif
}
