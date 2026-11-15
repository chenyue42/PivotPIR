#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace arith {

using uint128_t = unsigned __int128;
using int128_t = __int128;

inline uint64_t mulmod(uint64_t a, uint64_t b, uint64_t q) {
  return static_cast<uint64_t>((static_cast<uint128_t>(a) * b) % q);
}

inline uint64_t powmod(uint64_t base, uint64_t exp, uint64_t m) {
  uint64_t r = 1 % m;
  base %= m;
  while (exp) {
    if (exp & 1) r = mulmod(r, base, m);
    base = mulmod(base, base, m);
    exp >>= 1;
  }
  return r;
}

// Extended Euclid: returns gcd(a, b) and the Bezout coefficient s for a.
// For moduli < 2^62 the coefficients stay within int64_t range.
inline int64_t xgcd(int64_t a, int64_t b, int64_t &s) {
  int64_t s0 = 1, s1 = 0;
  int64_t r0 = a, r1 = b;
  while (r1 != 0) {
    const int64_t q = r0 / r1;
    int64_t tmp = r1; r1 = r0 - q * r1; r0 = tmp;
    tmp = s1; s1 = s0 - q * s1; s0 = tmp;
  }
  s = s0;
  return r0;
}

// a^{-1} mod q by extended gcd (q need not be prime); 0 when gcd(a, q) != 1.
inline uint64_t invmod(uint64_t a, uint64_t q) {
  a %= q;
  if (a == 0) return 0;
  int64_t s;
  if (xgcd(static_cast<int64_t>(a), static_cast<int64_t>(q), s) != 1) return 0;
  return (s < 0) ? static_cast<uint64_t>(s + static_cast<int64_t>(q)) : static_cast<uint64_t>(s);
}

// Center-lift v in [0, q) to the signed representative in (-q/2, q/2].
inline int64_t center(uint64_t v, uint64_t q) {
  return (v > (q >> 1)) ? static_cast<int64_t>(v) - static_cast<int64_t>(q)
                        : static_cast<int64_t>(v);
}

// Garner CRT compose with a PRECOMPUTED q1^{-1} mod q2 (hot-path form): given
// lo = w mod q1, hi = w mod q2, return the unique w in [0, q1*q2). This is the
// single implementation for all compose sites (first-dim recombine, packing
// online, LWE first-dim kernels).
inline uint64_t crt_compose(uint64_t lo, uint64_t hi, uint64_t q1, uint64_t q2,
                            uint64_t q1_inv_mod_q2) {
  const uint64_t diff = (hi + q2 - (lo % q2)) % q2;
  return lo + q1 * ((diff * q1_inv_mod_q2) % q2);
}


// Round-to-nearest modulus rescale: center-lift a mod inp_mod, scale by
// out_mod/inp_mod, round, and re-reduce into [0, out_mod).
inline uint64_t rescale(uint64_t a, uint64_t inp_mod, uint64_t out_mod) {
  const int64_t inp_mod_i64 = static_cast<int64_t>(inp_mod);
  const __int128 out_mod_i128 = static_cast<__int128>(out_mod);

  int64_t v = static_cast<int64_t>(a % inp_mod);
  if (v >= inp_mod_i64 / 2) v -= inp_mod_i64;

  const int64_t sign = (v >= 0) ? 1 : -1;
  __int128 val = static_cast<__int128>(v) * static_cast<__int128>(out_mod);
  __int128 r = (val + static_cast<__int128>(sign * (inp_mod_i64 / 2))) /
               static_cast<__int128>(inp_mod);

  r = (r + static_cast<__int128>((inp_mod / out_mod) * out_mod) +
       2 * out_mod_i128) % out_mod_i128;
  return static_cast<uint64_t>((r + out_mod_i128) % out_mod_i128);
}

// Barrett reduction for 64-bit x mod 64-bit q.
//
// Precompute once per modulus (barrett_u64_setup); call barrett_reduce_u64
// for hot reductions where the value to reduce is already a uint64_t. This is
// cheaper than the 128-bit-input Barrett reducer: one 64x64->128 multiply, one
// multiply-subtract, and one conditional subtract.
//
// Precondition: q > 0. q == 1 is handled as a degenerate modulus.
struct BarrettU64 {
  uint64_t q;
  uint64_t mu;  // floor(2^64 / q)
};

inline BarrettU64 barrett_u64_setup(uint64_t q) {
  const uint64_t mu = (q == 1)
      ? 0
      : static_cast<uint64_t>((static_cast<uint128_t>(1) << 64) / q);
  return BarrettU64{q, mu};
}

inline uint64_t barrett_reduce_u64(uint64_t x, const BarrettU64 &b) {
  if (b.q == 1) return 0;
  const uint64_t q_est = static_cast<uint64_t>(
      (static_cast<uint128_t>(x) * b.mu) >> 64);
  uint64_t r = x - q_est * b.q;
  if (r >= b.q) r -= b.q;
  return r;
}

// x with its low logn bits reversed.
inline size_t bit_reverse(size_t x, size_t logn) {
  size_t y = 0;
  for (size_t i = 0; i < logn; i++) {
    y = (y << 1) | (x & 1);
    x >>= 1;
  }
  return y;
}

// Deterministic Miller-Rabin for any 64-bit n.
bool is_prime(uint64_t n);
// For each bit width, the largest prime p < 2^width with p = 1 mod 2n (NTT
// friendly); a repeated width gives the next prime down.
std::vector<uint64_t> ntt_primes(const std::vector<size_t> &bit_widths, size_t n);
}  // namespace arith
