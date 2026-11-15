#pragma once
// Reference code that only the tests use: slow or general versions of library
// kernels, kept to check the fast ones.
#include "arith.h"
#include "poly.h"
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace ref {

// The NTT-domain automorphism found by probing the NTT itself:
// out[s] = neg[s] ? q - in[perm[s]] : in[perm[s]]. Cached per alpha. The
// formula in poly.h (ntt_source) must agree with it.
struct NttGaloisPerm {
  uint64_t q = 0;
  std::vector<uint32_t> perm;
  std::vector<uint8_t> neg;
};
const NttGaloisPerm &ntt_galois_perm(size_t n, uint32_t alpha, uint64_t q);

// The smallest prime above 2^(bit_width - 1).
uint64_t generate_prime(size_t bit_width);

// Barrett reduction for 128-bit x mod 64-bit q (SEAL-style).
//
// Precompute once per modulus (barrett_u128_setup); call barrett_reduce_u128
// per coefficient on the hot path. Replaces `x % q` with three full 64×64→128
// multiplies, one 64×64→64 low multiply, a low-64 multiply-subtract, and one
// conditional subtract. No 128-bit divide.
//
// Precondition: q < 2^63. (Our NTT-friendly primes are at most 60 bits.)
//
// How it works: mu = floor(2^128 / q) has up to 65 bits. The full 128×128
// product x·mu would give a 256-bit result; we want floor(x·mu / 2^128), i.e.
// the upper 128. But the Barrett subtraction x - q_est·q is immediately reduced
// mod 2^64 because the true remainder is < 2q < 2^64 — so we only need the low
// 64 bits of q_est. That lets us drop the x_hi·mu_hi high half and all the high
// bits of the upper-128 sum. Net result: 4 mults, a handful of adds, one
// compare-subtract.
//
// Error bound: q_est ≤ floor(x/q) ≤ q_est + 1 (tighter than 2 because mu
// covers the full 2^128 range exactly for odd q), so r = x_lo − q_est·q (mod
// 2^64) lies in [0, 2q). One conditional subtract suffices.
struct BarrettU128 {
  uint64_t q;
  uint64_t mu_lo;   // low 64 bits of floor(2^128 / q)
  uint64_t mu_hi;   // high 64 bits; up to ~(64 − log2(q)) bits actually used
};

inline BarrettU128 barrett_u128_setup(uint64_t q) {
  const uint128_t mu = (~static_cast<uint128_t>(0)) / q;
  return BarrettU128{q, static_cast<uint64_t>(mu),
                     static_cast<uint64_t>(mu >> 64)};
}

inline uint64_t barrett_reduce_u128(uint128_t x, const BarrettU128 &b) {
  const uint64_t x_lo = static_cast<uint64_t>(x);
  const uint64_t x_hi = static_cast<uint64_t>(x >> 64);

  // Round 1: carry = hi(x_lo · mu_lo).
  const uint64_t carry1 = static_cast<uint64_t>(
      (static_cast<uint128_t>(x_lo) * b.mu_lo) >> 64);

  // tmp = x_lo · mu_hi + carry1; keep both halves.
  const uint128_t t1 = static_cast<uint128_t>(x_lo) * b.mu_hi + carry1;
  const uint64_t t1_lo = static_cast<uint64_t>(t1);
  const uint64_t t1_hi = static_cast<uint64_t>(t1 >> 64);

  // Round 2: add x_hi · mu_lo into t1_lo, capture its high half.
  const uint128_t t2 = static_cast<uint128_t>(x_hi) * b.mu_lo + t1_lo;
  const uint64_t carry2 = static_cast<uint64_t>(t2 >> 64);

  // q_est low 64 bits (we only need these).
  const uint64_t q_est_lo = x_hi * b.mu_hi + t1_hi + carry2;

  // Barrett subtract, truncated to low 64 since true remainder is < 2^64.
  uint64_t r = x_lo - q_est_lo * b.q;
  if (r >= b.q) r -= b.q;
  return r;
}

}  // namespace ref
