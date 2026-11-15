#pragma once
// Polynomial operations over Z_q[X]/(X^n + 1): the NTT, the automorphisms
// tau_alpha: X -> X^alpha, the negacyclic shift, and the NTT-domain gadget
// inner product. Definitions in poly.cpp.
#include "hexl/hexl.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace poly {

// Negacyclic NTT, in place, through HEXL (one cached HEXL object per (n, q)).
void ntt_fwd(uint64_t *data, size_t n, uint64_t q);
void ntt_inv(uint64_t *data, size_t n, uint64_t q);
// Register the 2n-th root of unity for a composite q. HEXL finds a root by
// itself only for a prime q. PirParams calls this once for q = q1*q2.
void register_ntt_root(size_t n, uint64_t q, uint64_t root);

// tau_alpha in coefficient form: coefficient i moves to i*alpha mod 2n, negated
// when it wraps past n. alpha odd. `out` must not alias `in`.
void automorphism_coeff(const uint64_t *in, size_t n, uint32_t alpha, uint64_t q, uint64_t *out);

// The NTT slot layout. Slot s holds the polynomial evaluated at psi^e(s) with
// e(s) = 2 br(s) + 1 (br = bit reversal over log2 n bits), psi a primitive
// 2n-th root. tau_alpha maps f(X) to f(X^alpha), whose value at psi^e is f at
// psi^(alpha e), so out[s] = in[ntt_source(s)], the slot of exponent
// alpha * e(s) mod 2n. It only moves values, so it applies to residues mod
// any factor of q as well. test_hexl_ntt checks it against probing the NTT.
struct NttSlots {
  std::vector<uint32_t> exponent;  // e(s) = 2 br(s) + 1
  std::vector<uint32_t> slot;      // slot[(e - 1) / 2] = the s with e(s) = e
};
const NttSlots &ntt_slots(size_t n);
inline uint32_t ntt_source(const NttSlots &t, size_t s, uint32_t alpha, size_t n) {
  const uint64_t e = (static_cast<uint64_t>(t.exponent[s]) * alpha) & (2 * n - 1);
  return t.slot[e >> 1];
}
// tau_alpha in NTT form: a permutation of the slots (ntt_source). `out` must
// not alias `in`.
void automorphism_ntt(const uint64_t *in, size_t n, uint32_t alpha, uint64_t *out);

// Log order of the NTT slots. The exponents e(s) are the odd residues mod 2n,
// and each one is (-1)^c * 5^t for exactly one c in {0, 1} and t in [0, n/2).
// Position c * (n/2) + t holds the slot with that exponent. In this order an
// automorphism is a rotation: for w = (-1)^cw * 5^kw, the value of tau_w(f)
// at (c, t) is the value of f at (c xor cw, t + kw mod n/2). PivotPack stores
// its tables in this order, so its online pass reads every rotated key row
// straight out of one small table (macc_limb_planes_rotated).
struct NttLogOrder {
  std::vector<uint32_t> slot_at;  // position -> NTT slot
  std::vector<uint32_t> pos_of;   // NTT slot -> position
  std::vector<uint32_t> dlog;     // dlog[w >> 1] = cw * (n/2) + kw, w odd
};
const NttLogOrder &ntt_log_order(size_t n);

// result = X^shift * poly (coefficient form). `result` must not alias `poly`.
void negacyclic_shift(const uint64_t *poly, size_t n, size_t shift, uint64_t q, uint64_t *result);

// acc = sum_{i < rows} a(i) * b(i) mod q, pointwise over NTT-form rows of n
// values; a(i) and b(i) return row pointers. Row 0 is multiplied into acc and
// every later row is multiplied into tmp and added (accumulate = true adds row 0
// as well, onto what acc already holds). Every caller used this exact order.
template <class RowA, class RowB>
inline void ntt_inner_product(uint64_t *acc, size_t rows, RowA a, RowB b, uint64_t *tmp,
                              size_t n, uint64_t q, bool accumulate = false) {
  size_t i = 0;
  if (!accumulate) {
    intel::hexl::EltwiseMultMod(acc, a(0), b(0), n, q, 1);
    i = 1;
  }
  for (; i < rows; ++i) {
    intel::hexl::EltwiseMultMod(tmp, a(i), b(i), n, q, 1);
    intel::hexl::EltwiseAddMod(acc, acc, tmp, n, q);
  }
}

}  // namespace poly
