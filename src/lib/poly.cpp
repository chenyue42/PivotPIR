// Polynomial operations over Z_q[X]/(X^n + 1). See poly.h.
#include "poly.h"
#include "arith.h"
#include "hexl/hexl.hpp"
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>

namespace {
// Optional custom 2N-th root for a single (n, q). Set once by
// register_ntt_root during PirParams construction, then read-only: construct
// the first PirParams before any other thread uses the library.
// Used for composite q = q1*q2 since HEXL's default ctor can't search for a
// root when q is non-prime.
size_t g_custom_N = 0;
uint64_t g_custom_q = 0;
uint64_t g_custom_root = 0;

// Cache of HEXL NTT objects keyed by (n, q), one cache per thread. HEXL's
// default constructor searches for a primitive root, which needs a prime q;
// the composite q uses the registered root.
intel::hexl::NTT &get_ntt(size_t n, uint64_t q) {
  struct Key {
    size_t n; uint64_t q;
    bool operator==(const Key &o) const noexcept { return n == o.n && q == o.q; }
  };
  struct Hash {
    size_t operator()(const Key &k) const noexcept {
      return std::hash<size_t>()(k.n) ^ (std::hash<uint64_t>()(k.q) * 0x9E3779B97F4A7C15ULL);
    }
  };
  static thread_local std::unordered_map<Key, std::unique_ptr<intel::hexl::NTT>, Hash> cache;
  auto it = cache.find({n, q});
  if (it != cache.end()) return *it->second;
  auto ntt = (n == g_custom_N && q == g_custom_q)
                 ? std::make_unique<intel::hexl::NTT>(n, q, g_custom_root)
                 : std::make_unique<intel::hexl::NTT>(n, q);
  auto ins = cache.emplace(Key{n, q}, std::move(ntt));
  return *ins.first->second;
}
} // namespace

void poly::register_ntt_root(size_t n, uint64_t q, uint64_t root) {
  if (g_custom_N != 0 &&
      (g_custom_N != n || g_custom_q != q || g_custom_root != root)) {
    throw std::invalid_argument(
        "register_ntt_root: a different (n, q, root) is already registered");
  }
  g_custom_N = n;
  g_custom_q = q;
  g_custom_root = root;
}

void poly::ntt_fwd(uint64_t *data, size_t n, uint64_t q) {
  get_ntt(n, q).ComputeForward(data, data, 1, 1);
}

void poly::ntt_inv(uint64_t *data, size_t n, uint64_t q) {
  get_ntt(n, q).ComputeInverse(data, data, 1, 1);
}

void poly::automorphism_coeff(const uint64_t *in, size_t n, uint32_t alpha,
                               uint64_t q, uint64_t *out) {
  const size_t two_n = 2 * n;
  for (size_t i = 0; i < n; i++) {
    size_t dest = (static_cast<uint64_t>(i) * alpha) % two_n;
    if (dest < n) {
      out[dest] = in[i];
    } else {
      out[dest - n] = (in[i] == 0) ? 0 : (q - in[i]);
    }
  }
}

const poly::NttSlots &poly::ntt_slots(size_t n) {
  static thread_local NttSlots t;
  if (t.exponent.size() != n) {
    size_t bits = 0;
    while ((size_t{1} << bits) < n) ++bits;
    t.exponent.assign(n, 0);
    t.slot.assign(n, 0);
    for (size_t s = 0; s < n; ++s) {
      const uint32_t r = static_cast<uint32_t>(arith::bit_reverse(s, bits));
      t.exponent[s] = 2 * r + 1;
      t.slot[r] = static_cast<uint32_t>(s);
    }
  }
  return t;
}

const poly::NttLogOrder &poly::ntt_log_order(size_t n) {
  static thread_local NttLogOrder t;
  if (t.slot_at.size() != n) {
    const NttSlots &slots = ntt_slots(n);
    const uint64_t two_n = 2 * n;
    t.dlog.assign(n, 0);
    uint64_t pw = 1;  // 5^k mod 2n
    for (size_t k = 0; k < n / 2; ++k) {
      t.dlog[pw >> 1] = static_cast<uint32_t>(k);
      t.dlog[(two_n - pw) >> 1] = static_cast<uint32_t>(n / 2 + k);
      pw = pw * 5 % two_n;
    }
    t.pos_of.assign(n, 0);
    t.slot_at.assign(n, 0);
    for (size_t s = 0; s < n; ++s) {
      t.pos_of[s] = t.dlog[slots.exponent[s] >> 1];
      t.slot_at[t.pos_of[s]] = static_cast<uint32_t>(s);
    }
  }
  return t;
}

void poly::automorphism_ntt(const uint64_t *in, size_t n, uint32_t alpha, uint64_t *out) {
  const NttSlots &t = ntt_slots(n);
  for (size_t s = 0; s < n; ++s) out[s] = in[ntt_source(t, s, alpha, n)];
}

// `result` must not overlap `poly`: each input coefficient is written to a
// shifted position, so an overlapping buffer would lose unread values.
void poly::negacyclic_shift(const uint64_t *poly, size_t coeff_cnt,
                                           size_t shift, uint64_t modulus,
                                           uint64_t *result) {
  if (shift == 0) {
    std::memcpy(result, poly, coeff_cnt * sizeof(uint64_t));
    return;
  }

  uint64_t idx_raw = shift;
  const uint64_t coeff_cnt_mod_mask = static_cast<uint64_t>(coeff_cnt) - 1;
  for (size_t i = 0; i < coeff_cnt; i++, poly++, idx_raw++) {
    uint64_t index = idx_raw & coeff_cnt_mod_mask;  // shifted index, possibly wrapping around
    if (!(idx_raw & static_cast<uint64_t>(coeff_cnt)) || !*poly) {
      // for those entries that are not wrapped around
      result[index] = *poly;
    } else {
      // For wrapped around entries, we fill in additive inverse.
      result[index] = modulus - *poly;
    }
  }
}
