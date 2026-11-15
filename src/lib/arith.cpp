#include "arith.h"
#include <stdexcept>
#include <unordered_map>

// Miller-Rabin witness check: returns true if `a` is a witness that n is composite.
static bool mr_composite_witness(uint64_t n, uint64_t d, int r, uint64_t a) {
  uint64_t x = arith::powmod(a, d, n);
  if (x == 1 || x == n - 1) return false;
  for (int i = 0; i < r - 1; ++i) {
    x = arith::mulmod(x, x, n);
    if (x == n - 1) return false;
  }
  return true;
}

bool arith::is_prime(uint64_t n) {
  if (n < 2) return false;
  // Small-prime shortcut (also handles witnesses equal to n).
  static constexpr uint64_t small_primes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
  for (uint64_t p : small_primes) {
    if (n == p) return true;
    if (n % p == 0) return false;
  }
  // Write n - 1 = d * 2^r with d odd.
  uint64_t d = n - 1;
  int r = 0;
  while ((d & 1) == 0) { d >>= 1; ++r; }
  // Deterministic for all 64-bit n.
  for (uint64_t a : small_primes) {
    if (mr_composite_witness(n, d, r, a)) return false;
  }
  return true;
}

std::vector<uint64_t> arith::ntt_primes(const std::vector<size_t> &bit_widths, size_t n) {
  // For each bit width bw, return the largest prime p < 2^bw with p ≡ 1 mod 2N.
  // If the same bit width appears more than once, return distinct primes by
  // continuing the downward scan from where we stopped last time.
  const uint64_t step = 2 * static_cast<uint64_t>(n);
  std::unordered_map<size_t, uint64_t> next_candidate;
  std::vector<uint64_t> out;
  out.reserve(bit_widths.size());

  for (size_t bw : bit_widths) {
    if (bw < 2 || bw > 63)
      throw std::invalid_argument("bit width out of range [2, 63]");

    auto it = next_candidate.find(bw);
    uint64_t c;
    if (it == next_candidate.end()) {
      const uint64_t upper = (uint64_t{1} << bw);   // exclusive
      // Largest value < 2^bw with value ≡ 1 mod 2N.
      c = upper - 1;
      c -= ((c - 1) % step);
    } else {
      c = it->second;
    }

    while (true) {
      if (c < 2) throw std::runtime_error("No NTT-friendly prime found");
      if (is_prime(c)) break;
      c -= step;
    }
    out.push_back(c);
    next_candidate[bw] = (c >= step) ? (c - step) : 0;
  }
  return out;
}
