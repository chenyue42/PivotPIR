#include "reference.h"
#include <stdexcept>
#include <unordered_map>

// NTT-domain galois automorphism as a precomputed PERMUTATION (+ sign), not a
// transform: out[s] = neg[s] ? q - in[perm[s]] : in[perm[s]] equals
// NTT(automorphism_coeff(INTT(in))). The (perm, neg) pair depends only on
// (k, n, q); computed once per k (by probing with NTT(p) = [0,1,...,n-1], so that
// NTT(automorphism_coeff(p))[s] = ±perm[s]) and cached. `out` must not alias `in`.
namespace {
std::unordered_map<uint32_t, ref::NttGaloisPerm> g_ntt_galois_cache;
}  // namespace

const ref::NttGaloisPerm &ref::ntt_galois_perm(size_t n, uint32_t alpha, uint64_t q) {
  auto it = g_ntt_galois_cache.find(alpha);
  if (it != g_ntt_galois_cache.end() && it->second.q == q) return it->second;
  std::vector<uint64_t> probe(n);
  for (size_t i = 0; i < n; ++i) probe[i] = i;
  poly::ntt_inv(probe.data(), n, q);  // probe = INTT([0..n-1]) (coeff form)
  std::vector<uint64_t> pa(n);
  poly::automorphism_coeff(probe.data(), n, alpha, q, pa.data());
  poly::ntt_fwd(pa.data(), n, q);  // pa[s] = perm[s] (+) or q-perm[s] (-)
  ref::NttGaloisPerm gp;
  gp.q = q;
  gp.perm.resize(n);
  gp.neg.resize(n);
  for (size_t s = 0; s < n; ++s) {
    const uint64_t val = pa[s];
    if (val < n) {
      gp.perm[s] = static_cast<uint32_t>(val);
      gp.neg[s] = 0;
    } else {
      gp.perm[s] = static_cast<uint32_t>(q - val);
      gp.neg[s] = 1;
    }
  }
  return g_ntt_galois_cache[alpha] = std::move(gp);
}

std::uint64_t ref::generate_prime(size_t bit_width) {
  if (bit_width < 2) throw std::invalid_argument("Bit width must be at least 2.");

  // Scan upward from 2^(bit_width-1) until a prime is found.
  std::uint64_t candidate = 1ULL << (bit_width - 1);
  do {
      candidate++;
      // Ensure candidate is odd, as even numbers greater than 2 cannot be prime
      candidate |= 1;
  } while (!arith::is_prime(candidate));
  return candidate;
}
