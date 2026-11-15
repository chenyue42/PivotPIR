#include "lwe.h"
#include "arith.h"
#include "poly.h"
#include <cstring>

namespace {

// <a, s> mod q.  s may be arbitrary in [0, q); reduced every step so the 128-bit
// accumulator never overflows (a[i]*s[i] < q^2 < 2^124, then reduced < q).
uint64_t dot_mod(const std::vector<uint64_t> &a, const LweSk &s, uint64_t q) {
    __uint128_t acc = 0;
    const size_t n = a.size();
    for (size_t i = 0; i < n; i++) {
        acc += static_cast<__uint128_t>(a[i]) * s[i];
        acc %= q;
    }
    return static_cast<uint64_t>(acc);
}

}  // namespace

LweSk lwe_key_from_sk(const RlweSk &sk, size_t n, uint64_t q) {
    LweSk s(n);
    std::memcpy(s.data(), sk.data.data(), n * sizeof(uint64_t));
    poly::ntt_inv(s.data(), n, q);  // ring secret (NTT) -> coefficients {0,1,q-1}
    return s;
}

void lwe_encrypt(uint64_t m, const LweSk &s, size_t n, uint64_t q, uint64_t p,
                 double sigma, rng::Csprng &rng, LweCt &ct) {
    ct.a.assign(n, 0);
    sample_uniform_poly(ct.a.data(), n, q, rng);

    uint64_t e = 0;
    sample_gaussian(&e, 1, q, sigma, rng);  // signed noise reduced into [0, q)

    const uint64_t delta = q / p;
    const uint64_t dot   = dot_mod(ct.a, s, q);

    // b = Δ·m + <a,s> + e  (mod q; paper convention, phase = b - <a,s>)
    uint64_t b = arith::mulmod(delta, m % p, q);
    b = (b + dot) % q;
    b = (b + (e % q)) % q;
    ct.b = b;
}

uint64_t lwe_phase(const LweCt &ct, const LweSk &s, uint64_t q) {
    const uint64_t dot = dot_mod(ct.a, s, q);
    return (ct.b + q - dot) % q;
}

uint64_t lwe_decrypt(const LweCt &ct, const LweSk &s, uint64_t q, uint64_t p) {
    return arith::rescale(lwe_phase(ct, s, q), q, p) % p;
}

RlweCt lwe_to_trivial_rlwe(const LweCt &lwe, size_t n, uint64_t q) {
  RlweCt ct;
  ct.resize(n);
  ct.ntt_form = false;
  ct.b[0] = lwe.b % q;                      // phase[0] += b
  ct.a[0] = lwe.a[0] % q;                   // (a·s)[0] = <a,s>
  for (size_t k = 1; k < n; k++)
    ct.a[k] = (q - (lwe.a[n - k] % q)) % q; // a[k] = -a[n-k]
  return ct;
}
