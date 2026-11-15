#pragma once
// LWE encryption, decryption and the trivial RLWE embedding. The first
// dimension (query vector, hint, squished database, scan) is in first_dim.h.
#include "csprng.h"
#include "rlwe.h"  // RlweSk, RlweCt
#include <cstdint>
#include <vector>

struct LweCt {
    std::vector<uint64_t> a;   // length n (mask)
    uint64_t              b = 0;
};

// LWE secret as a plain coefficient vector.
using LweSk = std::vector<uint64_t>;

// Coefficient-form ternary key from the (NTT-form) ring secret; LWE dim = ring degree n.
LweSk lwe_key_from_sk(const RlweSk &sk, size_t n, uint64_t q);

// Encrypt m in [0, p):  a <- U([0,q)^n),  e <- Gaussian(sigma),
//   b = Δ·m + <a, s> + e   (mod q).
void lwe_encrypt(uint64_t m, const LweSk &s, size_t n, uint64_t q, uint64_t p,
                 double sigma, rng::Csprng &rng, LweCt &ct);

// Raw phase (b - <a, s>) mod q, for noise inspection.
uint64_t lwe_phase(const LweCt &ct, const LweSk &s, uint64_t q);

// Decrypt: round((b - <a, s>) * p / q) mod p.
uint64_t lwe_decrypt(const LweCt &ct, const LweSk &s, uint64_t q, uint64_t p);

// Embed one LWE (a, b) as a trivial RLWE (coefficient form) whose phase has the
// LWE message in coefficient 0:
//   out.a[0]=a[0], out.a[k]=-a[N-k] (k≥1), out.b[0]=b.
// Shared by both packings (PivotPack and InspiRING): every LWE->RLWE pack starts
// from this embedding.
RlweCt lwe_to_trivial_rlwe(const LweCt &lwe, size_t N, uint64_t q);
