#pragma once
#include "csprng.h"
#include <cstdint>
#include <vector>

struct RlweCt {
    // Paper convention, exactly: ct = (a, b) with a = mask, b = a*s + e + Δm,
    // phase = b - a*s.
    std::vector<uint64_t> a; // mask polynomial (size = n, one uint64_t per coefficient mod q)
    std::vector<uint64_t> b; // body polynomial (size = n)
    bool ntt_form = false;

    // Resize both polynomials to n elements (n = ring degree).
    void resize(size_t n) { a.assign(n, 0); b.assign(n, 0); }
};

// Ternary secret key stored in NTT form.
// data has n elements: values in {0, 1, q-1} mod the single modulus q.
struct RlweSk {
    std::vector<uint64_t> data;
};

// Plaintext polynomial. data has n elements in [0, p).
struct RlwePt {
    std::vector<uint64_t> data;
};

// ---------------------------------------------------------------------------
// Single-modulus RLWE encryption primitives.
// All functions operate on one modulus q (the composite q = q1*q2).
// Secret keys are always stored in NTT form.
// ---------------------------------------------------------------------------

// Samplers. The error polynomial is a rounded Gaussian, with a negative value
// stored as q - |e|.
// Error polynomial: e[i] = round(n(0, sigma)) mod q.
// Positive values stored as-is; negative values stored as q - |e| (two's complement mod q).
void sample_gaussian(uint64_t *out, size_t n, uint64_t q, double sigma, rng::Csprng &rng);

// Uniform polynomial: a[i] uniformly in [0, q).
void sample_uniform_poly(uint64_t *out, size_t n, uint64_t q, rng::Csprng &rng);

// Dense ternary secret: each coefficient is 0, 1 or q-1 (-1) with
// probability 1/3.
void sample_ternary(uint64_t *out, size_t n, uint64_t q, rng::Csprng &rng);

// Sample a fresh ternary secret key and convert it to NTT form.
RlweSk gen_secret_key(size_t n, uint64_t q, rng::Csprng &rng);

// Symmetric encryption of zero under secret key sk:
//   a  = uniform mask in [0, q)
//   b  = (a*s + e) mod q   where e ~ N(0, sigma²)
// If ntt_form == true, both a and b are returned in NTT form; otherwise
// both are in coefficient form.

// The mask a comes from a_rng (a public seed when the server must be able to
// re-derive it), the noise e from noise_rng. Pass the same rng for both when
// no public seed is involved.
void encrypt_zero(const RlweSk &sk, size_t n, uint64_t q, double sigma,
                  rng::Csprng &a_rng, rng::Csprng &noise_rng, RlweCt &ct,
                  bool ntt_form = false);

// Encryption of a message polynomial m (length n, values < p) at scale
// Delta = floor(q/p): Enc(0) + (Delta*m, 0), in coefficient form.
void encrypt_message(const std::vector<uint64_t> &m, const RlweSk &sk,
                 size_t n, uint64_t q, uint64_t p, double sigma,
                 rng::Csprng &rng, RlweCt &ct);


// The invariant noise budget (as SEAL defines it) for a single modulus q. Input is the
// decryption phase phi = [b - a*s]_q in coefficient form (length n). The noise
// is measured WITHOUT decoding the plaintext: scale phi by the plaintext modulus
// p, center-lift modulo q, and take the infinity norm `norm` = || [p*phi]_q ||.
// This equals q*||v_inv||, where v_inv is SEAL's invariant noise (decryption is
// correct iff ||v_inv|| < 1/2). Returns floor(log2(q / (2*norm))) clamped to >=0,
// matching SEAL's Decryptor::invariant_noise_budget; larger = more headroom,
// 0 = at/over the decryption boundary. If out_norm != nullptr it receives `norm`.
//
// Caveat: like SEAL, this lifts against the NEAREST plaintext representative, so
// it cannot tell a just-failed from a catastrophically-failed ciphertext (both
// wrap). It is a headroom indicator, not a failure oracle -- check correctness by
// comparing the decoded plaintext, not by a positive budget.
//
// num_slots/slot_stride restrict the norm to the populated coefficients of a
// partially packed ciphertext: indices j * slot_stride, j < num_slots. A pack
// of gamma < n values leaves the other coefficients holding partial-trace
// residue that no consumer reads, so the full-ring norm reports no headroom
// while every populated slot decodes; the restricted norm is the packed
// budget. num_slots = 0 measures all n coefficients (the default).
int noise_budget(const uint64_t *phase, size_t n, uint64_t q, uint64_t p,
                     uint64_t *out_norm = nullptr, size_t num_slots = 0,
                     size_t slot_stride = 1);

// Decrypt and also return the invariant noise budget in bits.
// Equivalent to SEAL's Decryptor::invariant_noise_budget + decrypt().
// The returned budget is clamped at 0; pass out_norm to get the underlying
// noise norm, whose log tells how far past the boundary a 0 sits (see
// noise_budget). num_slots/slot_stride restrict the norm to the
// populated slots of a partial pack (indices j * slot_stride, j < num_slots);
// num_slots = 0 measures every coefficient.
int decrypt_and_budget(const RlweCt &ct, const RlweSk &sk, size_t n,
                       uint64_t q, uint64_t p, RlwePt &pt,
                       uint64_t *out_norm = nullptr, size_t num_slots = 0,
                       size_t slot_stride = 1);

// ---------------------------------------------------------------------------
// RlweCt arithmetic (single-modulus). All operands must be the same NTT form;
// caller upholds the invariant (no runtime check on the hot path).
// ---------------------------------------------------------------------------

void rlwe_add_inplace(RlweCt &a, const RlweCt &b, uint64_t q);
void rlwe_sub_inplace(RlweCt &a, const RlweCt &b, uint64_t q);
void rlwe_add(const RlweCt &a, const RlweCt &b, RlweCt &c, uint64_t q);

// NTT forward/inverse on both polynomials. Updates ct.ntt_form.
void rlwe_ntt_fwd_inplace(RlweCt &ct, uint64_t q, size_t n);
void rlwe_ntt_inv_inplace(RlweCt &ct, uint64_t q, size_t n);

// Negacyclic shift by `index` of each polynomial (coefficient form only).
// dst must not alias src.
void rlwe_shift(const RlweCt &src, RlweCt &dst, size_t index, uint64_t q, size_t n);

// Modulus switch Q -> small single modulus q_ship (centered rescale, in place).
void rlwe_mod_switch_inplace(RlweCt &ciphertext, uint64_t Q, uint64_t q_ship);
// The same switch on one polynomial of n coefficients (coefficient form).
void mod_switch_poly_inplace(uint64_t *data, size_t n, uint64_t Q, uint64_t q_out);

