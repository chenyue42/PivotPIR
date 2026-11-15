#include "rlwe.h"
#include "arith.h"
#include "pir.h"
#include "poly.h"
#include "hexl/hexl.hpp"
#include <cassert>
#include <cmath>
#include <random>
#include <cstring>

RlweSk gen_secret_key(size_t n, uint64_t q, rng::Csprng &rng) {
  RlweSk sk;
  sk.data.resize(n);
  sample_ternary(sk.data.data(), n, q, rng);
  poly::ntt_fwd(sk.data.data(), n, q);
  return sk;
}

void encrypt_zero(const RlweSk &sk, size_t n, uint64_t q, double sigma,
                  rng::Csprng &a_rng, rng::Csprng &noise_rng, RlweCt &ct,
                  bool ntt_form) {
  ct.resize(n);

  // Sample a ← U([0, q)) from a_rng (CRS-able) and e ← Gaussian from noise_rng.
  sample_uniform_poly(ct.a.data(), n, q, a_rng);
  std::vector<uint64_t> e(n);
  sample_gaussian(e.data(), n, q, sigma, noise_rng);

  // Compute a*s in NTT form. sk is already NTT.
  std::vector<uint64_t> a_ntt(n);
  std::memcpy(a_ntt.data(), ct.a.data(), n * sizeof(uint64_t));
  poly::ntt_fwd(a_ntt.data(), n, q);
  intel::hexl::EltwiseMultMod(ct.b.data(), a_ntt.data(), sk.data.data(), n, q, 1);

  // Bring a*s back to coefficient form so we can add e (which is in coef).
  poly::ntt_inv(ct.b.data(), n, q);

  // b = a*s + e  (paper convention; phase = b - a*s).
  intel::hexl::EltwiseAddMod(ct.b.data(), ct.b.data(), e.data(), n, q);

  if (ntt_form) {
    poly::ntt_fwd(ct.b.data(), n, q);
    poly::ntt_fwd(ct.a.data(), n, q);
  }
  ct.ntt_form = ntt_form;
}

int noise_budget(const uint64_t *phase, size_t n, uint64_t q,
                            uint64_t p, uint64_t *out_norm, size_t num_slots,
                            size_t slot_stride) {
  // SEAL-style invariant noise: scale the phase by p, center-lift mod q, take
  // the infinity norm. We deliberately do NOT subtract Delta*decoded_m -- the
  // measured quantity is already scaled by p, so the final formula does not
  // divide by p again. The norm runs over the populated slots only (see the
  // header); the default covers every coefficient.
  if (num_slots == 0) {
    num_slots = n;
    slot_stride = 1;
  }
  const uint64_t half_q = q >> 1;
  uint64_t norm = 0;
  for (size_t j = 0; j < num_slots; ++j) {
    const size_t i = j * slot_stride;
    const uint64_t scaled =
        static_cast<uint64_t>(static_cast<uint128_t>(phase[i] % q) * p % q);
    const uint64_t abs_scaled = (scaled > half_q) ? (q - scaled) : scaled;
    if (abs_scaled > norm) norm = abs_scaled;
  }
  if (out_norm) *out_norm = norm;
  // floor (not static_cast, which truncates negatives toward zero), clamp >= 0.
  if (norm == 0)  // noise-free toy case: saturate near full budget.
    return std::max(0, static_cast<int>(std::floor(std::log2(static_cast<double>(q)))) - 1);
  const double budget =
      std::log2(static_cast<double>(q) / (2.0 * static_cast<double>(norm)));
  return std::max(0, static_cast<int>(std::floor(budget)));
}

int decrypt_and_budget(const RlweCt &ct, const RlweSk &sk, size_t n,
                       uint64_t q, uint64_t p, RlwePt &pt, uint64_t *out_norm,
                       size_t num_slots, size_t slot_stride) {
  std::vector<uint64_t> b_coef(n), a_ntt(n);
  std::memcpy(b_coef.data(), ct.b.data(), n * sizeof(uint64_t));
  std::memcpy(a_ntt.data(),  ct.a.data(), n * sizeof(uint64_t));
  if (ct.ntt_form) {
    poly::ntt_inv(b_coef.data(), n, q);
  } else {
    poly::ntt_fwd(a_ntt.data(), n, q);
  }
  std::vector<uint64_t> phase(n);
  intel::hexl::EltwiseMultMod(phase.data(), a_ntt.data(), sk.data.data(), n, q, 1);
  poly::ntt_inv(phase.data(), n, q);
  intel::hexl::EltwiseSubMod(phase.data(), b_coef.data(), phase.data(), n, q);

  // Decode the plaintext.
  pt.data.resize(n);
  for (size_t i = 0; i < n; i++) pt.data[i] = arith::rescale(phase[i], q, p);

  // SEAL-style BFV invariant noise budget (does NOT use the decoded plaintext).
  return noise_budget(phase.data(), n, q, p, out_norm, num_slots,
                                 slot_stride);
}

void encrypt_message(const std::vector<uint64_t> &m, const RlweSk &sk,
                 size_t n, uint64_t q, uint64_t p, double sigma,
                 rng::Csprng &rng, RlweCt &ct) {
  encrypt_zero(sk, n, q, sigma, rng, rng, ct, /*ntt_form=*/false);
  const uint64_t delta = q / p;
  for (size_t i = 0; i < n && i < m.size(); i++) {
    const uint64_t scaled = (__uint128_t)delta * (m[i] % p) % q;
    ct.b[i] = (ct.b[i] + scaled) % q;
  }
}

void rlwe_add_inplace(RlweCt &a, const RlweCt &b, uint64_t q) {
  const size_t n = a.b.size();
  intel::hexl::EltwiseAddMod(a.b.data(), a.b.data(), b.b.data(), n, q);
  intel::hexl::EltwiseAddMod(a.a.data(), a.a.data(), b.a.data(), n, q);
}

void rlwe_sub_inplace(RlweCt &a, const RlweCt &b, uint64_t q) {
  const size_t n = a.b.size();
  intel::hexl::EltwiseSubMod(a.b.data(), a.b.data(), b.b.data(), n, q);
  intel::hexl::EltwiseSubMod(a.a.data(), a.a.data(), b.a.data(), n, q);
}

void rlwe_add(const RlweCt &a, const RlweCt &b, RlweCt &c, uint64_t q) {
  const size_t n = a.b.size();
  c.b.resize(n);
  c.a.resize(n);
  intel::hexl::EltwiseAddMod(c.b.data(), a.b.data(), b.b.data(), n, q);
  intel::hexl::EltwiseAddMod(c.a.data(), a.a.data(), b.a.data(), n, q);
  c.ntt_form = a.ntt_form;
}


void rlwe_ntt_fwd_inplace(RlweCt &ct, uint64_t q, size_t n) {
  poly::ntt_fwd(ct.b.data(), n, q);
  poly::ntt_fwd(ct.a.data(), n, q);
  ct.ntt_form = true;
}

void rlwe_ntt_inv_inplace(RlweCt &ct, uint64_t q, size_t n) {
  poly::ntt_inv(ct.b.data(), n, q);
  poly::ntt_inv(ct.a.data(), n, q);
  ct.ntt_form = false;
}


void rlwe_shift(const RlweCt &src, RlweCt &dst, size_t index, uint64_t q, size_t n) {
  assert(!src.ntt_form && "rlwe_shift requires coefficient form");
  // Source and destination must be distinct: the shift writes each coefficient
  // to a moved position, so writing into the source would overwrite values not
  // yet read.
  assert(&dst != &src && "rlwe_shift does not support in-place (dst == src)");
  dst.b.resize(n);
  dst.a.resize(n);
  dst.ntt_form = src.ntt_form;
  poly::negacyclic_shift(src.b.data(), n, index, q, dst.b.data());
  poly::negacyclic_shift(src.a.data(), n, index, q, dst.a.data());
}

// Modulus switch Q -> q_out on one polynomial, in place: center-lift each
// coefficient, scale by q_out / Q, round to the nearest integer, reduce into
// [0, q_out). The product is formed in double precision: the centered value
// has at most 63 bits and the ratio is below one, so the rounded result is
// off by at most one in a fraction 2^-10 or so of the coefficients, an error
// far below the rounding noise the switch adds anyway. The loop vectorizes.
void mod_switch_poly_inplace(uint64_t *data, size_t n, uint64_t Q,
                             uint64_t q_out) {
  const double ratio = static_cast<double>(q_out) / static_cast<double>(Q);
  const int64_t half_Q = static_cast<int64_t>(Q >> 1);
  const int64_t Qi = static_cast<int64_t>(Q);
  const int64_t qo = static_cast<int64_t>(q_out);
  // The centered value times the ratio has magnitude at most q_out / 2, so
  // one conditional add brings the rounded result into [0, q_out). Branch-free
  // arithmetic keeps the loop vectorizable.
  for (size_t i = 0; i < n; i++) {
    int64_t v = static_cast<int64_t>(data[i]);
    v -= (v >= half_Q) ? Qi : 0;
    const double y = static_cast<double>(v) * ratio;
    int64_t r = static_cast<int64_t>(y + ((y >= 0.0) ? 0.5 : -0.5));
    r += (r < 0) ? qo : 0;
    data[i] = static_cast<uint64_t>(r);
  }
}

// Modulus switch Q -> small single modulus q_ship on a ciphertext, in place.
void rlwe_mod_switch_inplace(RlweCt &ciphertext, uint64_t Q, uint64_t q_ship) {
  constexpr size_t coeff_cnt = params::degree;
  mod_switch_poly_inplace(ciphertext.b.data(), coeff_cnt, Q, q_ship);
  mod_switch_poly_inplace(ciphertext.a.data(), coeff_cnt, Q, q_ship);
}

// ---------------------------------------------------------------------------
// Samplers
// ---------------------------------------------------------------------------

void sample_gaussian(uint64_t *out, size_t n, uint64_t q, double sigma,
                             rng::Csprng &rng) {
  std::normal_distribution<double> dist(0.0, sigma);
  for (size_t i = 0; i < n; i++) {
    int64_t e = std::llround(dist(rng));
    if (e >= 0) {
      out[i] = static_cast<uint64_t>(e) % q;
    } else {
      uint64_t abs_e = static_cast<uint64_t>(-e) % q;
      out[i] = (abs_e == 0) ? 0 : (q - abs_e);
    }
  }
}

void sample_uniform_poly(uint64_t *out, size_t n, uint64_t q,
                                 rng::Csprng &rng) {
  // Rejection sampling to avoid modular bias.
  const uint64_t limit = (~uint64_t{0}) - ((~uint64_t{0}) % q);
  for (size_t i = 0; i < n; i++) {
    uint64_t r;
    do { r = rng(); } while (r >= limit);
    out[i] = r % q;
  }
}

void sample_ternary(uint64_t *out, size_t n, uint64_t q, rng::Csprng &rng) {
  // Each coefficient is independently and uniformly in {0, 1, 2}.
  // Map: 0 → 0, 1 → 1, 2 → q-1 (represents -1 mod q).
  std::uniform_int_distribution<int> dist(0, 2);
  for (size_t i = 0; i < n; i++) {
    int v = dist(rng);
    if (v == 0)      out[i] = 0;
    else if (v == 1) out[i] = 1;
    else             out[i] = q - 1;
  }
}
