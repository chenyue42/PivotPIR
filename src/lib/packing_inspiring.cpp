#include "packing_inspiring.h"
#include "arith.h"
#include "gadget.h"
#include "rgsw.h"  // encrypt_rlev
#include "poly.h"
#include "hexl/hexl.hpp"

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#include <cstring>
#include <bit>
#include <cassert>

namespace {

constexpr size_t n = params::degree;


// Accumulate X^index * P into `acc` (coeff form), negacyclic in Z_q[X]/(X^n+1).
// The monomial shift is a pair of CONTIGUOUS subrange modular-adds (vectorized by
// HEXL): the non-wrapping part adds P, the wrapped part adds negP = (q - P) (the
// negacyclic sign flip). Each EltwiseAddMod keeps acc in [0, q), so no separate
// reduction is ever needed. `neg_p` = the precomputed (q - P). index in [0, 2N).
//
// NOTE: this coefficient-domain scatter is faster than running the aggregation
// in the NTT domain as the InsPIRe reference code does (precomputed
// monomial-NTT limb tables + a delayed-reduction limb MACC). The scatter is
// ADD-ONLY (HEXL modular adds, nothing left for delayed reduction to save),
// while the NTT form replaces each add with two widening limb multiplies,
// about twice the element work.
inline void scatter_addmod(uint64_t *acc, const uint64_t *P, const uint64_t *neg_p,
                           size_t index, uint64_t q) {
  const size_t a = (index < n) ? index : index - n;
  const uint64_t *hi = (index < n) ? P : neg_p;      // -> acc[a .. n-1]
  const uint64_t *lo = (index < n) ? neg_p : P;      // -> acc[0 .. a-1] (wrapped)
  if (n - a) intel::hexl::EltwiseAddMod(acc + a, acc + a, hi, n - a, q);
  if (a)     intel::hexl::EltwiseAddMod(acc, acc, lo + (n - a), a, q);
}


}  // namespace

namespace {

// One a-side gadget-fold step: decompose `in` (coeff) into `L` NTT digit rows with
// the packing gadget (base_log2/approx), accumulate Σ_k digit[k] · key_a_rot[k] (NTT)
// back into `inout` (coeff), and return the NTT digits for the online b-side.
// `key_a_rot` = L contiguous n-blocks (NTT).
std::vector<uint64_t> a_fold(const std::vector<uint64_t> &in,
                             const std::vector<uint64_t> &key_a_rot,
                             std::vector<uint64_t> &inout, size_t L,
                             size_t base_log2, bool approx,
                             const PirParams &pir_params) {
  const uint64_t q = pir_params.get_q();
  const size_t q_bits = pir_params.get_ct_mod_width();

  std::vector<uint64_t> digits(L * n);
  std::vector<int64_t> dwork(n);
  uint64_t *drows[64];
  for (size_t k = 0; k < L; ++k) drows[k] = digits.data() + k * n;
  gadget::decompose_poly(in.data(), n, q, L, base_log2, q_bits, approx,
                               drows, dwork.data());

  std::vector<uint64_t> delta(n), tmp(n);
  for (size_t k = 0; k < L; ++k) {
    poly::ntt_fwd(digits.data() + k * n, n, q);  // digit row -> NTT (kept for online)
    const uint64_t *dk = digits.data() + k * n;
    if (k == 0) intel::hexl::EltwiseMultMod(delta.data(), dk, key_a_rot.data(), n, q, 1);
    else {
      intel::hexl::EltwiseMultMod(tmp.data(), dk, key_a_rot.data() + k * n, n, q, 1);
      intel::hexl::EltwiseAddMod(delta.data(), delta.data(), tmp.data(), n, q);
    }
  }
  poly::ntt_inv(delta.data(), n, q);
  intel::hexl::EltwiseAddMod(inout.data(), inout.data(), delta.data(), n, q);
  return digits;  // NTT form
}

}  // namespace

// Build RLev_s(τ_k(s)) with a custom-length packing gadget (ell_pack, base, approx),
// mirroring gen_key_switch_key but with our chosen gadget instead of the config key_switch.ell.
static bvks::KeySwitchKey build_inspiring_key(const PirParams &pir_params,
                                           const RlweSk &sk, uint32_t k, size_t ell_pack,
                                           size_t base_log2, bool approx,
                                           rng::Csprng &a_rng,
                                           rng::Csprng &noise_rng) {
  const uint64_t q = pir_params.get_q();
  std::vector<uint64_t> tau_s(n);
  std::memcpy(tau_s.data(), sk.data.data(), n * sizeof(uint64_t));
  poly::ntt_inv(tau_s.data(), n, q);  // s (NTT) -> coeff
  std::vector<uint64_t> s_coeff = tau_s;
  poly::automorphism_coeff(s_coeff.data(), n, k, q, tau_s.data());  // τ_k(s)
  // RLev(-τ(s)); see gen_key_switch_key (paper sign convention).
  for (size_t i = 0; i < n; i++) tau_s[i] = tau_s[i] ? q - tau_s[i] : 0;

  Gadget ks(pir_params, ell_pack, base_log2, approx);
  bvks::KeySwitchKey key;
  key.alpha = k;
  key.rlev = encrypt_rlev(ks, tau_s, sk, /*slot=*/0, a_rng, noise_rng);
  return key;
}

InspiringFullKeys gen_pack_full_keys(const PirParams &pir_params, const RlweSk &sk,
                                size_t ell_pack, size_t b_pack) {
  const uint64_t q = pir_params.get_q();
  const size_t L = ell_pack;
  const size_t base_log2 = params::resolve_base(ell_pack, b_pack);
  const bool approx = params::is_approx(ell_pack, b_pack);
  const size_t two_n = 2 * n;
  // a-halves from the fixed public seed (client-independent -> per-DB digit
  // tables); noise fresh. k5 then kconj draw sequentially, so their a differ.
  rng::Csprng a_rng(seeds::inspiring_key_mask);
  rng::Csprng noise_rng = rng::Csprng::from_os();

  const bvks::KeySwitchKey k5 =
      build_inspiring_key(pir_params, sk, 5, ell_pack, base_log2, approx, a_rng, noise_rng);
  const bvks::KeySwitchKey kconj =
      build_inspiring_key(pir_params, sk, static_cast<uint32_t>(two_n - 1), ell_pack,
                     base_log2, approx, a_rng, noise_rng);

  InspiringFullKeys keys;
  keys.half = n / 2;
  keys.ell_pack = ell_pack;
  keys.base_log2 = base_log2;
  keys.approx = approx;
  keys.gen_pows.resize(n);
  uint64_t g = 1;
  for (size_t i = 0; i < n; ++i) {
    keys.gen_pows[i] = static_cast<uint32_t>(g);
    g = (g * 5) % two_n;
  }

  // Rotate the ell_pack rows of `key` (a- or b-part, NTT) by τ_k into `out` (L*n NTT).
  auto rotate_into = [&](const bvks::KeySwitchKey &key, bool a_side, uint32_t k,
                         std::vector<uint64_t> &out) {
    out.resize(L * n);
    for (size_t r = 0; r < L; ++r) {
      const uint64_t *src = a_side ? key.a_part(r) : key.b_part(r);
      poly::automorphism_ntt(src, n, k, out.data() + r * n);
    }
  };

  const size_t half = keys.half;
  keys.w_all.resize(half - 1);
  keys.w_bar.resize(half - 1);
  keys.y_all.resize(half - 1);
  keys.y_bar.resize(half - 1);
  for (size_t i = 0; i + 1 < half; ++i) {
    const uint32_t gp = keys.gen_pows[i];
    const uint32_t gm = static_cast<uint32_t>(two_n - keys.gen_pows[i]);
    rotate_into(k5, true, gp, keys.w_all[i]);
    rotate_into(k5, true, gm, keys.w_bar[i]);
    rotate_into(k5, false, gp, keys.y_all[i]);
    rotate_into(k5, false, gm, keys.y_bar[i]);
  }
  // Conjugation key rows are used unrotated (τ_1 = identity).
  keys.v_mask.resize(L * n);
  keys.z_body.resize(L * n);
  for (size_t r = 0; r < L; ++r) {
    std::memcpy(keys.v_mask.data() + r * n, kconj.a_part(r), n * sizeof(uint64_t));
    std::memcpy(keys.z_body.data() + r * n, kconj.b_part(r), n * sizeof(uint64_t));
  }

  return keys;
}

InspiringAggState inspiring_full_aggregate(const std::vector<std::vector<uint64_t>> &a_ct_tilde,
                           const InspiringFullKeys &keys, const PirParams &pir_params) {
  const uint64_t q = pir_params.get_q();
  const size_t half = keys.half;
  const uint64_t ninv = arith::invmod(n % q, q);
  const size_t two_n = 2 * n;

  // Precompute negA[j] = -a_ct_tilde[j] mod q (kept in [0, q)) so the monomial
  // scatter is additive; a_ct_tilde entries are already in [0, q).
  std::vector<std::vector<uint64_t>> negA(a_ct_tilde.size(), std::vector<uint64_t>(n));
  for (size_t j = 0; j < a_ct_tilde.size(); ++j)
    for (size_t k = 0; k < n; ++k)
      negA[j][k] = a_ct_tilde[j][k] ? q - a_ct_tilde[j][k] : 0;  // stays in [0, q)

  // a-side aggregation: r_all[i] / r_bar_all[i] (coeff), i = 0..half-1. The scatter
  // uses modular subrange adds, so acc / acc_bar stay in [0, q) with no reduction.
  InspiringAggState st;
  st.r_all.resize(half);
  st.r_bar_all.resize(half);
  std::vector<uint64_t> acc(n), acc_bar(n), r_pow(n), r_bar_pow(n);
  for (size_t i = 0; i < half; ++i) {
    const uint64_t inv_pow = keys.gen_pows[(n - i) % n];  // 5^{-i}
    std::fill(acc.begin(), acc.end(), uint64_t{0});
    std::fill(acc_bar.begin(), acc_bar.end(), uint64_t{0});
    for (size_t j = 0; j < n; ++j) {
      const size_t index = (static_cast<__uint128_t>(j) * inv_pow) % two_n;
      const size_t index_bar = (two_n - index) % two_n;
      scatter_addmod(acc.data(), a_ct_tilde[j].data(), negA[j].data(), index, q);
      scatter_addmod(acc_bar.data(), a_ct_tilde[j].data(), negA[j].data(), index_bar, q);
    }
    // n^{-1} on the NOISE-FREE a-side (scale-Δ output), then automorph by 5^{±i}.
    for (size_t k = 0; k < n; ++k) {
      r_pow[k] = arith::mulmod(acc[k], ninv, q);
      r_bar_pow[k] = arith::mulmod(acc_bar[k], ninv, q);
    }
    st.r_all[i].resize(n);
    st.r_bar_all[i].resize(n);
    poly::automorphism_coeff(r_pow.data(), n, keys.gen_pows[i], q, st.r_all[i].data());
    poly::automorphism_coeff(r_bar_pow.data(), n,
                              static_cast<uint32_t>(two_n - keys.gen_pows[i]), q,
                              st.r_bar_all[i].data());
  }
  return st;
}

void inspiring_full_aggregate_update(InspiringAggState &state, const InspiringFullKeys &keys,
                          const PirParams &pir_params,
                          const std::vector<InspiringRowUpdate> &updates) {
  // The aggregation is linear: each component gains scatter(X^{j*5^{-i}} * delta_j),
  // summed over the batch, pushed through the same n^{-1} + automorphism
  // pipeline. The normalize/automorph/add pass runs once per component for the
  // WHOLE batch; only the delta scatters are per-row.
  const uint64_t q = pir_params.get_q();
  const size_t half = keys.half;
  const uint64_t ninv = arith::invmod(n % q, q);
  const size_t two_n = 2 * n;

  std::vector<std::vector<uint64_t>> delta(updates.size(), std::vector<uint64_t>(n)),
      neg_delta(updates.size(), std::vector<uint64_t>(n));
  for (size_t u = 0; u < updates.size(); ++u)
    for (size_t k = 0; k < n; ++k) {
      delta[u][k] = (updates[u].new_row[k] + q - updates[u].old_row[k]) % q;
      neg_delta[u][k] = delta[u][k] ? q - delta[u][k] : 0;  // stays in [0, q)
    }
  std::vector<uint64_t> acc(n), r_pow(n), patched(n);
  for (size_t i = 0; i < half; ++i) {
    const uint64_t inv_pow = keys.gen_pows[(n - i) % n];
    // r_all side
    std::fill(acc.begin(), acc.end(), uint64_t{0});
    for (size_t u = 0; u < updates.size(); ++u) {
      const size_t index = (static_cast<__uint128_t>(updates[u].j) * inv_pow) % two_n;
      scatter_addmod(acc.data(), delta[u].data(), neg_delta[u].data(), index, q);
    }
    for (size_t k = 0; k < n; ++k) r_pow[k] = arith::mulmod(acc[k], ninv, q);
    poly::automorphism_coeff(r_pow.data(), n, keys.gen_pows[i], q, patched.data());
    intel::hexl::EltwiseAddMod(state.r_all[i].data(), state.r_all[i].data(),
                               patched.data(), n, q);
    // r_bar side
    std::fill(acc.begin(), acc.end(), uint64_t{0});
    for (size_t u = 0; u < updates.size(); ++u) {
      const size_t index = (static_cast<__uint128_t>(updates[u].j) * inv_pow) % two_n;
      scatter_addmod(acc.data(), delta[u].data(), neg_delta[u].data(),
                     (two_n - index) % two_n, q);
    }
    for (size_t k = 0; k < n; ++k) r_pow[k] = arith::mulmod(acc[k], ninv, q);
    poly::automorphism_coeff(r_pow.data(), n,
                              static_cast<uint32_t>(two_n - keys.gen_pows[i]), q,
                              patched.data());
    intel::hexl::EltwiseAddMod(state.r_bar_all[i].data(), state.r_bar_all[i].data(),
                               patched.data(), n, q);
  }
}

InspiringTables inspiring_full_convert(InspiringAggState state, const InspiringFullKeys &keys,
                               const PirParams &pir_params) {
  // Iterative fold with the PRE-ROTATED gen-5 key a-parts (keys.w_all / w_bar).
  // The NTT digit rows are STORED: they pair with the key b-halves in the
  // per-query inspiring_full_online MACC (b-halves are fresh every query). The fold
  // consumes `state` (taken by value: gadget decomposition is nonlinear, so the
  // caller's retained state must survive for future updates).
  const size_t half = keys.half;
  InspiringTables off;
  const size_t L = keys.ell_pack;
  off.bold_t.resize(half - 1);
  off.bold_t_bar.resize(half - 1);
  for (size_t ii = half - 1; ii-- > 0;) {  // ii = half-2 .. 0
    off.bold_t[ii] = a_fold(state.r_all[ii + 1], keys.w_all[ii], state.r_all[ii], L,
                            keys.base_log2, keys.approx, pir_params);
    off.bold_t_bar[ii] = a_fold(state.r_bar_all[ii + 1], keys.w_bar[ii],
                                state.r_bar_all[ii], L, keys.base_log2, keys.approx,
                                pir_params);
  }
  // Conjugation fold (Kconj rows, unrotated).
  off.bold_t_hat = a_fold(state.r_bar_all[0], keys.v_mask, state.r_all[0], L,
                          keys.base_log2, keys.approx, pir_params);
  off.a_hat = state.r_all[0];

  // Limb planes of the tables, flattened in the ONLINE MACC ORDER (t[i],
  // t_bar[i], ..., t_hat) -- must mirror inspiring_full_online's yb32 order.
  const auto &crt = pir_params.get_composite_rns();
  const size_t R = (2 * (half - 1) + 1) * L;
  for (size_t i = 0; i + 1 < half; ++i) {
    scatter_limbs(off.tabs32, off.bold_t[i].data(), L, (2 * i) * L, R, crt);
    scatter_limbs(off.tabs32, off.bold_t_bar[i].data(), L, (2 * i + 1) * L, R, crt);
  }
  scatter_limbs(off.tabs32, off.bold_t_hat.data(), L, (2 * (half - 1)) * L, R, crt);
  // The online pass reads only the planes; keep the tables once.
  off.bold_t = {};
  off.bold_t_bar = {};
  off.bold_t_hat = {};

  return off;
}


RlweCt inspiring_full_online(const std::vector<uint64_t> &b_values,
                        const InspiringTables &off, const InspiringFullKeys &keys,
                        const PirParams &pir_params) {
  const uint64_t q = pir_params.get_q();
  const size_t L = keys.ell_pack;
  // Per-query: digit tables x key b-rows, then the LWE b-values on top.
  std::vector<uint64_t> sum(n, 0);
  const auto &crt = pir_params.get_composite_rns();
  // Vectorized limb-plane MACC (see macc_limb_planes). Key b-rows are split
  // once per query (first call) and reused by every block.
  if (!keys.yb32_ready) {
    const size_t R = (2 * (keys.half - 1) + 1) * L;
    for (size_t i = 0; i + 1 < keys.half; ++i) {
      scatter_limbs(keys.yb32, keys.y_all[i].data(), L, (2 * i) * L, R, crt);
      scatter_limbs(keys.yb32, keys.y_bar[i].data(), L, (2 * i + 1) * L, R, crt);
    }
    scatter_limbs(keys.yb32, keys.z_body.data(), L, (2 * (keys.half - 1)) * L, R, crt);
    keys.yb32_ready = true;
  }
  macc_limb_planes(sum, off.tabs32, keys.yb32, (2 * (keys.half - 1) + 1) * L, crt);

  poly::ntt_inv(sum.data(), n, q);
  RlweCt out;
  out.resize(n);
  out.ntt_form = false;
  for (size_t j = 0; j < n; ++j)
    out.b[j] = (sum[j] + b_values[j] % q) % q;
  out.a = off.a_hat;
  return out;
}

// ---------------------------------------------------------------------------
// Partial packing (gamma <= n/2): single generator g = 2N/gamma + 1, orbit size
// gamma. Same skeleton as the full path with num_to_pack = gamma, mod_inv =
// gamma^{-1}, and no conjugation half (InspiRING packing_with_preprocessing_*).
// ---------------------------------------------------------------------------

InspiringKeys gen_inspiring_keys(const PirParams &pir_params, const RlweSk &sk,
                            size_t gamma, size_t ell_pack, size_t b_pack) {
  // g = 2n/gamma + 1 has order gamma only for a power-of-two gamma dividing n.
  assert(gamma > 0 && gamma <= n && n % gamma == 0 && std::has_single_bit(gamma) &&
         "gamma must be a power of two dividing the ring degree");
  InspiringKeys keys;
  keys.gamma = gamma;
  if (gamma == n) {
    keys.full = gen_pack_full_keys(pir_params, sk, ell_pack, b_pack);
    return keys;
  }

  const uint64_t q = pir_params.get_q();
  const size_t two_n = 2 * n;
  const uint32_t g = static_cast<uint32_t>(two_n / gamma + 1);  // ord(g) = gamma
  keys.ell_pack = ell_pack;
  keys.base_log2 = params::resolve_base(ell_pack, b_pack);
  keys.approx = params::is_approx(ell_pack, b_pack);
  // a-half from the fixed public seed (per-DB digit tables); noise fresh.
  rng::Csprng a_rng(seeds::inspiring_key_mask);
  rng::Csprng noise_rng = rng::Csprng::from_os();

  const bvks::KeySwitchKey W = build_inspiring_key(
      pir_params, sk, g, ell_pack, keys.base_log2, keys.approx, a_rng, noise_rng);

  keys.gen_pows.resize(gamma);
  uint64_t p = 1;
  for (size_t i = 0; i < gamma; ++i) {
    keys.gen_pows[i] = static_cast<uint32_t>(p);
    p = (p * g) % two_n;
  }

  const size_t L = ell_pack;
  keys.w_all.resize(gamma - 1);
  keys.y_all.resize(gamma - 1);
  for (size_t i = 0; i + 1 < gamma; ++i) {
    keys.w_all[i].resize(L * n);
    keys.y_all[i].resize(L * n);
    for (size_t r = 0; r < L; ++r) {
      poly::automorphism_ntt(W.a_part(r), n, keys.gen_pows[i],
                              keys.w_all[i].data() + r * n);
      poly::automorphism_ntt(W.b_part(r), n, keys.gen_pows[i],
                              keys.y_all[i].data() + r * n);
    }
  }

  return keys;
}

InspiringAggState inspiring_aggregate(const std::vector<std::vector<uint64_t>> &a_ct_tilde,
                            const InspiringKeys &keys, const PirParams &pir_params) {
  if (keys.gamma == n) return inspiring_full_aggregate(a_ct_tilde, keys.full, pir_params);

  const uint64_t q = pir_params.get_q();
  const size_t gamma = keys.gamma;
  const uint64_t ginv = arith::invmod(gamma % q, q);
  const size_t two_n = 2 * n;

  std::vector<std::vector<uint64_t>> negA(gamma, std::vector<uint64_t>(n));
  for (size_t j = 0; j < gamma; ++j)
    for (size_t k = 0; k < n; ++k)
      negA[j][k] = a_ct_tilde[j][k] ? q - a_ct_tilde[j][k] : 0;

  // gamma aggregation components over the g-orbit: r_all[i] = tau_{g^i}(gamma^{-1} *
  // sum_j X^{j * g^{-i}} * a_tilde[j]), i = 0..gamma-1. Single family: the
  // g-orbit covers all frames, so r_bar_all stays empty.
  InspiringAggState st;
  st.r_all.resize(gamma);
  std::vector<uint64_t> acc(n), r_pow(n);
  for (size_t i = 0; i < gamma; ++i) {
    const uint64_t inv_pow = keys.gen_pows[(gamma - i) % gamma];  // g^{-i} mod 2N
    std::fill(acc.begin(), acc.end(), uint64_t{0});
    for (size_t j = 0; j < gamma; ++j) {
      const size_t index = (static_cast<__uint128_t>(j) * inv_pow) % two_n;
      scatter_addmod(acc.data(), a_ct_tilde[j].data(), negA[j].data(), index, q);
    }
    for (size_t k = 0; k < n; ++k) r_pow[k] = arith::mulmod(acc[k], ginv, q);
    st.r_all[i].resize(n);
    poly::automorphism_coeff(r_pow.data(), n, keys.gen_pows[i], q, st.r_all[i].data());
  }
  return st;
}

void inspiring_aggregate_update(InspiringAggState &state, const InspiringKeys &keys,
                           const PirParams &pir_params,
                           const std::vector<InspiringRowUpdate> &updates) {
  if (keys.gamma == n)
    return inspiring_full_aggregate_update(state, keys.full, pir_params, updates);

  // Same batching as inspiring_full_aggregate_update: the normalize/automorph/add pass is
  // shared per frame, only the delta scatters are per-row.
  const uint64_t q = pir_params.get_q();
  const size_t gamma = keys.gamma;
  const uint64_t ginv = arith::invmod(gamma % q, q);
  const size_t two_n = 2 * n;

  std::vector<std::vector<uint64_t>> delta(updates.size(), std::vector<uint64_t>(n)),
      neg_delta(updates.size(), std::vector<uint64_t>(n));
  for (size_t u = 0; u < updates.size(); ++u)
    for (size_t k = 0; k < n; ++k) {
      delta[u][k] = (updates[u].new_row[k] + q - updates[u].old_row[k]) % q;
      neg_delta[u][k] = delta[u][k] ? q - delta[u][k] : 0;
    }
  std::vector<uint64_t> acc(n), r_pow(n), patched(n);
  for (size_t i = 0; i < gamma; ++i) {
    const uint64_t inv_pow = keys.gen_pows[(gamma - i) % gamma];
    std::fill(acc.begin(), acc.end(), uint64_t{0});
    for (size_t u = 0; u < updates.size(); ++u) {
      const size_t index = (static_cast<__uint128_t>(updates[u].j) * inv_pow) % two_n;
      scatter_addmod(acc.data(), delta[u].data(), neg_delta[u].data(), index, q);
    }
    for (size_t k = 0; k < n; ++k) r_pow[k] = arith::mulmod(acc[k], ginv, q);
    poly::automorphism_coeff(r_pow.data(), n, keys.gen_pows[i], q, patched.data());
    intel::hexl::EltwiseAddMod(state.r_all[i].data(), state.r_all[i].data(),
                               patched.data(), n, q);
  }
}

InspiringTables inspiring_convert(InspiringAggState state, const InspiringKeys &keys,
                                const PirParams &pir_params) {
  if (keys.gamma == n) return inspiring_full_convert(std::move(state), keys.full, pir_params);

  // Iterative fold against the pre-rotated single-key a-parts; digit rows
  // stored for the per-query MACC (see inspiring_full_convert on state-by-value).
  const size_t gamma = keys.gamma;
  InspiringTables off;
  const size_t L = keys.ell_pack;
  off.bold_t.resize(gamma - 1);
  for (size_t ii = gamma - 1; ii-- > 0;)
    off.bold_t[ii] = a_fold(state.r_all[ii + 1], keys.w_all[ii], state.r_all[ii], L,
                            keys.base_log2, keys.approx, pir_params);
  off.a_hat = state.r_all[0];

  // Limb planes in the online MACC order (t[0], t[1], ...).
  const auto &crt = pir_params.get_composite_rns();
  const size_t R = (gamma - 1) * L;
  for (size_t i = 0; i + 1 < gamma; ++i)
    scatter_limbs(off.tabs32, off.bold_t[i].data(), L, i * L, R, crt);
  off.bold_t = {};  // the online pass reads only the planes; keep the tables once

  return off;
}

InspiringTables inspiring_offline(const std::vector<std::vector<uint64_t>> &a_ct_tilde,
                                   const InspiringKeys &keys,
                                   const PirParams &pir_params) {
  return inspiring_convert(inspiring_aggregate(a_ct_tilde, keys, pir_params), keys, pir_params);
}

RlweCt inspiring_online(const std::vector<uint64_t> &b_values,
                         const InspiringTables &off, const InspiringKeys &keys,
                         const PirParams &pir_params) {
  if (keys.gamma == n) return inspiring_full_online(b_values, off, keys.full, pir_params);
  const uint64_t q = pir_params.get_q();
  std::vector<uint64_t> sum(n, 0);
  const auto &crt = pir_params.get_composite_rns();
  if (!keys.yb32_ready) {
    const size_t R = (keys.gamma - 1) * keys.ell_pack;
    for (size_t i = 0; i + 1 < keys.gamma; ++i)
      scatter_limbs(keys.yb32, keys.y_all[i].data(), keys.ell_pack, i * keys.ell_pack, R, crt);
    keys.yb32_ready = true;
  }
  macc_limb_planes(sum, off.tabs32, keys.yb32, (keys.gamma - 1) * keys.ell_pack, crt);

  poly::ntt_inv(sum.data(), n, q);
  RlweCt out;
  out.resize(n);
  out.ntt_form = false;
  for (size_t j = 0; j < n; ++j) out.b[j] = sum[j];
  for (size_t j = 0; j < keys.gamma; ++j)
    out.b[j] = (out.b[j] + b_values[j] % q) % q;
  out.a = off.a_hat;
  return out;
}

