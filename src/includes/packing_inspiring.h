#pragma once
#include "bv_keyswitch.h"
#include "lwe.h"
#include "limb_planes.h"
#include "pir.h"
#include "rlwe.h"
#include <cstdint>
#include <vector>

// The full-ring (gamma = n) functions (gen_pack_full_keys, pack_full_*) are the
// engine behind the pack_gamma_* layer. Callers use pack_gamma_* with gamma = n,
// which dispatches to them with identical keys and identical code. The structs stay
// public because InspiringKeys embeds InspiringFullKeys and the offline state types
// are shared.
struct InspiringFullKeys {
  size_t half = 0;  // N/2
  // Packing gadget (independent of the config's key_switch.ell). InspiRING uses t_exp_left=3;
  // ours can be exact-signed (b_pack=0) or approximate (b_pack>0, drops low bits).
  // The key rows and the a-side decomposition share this gadget.
  size_t ell_pack = 0;       // number of gadget digits (InspiRING t_exp_left)
  size_t base_log2 = 0;    // resolved base bit-width
  bool   approx = false;   // approximate (dropped-low-bits) decomposition
  std::vector<uint32_t> gen_pows;  // 5^i mod 2N, i = 0..N-1
  // Each entry / buffer below is ell_pack contiguous N-blocks in NTT form. The
  // a-rows are public (from seeds::inspiring_key_mask) and feed the offline tables; the
  // b-rows are the query's fresh key material and feed the online pass.
  std::vector<std::vector<uint64_t>> w_all;   // rotate(K5.a, 5^i),      i=0..half-2 (offline)
  std::vector<std::vector<uint64_t>> w_bar;   // rotate(K5.a, 2N-5^i),   i=0..half-2 (offline)
  std::vector<uint64_t>              v_mask;  // Kconj.a (identity)                   (offline)
  std::vector<std::vector<uint64_t>> y_all;   // rotate(K5.b, 5^i),      i=0..half-2 (online)
  std::vector<std::vector<uint64_t>> y_bar;   // rotate(K5.b, 2N-5^i),   i=0..half-2 (online)
  std::vector<uint64_t>              z_body;  // Kconj.b (identity)                   (online)
  // Per-query cache: the key b-rows split into RNS limb planes (u32), flattened
  // in the online MACC order (y_all[i], y_bar[i], ..., z_body). Built lazily on
  // the first inspiring_full_online call and reused by every block of the same query
  // (composite-q configs only). Mutable = memoization, not state.
  mutable std::vector<uint32_t> yb32[2];
  mutable bool yb32_ready = false;
};

// Per-DB precompute: a_hat = the packed a (coeff form) + the NTT digit tables
// from the a-side fold. The tables depend only on the DB hint a-parts and the
// key a-halves; the a-halves come from seeds::inspiring_key_mask, so the
// tables are valid per-DB, across clients and queries. The key b-halves arrive
// fresh with every query, because the client MUST use a fresh secret per query
// (reusing a secret against the fixed hint matrix A would let the server
// detect equal queries).
// The per-query work is pack_*_online: tables x key-b-rows MACC + b_values add.
struct InspiringTables {
  std::vector<uint64_t> a_hat;                    // packed a (coeff, N)
  // With q = q1*q2 the tables are kept only as their limb planes (tabs32) and
  // the 64-bit forms below are emptied after the split; a prime q keeps them.
  std::vector<std::vector<uint64_t>> bold_t;      // [i] L*N NTT digit rows
  std::vector<std::vector<uint64_t>> bold_t_bar;  // [i] L*N NTT (full pack only)
  std::vector<uint64_t> bold_t_hat;               // L*N NTT (full pack only)
  // The same digit tables split into RNS limb planes (u32), flattened in the
  // online MACC order -- the form the vectorized limb MACC consumes (composite-q
  // configs; same total bytes as the u64 tables they mirror).
  std::vector<uint32_t> tabs32[2];
};

// The pack offline splits at its natural seam: the LINEAR aggregation over the
// input rows (InsPIRe Stage 2; patchable when one row changes) followed by the
// NONLINEAR conversion (InsPIRe Stage 3, iterative key switching; must rerun
// after any input change). Retaining the aggregation state per block is what
// makes single-entry DB updates cheap: patch the state in O(gamma*n), rerun
// only the conversion.
struct InspiringAggState {
  std::vector<std::vector<uint64_t>> r_all, r_bar_all;  // coeff form, per component
};

// One changed row of a block: index j within the block, the trivial-embedded
// a-part (coeff form) before and after.
struct InspiringRowUpdate {
  size_t j;
  std::vector<uint64_t> old_row, new_row;
};



// ---------------------------------------------------------------------------
// Partial packing: gamma <= N/2 LWEs -> one RLWE, values at coefficients
// 0..gamma-1 (block layout, scale Δ). Single generator g = 2N/gamma + 1 (orbit
// size exactly gamma, all inside <5>): ONE key W = RLev_s(-τ_g(s)) pre-rotated by
// g^i, i = 0..gamma-2; no conjugation key. Mirrors InspiRING
// packing_with_preprocessing_{offline,online} (the num_to_pack < poly_len path):
// gamma aggregation components, gamma^{-1} normalization on the noise-free a-side,
// gamma-1 iterative key switches. gamma == N dispatches to the full two-key path.
// ---------------------------------------------------------------------------
struct InspiringKeys {
  size_t gamma = 0;
  InspiringFullKeys full;  // populated iff gamma == params::degree
  // Partial-mode fields (gamma <= N/2):
  size_t ell_pack = 0;
  size_t base_log2 = 0;
  bool   approx = false;
  std::vector<uint32_t> gen_pows;                   // g^i mod 2N, i = 0..gamma-1
  std::vector<std::vector<uint64_t>> w_all, y_all;  // rotated a-/b-parts, i = 0..gamma-2
  // Per-query limb-plane cache of y_all (see InspiringFullKeys::yb32).
  mutable std::vector<uint32_t> yb32[2];
  mutable bool yb32_ready = false;
};

InspiringKeys gen_inspiring_keys(const PirParams &pir_params, const RlweSk &sk,
                            size_t gamma, size_t ell_pack = params::inspiring_pack.ell,
                            size_t b_pack = params::inspiring_pack.log_B);

// a_ct_tilde has gamma entries (the a-part of each trivial embedding, coeff form).
InspiringTables inspiring_offline(const std::vector<std::vector<uint64_t>> &a_ct_tilde,
                                   const InspiringKeys &keys,
                                   const PirParams &pir_params);

// The same linear/nonlinear seam as the full pack (see InspiringAggState above),
// for any gamma: aggregation (state retained, r_bar_all unused when gamma < n),
// conversion,
// and the batched row patch. gamma == n dispatches to the full-pack trio.
InspiringAggState inspiring_aggregate(const std::vector<std::vector<uint64_t>> &a_ct_tilde,
                            const InspiringKeys &keys, const PirParams &pir_params);
InspiringTables inspiring_convert(InspiringAggState state, const InspiringKeys &keys,
                                const PirParams &pir_params);
void inspiring_aggregate_update(InspiringAggState &state, const InspiringKeys &keys,
                           const PirParams &pir_params,
                           const std::vector<InspiringRowUpdate> &updates);

// b_values has gamma entries; output phase coefficient j (< gamma) = phase of lwe_j.
RlweCt inspiring_online(const std::vector<uint64_t> &b_values,
                         const InspiringTables &off, const InspiringKeys &keys,
                         const PirParams &pir_params);


