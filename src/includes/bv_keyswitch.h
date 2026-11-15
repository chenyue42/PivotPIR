#pragma once

#include "csprng.h"
#include "params.h"
#include "gadget.h"
#include "rgsw.h"
#include "pir.h"
#include "rlwe.h"
#include <cstdint>
#include <map>
#include <vector>

namespace bvks {

// Key-switching key for one automorphism τ_k: the RLev RLev_s(-τ_k(s)), i.e.
// the ell rows {RLWE_s(-τ_k(s)·B^(ell-1-i))} in NTT form, stored in an RlevCt
// (each row is [b||a]), so the key-switch is the gadget product of τ_k(a) with
// the key. Built by encrypt_rlev(-τ_k(s), slot=0). Row i's b_part/a_part sit at
// offsets 0 / n in the row; a_part is the public mask half (from a public
// seed), b_part the secret-dependent half.
struct KeySwitchKey {
  uint32_t alpha = 0;
  RlevCt rlev; // ell rows, each [b||a] of size 2n, NTT form
  // Per-key gadget: the key switch reads these instead of the compile-time
  // params::key_switch, so key sets can differ (PivotPack keys at ell = 1, expansion
  // keys at key_switch.ell). gen_key_switch_key fills them.
  size_t ell = params::key_switch.ell;
  size_t base_log2 = 0;   // resolved base width (log2 B)
  bool approx = false;    // approximate decomposition (drops low bits)

  const uint64_t *b_part(size_t i) const { return rlev[i].data(); }
  const uint64_t *a_part(size_t i) const {
    return rlev[i].data() + params::degree;
  }
};

// Collection of BV key-switching keys.
//   Direct mode (chained == false): one key per tree level, looked up by its
//     galois exponent 2^r + 1 (the CDKS packing baseline).
//   MHKS mode (chained == true): `keys` holds one key per base generator (alpha ==
//     the generator), and `chains` maps each expansion-level target τ_k to the
//     ordered generator sequence that realizes it via chained single-step
//     key-switches. See bvks::mhks_shortest_chain / chain_a_side.
class KeySwitchKeySet {
public:
  std::vector<KeySwitchKey> keys;
  bool chained = false;
  std::map<uint32_t, std::vector<uint32_t>> chains;
  // The automorphism index applied at each relative expansion level. Level r
  // may use any index congruent to (n>>r)+1 modulo 2n/2^r, since all of them act
  // identically on the coefficients still present at that level (multiples of
  // 2^r). The relaxed index reached by the shortest generator chain is chosen, so
  // the chains are shorter. Empty means "use the canonical (n>>r)+1".
  std::vector<uint32_t> level_targets;

  const KeySwitchKey &get(uint32_t alpha) const;

  // Generator chain realizing τ_{target} (MHKS mode). Throws if the key set's
  // generators do not reach `target`; keygen stores only reachable targets.
  const std::vector<uint32_t> &chain_for(uint32_t target) const;
};

// ============================================================================
// Key generation (client side)
// ============================================================================

// One key-switching key for one automorphism index. The mask halves come from
// a_rng, the noise from noise_rng; pass the same rng for both when no public
// seed is involved. ell_ks/b_ks = 0 uses the config key-switch gadget.
KeySwitchKey gen_key_switch_key(const PirParams &pir_params, const RlweSk &sk,
                                  uint32_t alpha, rng::Csprng &a_rng,
                                  rng::Csprng &noise_rng, size_t ell_ks = 0,
                                  size_t b_ks = 0);

// PivotPIR's expansion generator for a tree of height h at ring degree n:
// 1 + n / 2^(h-1). Among all single generators it needs the fewest key
// switches, h * 2^(h-1) for the whole tree.
inline uint32_t expansion_generator(size_t n, size_t height) {
  return static_cast<uint32_t>((n >> (height - 1)) + 1);
}

// PivotPIR's expansion keys: one key for expansion_generator at the config
// tree height, chained to every level. Masks from seeds::expansion_key_mask,
// noise from rng.
KeySwitchKeySet gen_expand_keys(const PirParams &pir_params, const RlweSk &sk,
                                rng::Csprng &rng);

// The key-switch gadget. Digits are MSB first, as everywhere (gadget.h), so
// digit i pairs with key row i.
// The KS gadget the pipeline actually installs (gen_key_switch_key): log_B
// when approximate, else the exact base q_bits/ell + 1; and whether the site
// is approximate. Exposed so tests validate the SAME mode the pipeline runs.
size_t key_switch_base_log2(const PirParams &pir_params);

// Given the secret key, a generating set {g_1..g_G}, and the automorphism
// indices `targets` the server will need, outputs a KeySwitchKeySet holding:
//   (1) one key-switching key per generator, K_g = RLev_s(-tau_g(s)) -- the
//       only key material that exists;
//   (2) for each target eta, its CHAIN: the ordered generator sequence whose
//       product is eta (e.g. eta = a*a*b -> [a, a, b]), found by BFS over the
//       moves x -> x*g mod 2n (mhks_shortest_chain).
// The server applies tau_eta by replaying the chain: per element, one
// generator automorphism + one key switch with that generator's key. Throws
// if a target is not a product of the generators. The key a-halves come from
// the public seed `mask_seed`; every key set made under one secret needs its own
// seed (seeds::expansion_key_mask for expansion, seeds::pivotpack_key_mask for
// packing), or two sets share masks. ell_ks/b_ks = 0 uses the config key-switch
// gadget; nonzero picks a custom per-key gadget.
KeySwitchKeySet gen_ksk_with_chain(const PirParams &pir_params, const RlweSk &sk,
                                 const std::vector<uint32_t> &gens,
                                 const std::vector<uint32_t> &targets,
                                 rng::Seed mask_seed, rng::Csprng &rng,
                                 size_t ell_ks = 0, size_t b_ks = 0);

// Given the secret key, a generating set, and the tree height, outputs
// gen_ksk_with_chain for the expansion tree's per-level automorphisms (level r
// canonically n/2^r + 1, relaxed to the cheapest member of its admissible
// coset; see mhks_relaxed_targets). ell_ks/b_ks = 0 uses the config key-switch
// gadget; nonzero picks a custom per-key gadget (e.g. the packing gadget, so
// one key can serve both packing and expansion).
KeySwitchKeySet gen_expand_keys(const PirParams &pir_params, const RlweSk &sk,
                                   const std::vector<uint32_t> &gens,
                                   size_t height, rng::Csprng &rng,
                                   size_t ell_ks = 0, size_t b_ks = 0);

// ============================================================================
// Multi-hop key switching (MHKS) chain search
// ============================================================================

// Shortest chain over moves (x -> x*g for g in gens) on the odd residues mod
// two_n, taking 1 -> target. Returns the ordered generator values to apply
// (left-to-right); applying τ_{w[0]}, τ_{w[1]}, ... composes to τ_target. Returns
// an empty vector if target is unreachable without inverse moves (caller checks).
// target == 1 also yields an empty chain (the identity).
std::vector<uint32_t> mhks_shortest_chain(const std::vector<uint32_t> &gens,
                                        uint32_t target, uint32_t two_n);

// Shortest chain length to every odd residue x mod two_n over the moves
// x -> x*g (breadth-first from 1): len[x >> 1], or -1 if x is unreachable.
std::vector<int> mhks_chain_lengths(const std::vector<uint32_t> &gens, uint32_t two_n);
// The member of the coset {start, start + step, ...} below two_n with the
// shortest chain (ties: the smallest), or 0 if none is reachable.
uint32_t mhks_best_in_coset(const std::vector<int> &len, uint32_t start, uint32_t step,
                            uint32_t two_n);

// The relaxed automorphism index for each level r = 0 .. height-1. Level r
// admits any index congruent to (n>>r)+1 modulo 2n/2^r; among those reachable
// over `gens`, this returns the one with the shortest chain (ties: smallest
// index). If no admissible index is reachable, the canonical (n>>r)+1 is left in
// place and the caller's coverage check reports it.
std::vector<uint32_t> mhks_relaxed_targets(const std::vector<uint32_t> &gens,
                                          size_t height, uint32_t two_n);

// ============================================================================
// Key-switching operation (server side)
// ============================================================================

// Apply automorphism τ_k to `ct` and key-switch back to the original secret key
// using BV. Modifies `ct` in place. `ct` must be in coefficient form on entry
// and remains in coefficient form on return.
void substitution_step(RlweCt &ct, uint32_t alpha,
                             const KeySwitchKey &key,
                             const PirParams &pir_params);

// a/b-separated key-switch (MHKS online-precompute). a_side does the data-
// independent half on the a (pseudorandom) polynomial, in coefficient form,
// and emits the key's ell NTT digits (row-major, ell contiguous n-blocks).
// b_side consumes those digits and the data polynomial b in NTT form, and
// permutes it in the NTT domain. Together they equal substitution_step, up to
// the NTT of b.
void substitution_a_side(const uint64_t *a, uint32_t alpha,
                      const KeySwitchKey &key, const PirParams &pir_params,
                      uint64_t *a_out, uint64_t *digits_ntt);
// b_side updates b_ntt in place (the online hot path; uses reusable buffers).
void substitution_b_side(uint64_t *b_ntt, uint32_t alpha,
                      const KeySwitchKey &key, const PirParams &pir_params,
                      const uint64_t *digits_ntt);

// The gadget correction alone: delta_out = sum_i digits_ntt[i] * key.b_part(i)
// (NTT domain). This equals the full b-side result for a ciphertext whose data
// half is zero (the automorphism of zero is zero); substitution_b_side composes
// it with the permuted input. delta_out must hold n words.
void substitution_b_correction(uint64_t *delta_out, const KeySwitchKey &key,
                               const PirParams &pir_params,
                               const uint64_t *digits_ntt);

// Per-expansion-node a/b split over the MHKS chain.
//   chain_a_side : the SHARED (data-independent, offline) producer --
//     advances ct.a and returns the concatenated per-step NTT digits.
//   chain_b_side_rotate_ct : the online consumer that realizes the chain by
//     ROTATING THE CIPHERTEXT -- walks the chain, permuting b each step and
//     consuming the digits in place. One of two b-side methods (the other is
//     chain_b_side_rotate_key below, "rotate the key"), same bit-exact output.
// For non-MHKS keys the chain is the single element.
std::vector<uint64_t> chain_a_side(RlweCt &ct, uint32_t alpha,
                                             const KeySwitchKeySet &keys,
                                             const PirParams &pir_params);
void chain_b_side_rotate_ct(uint64_t *b, uint32_t alpha,
                            const KeySwitchKeySet &keys, const PirParams &pir_params,
                            const std::vector<uint64_t> &node_digits);

// "Rotate the key" b-side (WhisPIR Alg 3): the per-step permutations are folded
// onto the keys/digits, so b is permuted ONCE to `target` and the whole chain is
// a single fused inner product. `rot_digits` are the node's target-frame digits
// (chain digits rotated by the suffix products R_s, global precompute) and
// `rot_keyb` the matching suffix-rotated key b-parts; both are `n_rows = |chain| *
// key_switch.ell` contiguous n-blocks in NTT form. b_ntt updated in place. Bit-exact to
// chain_b_side_rotate_ct (see test_mhks_rotkey).
void chain_b_side_rotate_key(uint64_t *b_ntt, uint32_t target,
                             const uint64_t *rot_digits, const uint64_t *rot_keyb,
                             size_t n_rows, const PirParams &pir_params);

} // namespace bvks
