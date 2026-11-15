#include "bv_keyswitch.h"
#include "compress_expand.h"
#include "gadget.h"
#include "params.h"
#include "poly.h"
#include "hexl/hexl.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <deque>
#include <stdexcept>

namespace bvks {

// log2 B of the key-switch gadget (ell, B) = params::key_switch. Exact
// default: floor(q_bits / ell) + 1. The +1 gives B^ell > q, so the
// signed-digit decomposition has room to absorb carries without leaving a
// residue in the discarded ell-th digit (Spiral's get_bits_per). Approximate
// mode: log_B != 0 fixes the base and drops the low q_bits - ell * log_B
// bits. Smaller digits mean less gadget-product
// noise, at the cost of a rounding error eps*tau(s). This uses
// gadget::decompose_poly with approx = true, the same as the other approx sites.
size_t key_switch_base_log2(const PirParams &pir_params) {
  if constexpr (params::key_switch.log_B != 0) return params::key_switch.log_B;
  const size_t q_bits = pir_params.get_ct_mod_width();
  return q_bits / params::key_switch.ell + 1;
}

// ----------------------------------------------------------------------------
// KeySwitchKeySet lookups
// ----------------------------------------------------------------------------

const KeySwitchKey &KeySwitchKeySet::get(uint32_t alpha) const {
  for (auto &k : keys) {
    if (k.alpha == alpha)
      return k;
  }
  throw std::out_of_range("KeySwitchKeySet::get: alpha not found");
}

const std::vector<uint32_t> &KeySwitchKeySet::chain_for(uint32_t target) const {
  const auto it = chains.find(target);
  if (it == chains.end())
    throw std::runtime_error(
        "MHKS: no generator chain for target " + std::to_string(target) +
        " (unreachable over the key set's generators).");
  return it->second;
}

// ----------------------------------------------------------------------------
// Key generation (client side)
// ----------------------------------------------------------------------------

// Two-rng core: the RLev a-parts (public CRS) come from a_rng, the noise from
// noise_rng. Passing the same rng for both is also valid.
// The KSK is RLev_s(-τ_k(s)) -- one encrypt_rlev with the
// key-switch gadget (params::key_switch).
KeySwitchKey gen_key_switch_key(const PirParams &pir_params,
                                         const RlweSk &sk, uint32_t alpha,
                                         rng::Csprng &a_rng,
                                         rng::Csprng &noise_rng,
                                         size_t ell_ks, size_t b_ks) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();

  // τ_k(s) in coefficient form -- the message of the RLev. The secret is stored
  // NTT-form, so INTT once then apply the automorphism on coefficients.
  std::vector<uint64_t> tau_s_coeff(n);
  std::memcpy(tau_s_coeff.data(), sk.data.data(), n * sizeof(uint64_t));
  poly::ntt_inv(tau_s_coeff.data(), n, q);
  std::vector<uint64_t> s_coeff = tau_s_coeff;
  poly::automorphism_coeff(s_coeff.data(), n, alpha, q, tau_s_coeff.data());
  // Paper convention (phase = b - a*s): the key encrypts -tau(s) so the server's
  // "add the gadget product" shape stays unchanged while realizing b' = tau(b),
  // phase' = tau(b) - tau(a)*tau(s). This equals the paper's key switch
  // (0, b) - a (.) RLev_s(tau_k(s)): the gadget product is linear in the key
  // message, so folding the sign into the key at keygen lets every
  // gadget-product site (key switch, external product, conversion) reuse
  // the same multiply-add kernel.
  for (size_t i = 0; i < n; i++)
    tau_s_coeff[i] = tau_s_coeff[i] ? q - tau_s_coeff[i] : 0;

  // RLev_s(-τ_k(s)), slot 0 (message in the phase). Gadget: the config
  // params::key_switch when ell_ks == 0, otherwise the caller's custom (ell_ks, b_ks) --
  // stored IN the key so every key-switch site reads the right decomposition.
  KeySwitchKey ksk;
  ksk.alpha = alpha;
  if (ell_ks == 0) {
    ksk.ell = params::key_switch.ell;
    ksk.base_log2 = key_switch_base_log2(pir_params);
    ksk.approx = params::is_approx(params::key_switch);
  } else {
    const size_t q_bits = pir_params.get_ct_mod_width();
    ksk.ell = ell_ks;
    ksk.base_log2 = b_ks ? b_ks : q_bits / ell_ks + 1;
    ksk.approx = b_ks && ell_ks * b_ks < q_bits;
  }
  Gadget ks_gsw(pir_params, ksk.ell, ksk.base_log2, ksk.approx);
  ksk.rlev = encrypt_rlev(ks_gsw, tau_s_coeff, sk, /*slot=*/0, a_rng, noise_rng);
  return ksk;
}


KeySwitchKeySet gen_ksk_with_chain(const PirParams &pir_params, const RlweSk &sk,
                                 const std::vector<uint32_t> &gens,
                                 const std::vector<uint32_t> &targets,
                                 rng::Seed mask_seed, rng::Csprng &rng,
                                 size_t ell_ks, size_t b_ks) {
  constexpr size_t n = params::degree;
  const uint32_t two_n = static_cast<uint32_t>(2 * n);

  bvks::KeySwitchKeySet keys;
  keys.chained = true;
  keys.keys.reserve(gens.size());
  // Key a-halves from the caller's public seed (CRS), so the server can
  // precompute everything that reads only the masks. Noise from `rng`.
  rng::Csprng a_rng(mask_seed);
  for (uint32_t g : gens)
    keys.keys.push_back(
        gen_key_switch_key(pir_params, sk, g, a_rng, rng, ell_ks, b_ks));

  for (uint32_t target : targets) {
    std::vector<uint32_t> chain = mhks_shortest_chain(gens, target, two_n);
    if (chain.empty() && target != 1)
      throw std::runtime_error("gen_ksk_with_chain: target " + std::to_string(target) +
                               " unreachable over the generators");
    keys.chains.emplace(target, std::move(chain));
  }
  return keys;
}

KeySwitchKeySet gen_expand_keys(const PirParams &pir_params, const RlweSk &sk,
                                   const std::vector<uint32_t> &gens,
                                   size_t height, rng::Csprng &rng,
                                   size_t ell_ks, size_t b_ks) {
  constexpr size_t n = params::degree;
  // Each level uses a relaxed target (any index congruent to (n>>r)+1 modulo
  // 2n/2^r acts identically on the surviving coefficients), reached by a shorter
  // chain. level_targets tells the per-node step which index to apply.
  std::vector<uint32_t> targets =
      mhks_relaxed_targets(gens, height, static_cast<uint32_t>(2 * n));
  KeySwitchKeySet keys =
      gen_ksk_with_chain(pir_params, sk, gens, targets, seeds::expansion_key_mask,
                         rng, ell_ks, b_ks);
  keys.level_targets = std::move(targets);
  return keys;
}

KeySwitchKeySet gen_expand_keys(const PirParams &pir_params, const RlweSk &sk,
                                rng::Csprng &rng) {
  const size_t height = pir_params.get_expan_height();
  const std::vector<uint32_t> gens{expansion_generator(params::degree, height)};
  return gen_expand_keys(pir_params, sk, gens, height, rng);
}

namespace {
// The one breadth-first search both chain functions share: explore the moves
// x -> x*g (mod 2n) from 1 and record, for every reachable odd residue, its
// distance and its BFS parent (previous residue and the generator used).
struct ChainBfs {
  std::vector<int> dist;  // -1 = not reachable from 1 over the generators
  std::vector<uint32_t> par_node, par_gen;
};
ChainBfs chain_bfs(const std::vector<uint32_t> &gens, uint32_t two_n) {
  const uint32_t n = two_n >> 1;
  auto idx = [](uint32_t x) { return x >> 1; };  // odd residue -> [0, n)
  ChainBfs b{std::vector<int>(n, -1), std::vector<uint32_t>(n, 0),
             std::vector<uint32_t>(n, 0)};
  std::deque<uint32_t> queue;
  b.dist[idx(1)] = 0;
  queue.push_back(1);
  while (!queue.empty()) {
    const uint32_t x = queue.front();
    queue.pop_front();
    for (uint32_t g : gens) {
      const uint32_t y =
          static_cast<uint32_t>((static_cast<uint64_t>(x) * g) % two_n);
      if (b.dist[idx(y)] == -1) {
        b.dist[idx(y)] = b.dist[idx(x)] + 1;
        b.par_node[idx(y)] = x;
        b.par_gen[idx(y)] = g;
        queue.push_back(y);
      }
    }
  }
  return b;
}
}  // namespace

std::vector<int> mhks_chain_lengths(const std::vector<uint32_t> &gens, uint32_t two_n) {
  return chain_bfs(gens, two_n).dist;
}

uint32_t mhks_best_in_coset(const std::vector<int> &len, uint32_t start, uint32_t step,
                            uint32_t two_n) {
  int best_len = -1;
  uint32_t best = 0;
  for (uint32_t x = start; x < two_n; x += step) {
    const int d = len[x >> 1];
    if (d != -1 && (best_len == -1 || d < best_len)) {
      best_len = d;
      best = x;
    }
  }
  return best;
}

std::vector<uint32_t> mhks_relaxed_targets(const std::vector<uint32_t> &gens,
                                          size_t height, uint32_t two_n) {
  // Level r admits the coset (n>>r)+1 modulo 2n/2^r. Fall back to the
  // canonical index if no member is reachable; the caller's coverage check
  // reports it.
  const uint32_t n = two_n >> 1;
  const std::vector<int> len = mhks_chain_lengths(gens, two_n);
  std::vector<uint32_t> out(height);
  for (size_t r = 0; r < height; ++r) {
    const uint32_t eta_r = static_cast<uint32_t>((n >> r) + 1);
    const uint32_t best = mhks_best_in_coset(len, eta_r, two_n >> r, two_n);
    out[r] = best ? best : eta_r;
  }
  return out;
}

std::vector<uint32_t> mhks_shortest_chain(const std::vector<uint32_t> &gens,
                                         uint32_t target, uint32_t two_n) {
  auto idx = [](uint32_t x) { return x >> 1; };
  const ChainBfs b = chain_bfs(gens, two_n);

  std::vector<uint32_t> chain;
  if (target != 1 && b.dist[idx(target)] == -1) return chain;  // unreachable
  uint32_t cur = target;
  while (cur != 1) {
    chain.push_back(b.par_gen[idx(cur)]);
    cur = b.par_node[idx(cur)];
  }
  std::reverse(chain.begin(), chain.end());
  return chain;
}

// ----------------------------------------------------------------------------
// Server-side apply
// ----------------------------------------------------------------------------

// Scratch buffers, reused across calls so the key switches do not allocate.
// They are thread_local: two threads may run key switches at once, each on
// its own buffers.
namespace {
struct GaloisBuffers {
  std::vector<uint64_t> b_perm, a_perm, delta_a, delta_b, tmp;
  std::vector<uint64_t> digits;  // key_switch.ell contiguous n-blocks (row-major)
  std::vector<int64_t> dwork;    // centred working values for the decomposition
};
thread_local GaloisBuffers g_galois_buffers;
}  // namespace

// Combined apply (automorphism + key switch in one pass): signed gadget
// decomposition, tight noise.
void substitution_step(RlweCt &ct, uint32_t alpha,
                                       const KeySwitchKey &key,
                                       const PirParams &pir_params) {
  assert(key.alpha == alpha);
  assert(!ct.ntt_form);
  constexpr size_t n = params::degree;
  const uint64_t q_val = pir_params.get_q();
  const size_t L = key.ell;                  // per-key gadget
  const size_t base_log2 = key.base_log2;

  const size_t q_bits = pir_params.get_ct_mod_width();

  GaloisBuffers &s = g_galois_buffers;
  if (s.b_perm.size() != n) {
    s.b_perm.resize(n);
    s.a_perm.resize(n);
    s.delta_a.resize(n);
    s.delta_b.resize(n);
    s.tmp.resize(n);
    s.dwork.resize(n);
  }
  if (s.digits.size() < L * n) s.digits.resize(L * n);
  uint64_t *const b_perm = s.b_perm.data();
  uint64_t *const a_perm = s.a_perm.data();
  uint64_t *const delta_b = s.delta_b.data();
  uint64_t *const delta_a = s.delta_a.data();
  uint64_t *const tmp = s.tmp.data();
  uint64_t *const digits = s.digits.data();

  poly::automorphism_coeff(ct.b.data(), n, alpha, q_val, b_perm);
  poly::automorphism_coeff(ct.a.data(), n, alpha, q_val, a_perm);

  // digits row i (= digits + i*n) pairs with RLev row i (B^(ell-1-i), MSB-first),
  // matching the shared primitive's out_rows[0] = highest power. The accumulation
  // below IS the gadget product <g^{-1}(τa), RLev_s(τ(s))>, with the b-/a-parts
  // being the b-/a-slot of each RLev row.
  gadget::decompose_ntt(a_perm, n, q_val, L, base_log2, q_bits, key.approx, digits,
                        s.dwork.data());
  auto digit = [&](size_t i) { return digits + i * n; };
  poly::ntt_inner_product(delta_b, L, digit, [&](size_t i) { return key.b_part(i); }, tmp, n, q_val);
  poly::ntt_inner_product(delta_a, L, digit, [&](size_t i) { return key.a_part(i); }, tmp, n, q_val);

  poly::ntt_inv(delta_b, n, q_val);
  poly::ntt_inv(delta_a, n, q_val);

  intel::hexl::EltwiseAddMod(b_perm, b_perm, delta_b, n, q_val);

  std::memcpy(ct.b.data(), b_perm, n * sizeof(uint64_t));
  std::memcpy(ct.a.data(), delta_a, n * sizeof(uint64_t));
}

// ----------------------------------------------------------------------------
// a/b-separated key-switch (MHKS online-precompute foundation).
//
// substitution_step does both halves of τ_k(ct)+key-switch in one pass.
// These two functions split it along the data-(in)dependence boundary so the
// expensive, data-INDEPENDENT half (decompose + digit-NTT) can be precomputed:
//   a_side: a (the pseudorandom half) -> a_out, and EMITS the key_switch.ell NTT digits.
//   b_side: b (the data half) + those digits -> b_out.
// Composing a_side then b_side reproduces substitution_step exactly.
// `digits_ntt` is key_switch.ell contiguous n-blocks (row-major), NTT form.

// Reusable buffers for the a-side (the pack tree and the expansion tree call it
// once per node, so per-call buffers would be thousands of allocations).
namespace {
struct GaloisABuffers {
  std::vector<uint64_t> a_perm, delta_a, tmp;
  std::vector<int64_t> dwork;
};
thread_local GaloisABuffers g_aside_buffers;
}  // namespace

void substitution_a_side(const uint64_t *a, uint32_t alpha,
                      const KeySwitchKey &key, const PirParams &pir_params,
                      uint64_t *a_out, uint64_t *digits_ntt) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const size_t L = key.ell;                  // per-key gadget
  const size_t base_log2 = key.base_log2;
  const size_t q_bits = pir_params.get_ct_mod_width();

  GaloisABuffers &s = g_aside_buffers;
  if (s.a_perm.size() != n) {
    s.a_perm.resize(n);
    s.delta_a.resize(n);
    s.tmp.resize(n);
    s.dwork.resize(n);
  }
  poly::automorphism_coeff(a, n, alpha, q, s.a_perm.data());

  gadget::decompose_ntt(s.a_perm.data(), n, q, L, base_log2, q_bits, key.approx,
                        digits_ntt, s.dwork.data());
  poly::ntt_inner_product(s.delta_a.data(), L, [&](size_t i) { return digits_ntt + i * n; },
                    [&](size_t i) { return key.a_part(i); }, s.tmp.data(), n, q);
  poly::ntt_inv(s.delta_a.data(), n, q);
  std::memcpy(a_out, s.delta_a.data(), n * sizeof(uint64_t));
}

// Reusable buffers for the online b-side (avoids per-call allocation).
namespace {
struct GaloisBBuffers {
  std::vector<uint64_t> b_perm, delta_b, tmp;
};
thread_local GaloisBBuffers g_bside_buffers;
}  // namespace

// NTT-domain: `b_ntt` stays in NTT across the whole chain. The automorphism is an
// NTT-coefficient permutation (no transform), and δ_b is already in NTT (digits *
// ksk_b), so no step needs an inverse NTT.
void substitution_b_correction(uint64_t *delta_out, const KeySwitchKey &key,
                               const PirParams &pir_params,
                               const uint64_t *digits_ntt) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();

  GaloisBBuffers &s = g_bside_buffers;
  if (s.tmp.size() != n) s.tmp.resize(n);
  poly::ntt_inner_product(delta_out, key.ell, [&](size_t i) { return digits_ntt + i * n; },
                    [&](size_t i) { return key.b_part(i); }, s.tmp.data(), n, q);
}

void substitution_b_side(uint64_t *b_ntt, uint32_t alpha, const KeySwitchKey &key,
                      const PirParams &pir_params, const uint64_t *digits_ntt) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();

  GaloisBBuffers &s = g_bside_buffers;
  if (s.b_perm.size() != n) {
    s.b_perm.resize(n);
    s.delta_b.resize(n);
    s.tmp.resize(n);
  }
  // NTT-domain automorphism: a precomputed permutation plus sign, no transform.
  // b_ntt is read into b_perm before being overwritten, so out != in is safe.
  poly::automorphism_ntt(b_ntt, n, alpha, s.b_perm.data());
  substitution_b_correction(s.delta_b.data(), key, pir_params, digits_ntt);
  intel::hexl::EltwiseAddMod(b_ntt, s.b_perm.data(), s.delta_b.data(), n, q);
}


// The chain of one target, without building a vector for the common single-step
// case: `single` backs the one-element chain of a direct (non-MHKS) key set.
namespace {
inline const uint32_t *chain_of(const KeySwitchKeySet &keys, uint32_t alpha,
                                const uint32_t &single, size_t &len) {
  if (!keys.chained) {
    len = 1;
    return &single;
  }
  const std::vector<uint32_t> &c = keys.chain_for(alpha);
  len = c.size();
  return c.data();
}
// Reusable buffer for the chain a-side (one buffer, reused across nodes).
thread_local std::vector<uint64_t> g_chain_a_next;
}  // namespace

// Chain-level a/b split: tau_{alpha} as a chain of single-step key switches
// over the base generators (one step for a direct key set). chain_a_side
// advances ct.a through every step and returns the concatenated per-step NTT
// digits (chain length * ell * n); chain_b_side_rotate_ct advances ct.b
// consuming them.
std::vector<uint64_t> chain_a_side(RlweCt &ct, uint32_t alpha,
                                             const KeySwitchKeySet &keys,
                                             const PirParams &pir_params) {
  constexpr size_t n = params::degree;
  size_t chain_len = 0;
  const uint32_t *chain = chain_of(keys, alpha, alpha, chain_len);
  size_t total_rows = 0;
  for (size_t s = 0; s < chain_len; ++s)
    total_rows += keys.get(chain[s]).ell;  // per-key gadget length
  std::vector<uint64_t> digits(total_rows * n);
  if (g_chain_a_next.size() != n) g_chain_a_next.resize(n);
  size_t off = 0;
  for (size_t s = 0; s < chain_len; ++s) {
    const KeySwitchKey &k = keys.get(chain[s]);
    substitution_a_side(ct.a.data(), chain[s], k, pir_params, g_chain_a_next.data(),
                     digits.data() + off);
    std::memcpy(ct.a.data(), g_chain_a_next.data(), n * sizeof(uint64_t));
    off += k.ell * n;
  }
  return digits;
}

void chain_b_side_rotate_key(uint64_t *b_ntt, uint32_t target,
                             const uint64_t *rot_digits, const uint64_t *rot_keyb,
                             size_t n_rows, const PirParams &pir_params) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();

  GaloisBBuffers &s = g_bside_buffers;
  if (s.b_perm.size() != n) {
    s.b_perm.resize(n);
    s.delta_b.resize(n);
    s.tmp.resize(n);
  }
  // One gather to the target frame (no per-step permutation).
  poly::automorphism_ntt(b_ntt, n, target, s.b_perm.data());

  // Single inner product over all n_rows = |chain|*key_switch.ell pre-rotated (digit, key.b)
  // rows. Per-term HEXL calls (vectorized multiply and reduce) are faster here
  // than a lazy scalar uint128 accumulator, because with q near 2^60 the uint128
  // products do not vectorize.
  poly::ntt_inner_product(s.delta_b.data(), n_rows, [&](size_t r) { return rot_digits + r * n; },
                    [&](size_t r) { return rot_keyb + r * n; }, s.tmp.data(), n, q);
  intel::hexl::EltwiseAddMod(b_ntt, s.b_perm.data(), s.delta_b.data(), n, q);
}

void chain_b_side_rotate_ct(uint64_t *b, uint32_t alpha,
                            const KeySwitchKeySet &keys, const PirParams &pir_params,
                            const std::vector<uint64_t> &node_digits) {
  constexpr size_t n = params::degree;
  size_t chain_len = 0;
  const uint32_t *chain = chain_of(keys, alpha, alpha, chain_len);
  size_t off = 0;
  for (size_t s = 0; s < chain_len; ++s) {
    const KeySwitchKey &k = keys.get(chain[s]);
    substitution_b_side(b, chain[s], k, pir_params, node_digits.data() + off);
    off += k.ell * n;
  }
}


} // namespace bvks
