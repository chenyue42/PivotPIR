#include "compress_expand.h"
#include "bv_keyswitch.h"
#include "gadget.h"
#include "arith.h"
#include "poly.h"
#include "hexl/hexl.hpp"
#include <bit>
#include <cassert>
#include <cstring>
#include <stdexcept>

std::vector<RlweCt> compress_constants(const PirParams &pir_params,
                                       const RlweSk &sk,
                                       const std::vector<uint64_t> &consts,
                                       size_t height, rng::Csprng &a_rng,
                                       rng::Csprng &noise_rng) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const size_t sub = size_t{1} << height;   // leaves per root
  const size_t R = (consts.size() + sub - 1) / sub;  // the fewest roots that hold them
  const uint64_t inv_sub = arith::invmod(sub, q);

  std::vector<RlweCt> roots(R);
  for (size_t r = 0; r < R; ++r)
    encrypt_zero(sk, n, q, pir_params.get_noise_std_dev(), a_rng,
                     noise_rng, roots[r], /*ntt_form=*/false);

  // Constant j: scaled by 1/2^height (the expansion's doubling cancels it) and
  // written at the bit-reversed slot of its root, so expanded leaf j is an
  // RLWE^* of consts[j].
  for (size_t j = 0; j < consts.size(); ++j) {
    if (consts[j] == 0) continue;
    const size_t ridx = arith::bit_reverse(j % sub, height);
    uint64_t *b = roots[j / sub].b.data();
    b[ridx] = (b[ridx] + arith::mulmod(consts[j], inv_sub, q)) % q;
  }
  return roots;
}


std::vector<RlweCt> compress_selectors(const PirParams &pir_params, const RlweSk &sk,
                                       const std::vector<uint64_t> &sel_bits,
                                       rng::Csprng &noise_rng) {
  // One RLev group per fold level: bit g becomes ell_fold constants
  // bits[g] * (fold gadget table), at [g*ell, (g+1)*ell).
  const size_t ell = pir_params.get_ell_fold();
  const std::vector<uint64_t> gadget_rows =
      gadget::table_for(ell, pir_params.get_log_B_fold(), pir_params.get_fold_approx(),
                        pir_params.get_ct_mod_width(), pir_params.get_q());
  std::vector<uint64_t> consts(sel_bits.size() * ell, 0);
  for (size_t g = 0; g < sel_bits.size(); ++g)
    if (sel_bits[g] == 1)
      for (size_t c = 0; c < ell; ++c) consts[g * ell + c] = gadget_rows[c];
  const size_t height = pir_params.get_expan_height();
  // The server expands one root, so every selector must fit in its tree.
  if (consts.size() > (size_t{1} << height))
    throw std::invalid_argument("selector constants exceed the tree: raise params::tree_height");
  rng::Csprng a_rng(seeds::selector_mask);
  return compress_constants(pir_params, sk, consts, height, a_rng, noise_rng);
}

// ============================================================================
// Expansion core (the server half of the paper's Compression & Expansion):
// the split tree traversal. Pass A walks the tree on the CRS half (a) and
// caches every node's gadget digits; Pass B replays the tree on the data half
// (b) against the cached digits. expand_query_tree is the one-shot
// composition of the two passes. This file holds the single tree
// implementation.
// ============================================================================


namespace {
// Shared per-node helpers for the split expansion.
// Heap layout of the expansion tree for (height, useful_cnt), shared by the
// a-side, the b-side and the one-shot pass so their caches always agree:
// base = the power-of-two root slot count covering ceil(useful/2^height)
// roots, start_depth = log2(base), capacity = base * 2^height (the first leaf
// slot).
struct TreeGeometry {
  size_t start_depth, capacity, base;
  TreeGeometry(size_t height, size_t useful_cnt) {
    const size_t need = static_cast<size_t>(std::bit_width(useful_cnt - 1));
    start_depth = need > height ? need - height : 0;
    capacity = size_t{1} << (start_depth + height);
    base = size_t{1} << start_depth;
  }
};

// Automorphism index to apply at node i. The relative level is depth-start_depth;
// k_rel = 2^level drives the x^{-2^level} shift. With MHKS the level's relaxed
// target (keys.level_targets[level]) is applied instead of the canonical
// n/k_rel+1; both act identically on the surviving coefficients, but the relaxed
// one has a shorter generator chain. Falls back to the canonical index when no
// relaxed table is present.
inline uint32_t node_galois(size_t i, size_t start_depth, int &k_rel,
                                const bvks::KeySwitchKeySet &keys) {
  const size_t depth = std::bit_width(i) - 1;
  const size_t level = depth - start_depth;
  k_rel = int{1} << level;
  if (keys.chained && level < keys.level_targets.size())
    return keys.level_targets[level];
  return static_cast<uint32_t>(params::degree / k_rel + 1);
}
inline bool node_skipped(size_t i, size_t capacity, size_t useful_cnt) {
  const size_t depth = std::bit_width(i) - 1;
  const int k_abs = int{1} << depth;
  return (i * capacity / k_abs - capacity) >= useful_cnt;
}
// Suffix-product galois targets for a generator chain: R[s] = w_{s+1}·...·w_{L-1}
// mod 2N (R[L-1] = identity). Rotate step s's digits/keys by τ_{R[s]} to move the
// chain into the target frame (WhisPIR "rotate the key"; see test_mhks_rotkey).
// Rotate-key or rotate-ciphertext, chosen per level (used by BOTH expand_a_side digit-framing and
// expand_b_side b-side selection -- they must agree). Counting the online
// permutations (the dot count u*key_switch.ell is identical either way):
//   rotate-key      = key_switch.ell*u (rotate the keys once for the level) + 2^depth (one
//                     b gather per node)
//   rotate-ciphertext = u*2^depth (every node walks the chain)
// so rotate-key wins iff 2^depth*(u-1) > ell*u (ell = the gadget length, read from
// the key itself). The break-even point depends on the chain length u, not
// just the node count.
inline bool use_rotkey(size_t depth, size_t u, size_t ell) {
  return u > 1 && (size_t{1} << depth) * (u - 1) > ell * u;
}
inline std::vector<uint32_t> suffix_targets(const std::vector<uint32_t> &chain,
                                                uint32_t two_n) {
  const size_t L = chain.size();
  std::vector<uint32_t> R(L, 1);
  for (size_t s = L; s-- > 1;)
    R[s - 1] = static_cast<uint32_t>(static_cast<uint64_t>(R[s]) * chain[s] % two_n);
  return R;
}

// ---------------------------------------------------------------------------
// Per-node steps of the expansion tree. There is exactly ONE implementation of
// the tree math -- these two helpers -- driven three ways below: the cached
// Pass A (per DB), the cached Pass B (per query), and the one-shot
// composition (per query, holds only ONE node's digits at a time).
// ---------------------------------------------------------------------------

// A-side step for node i: consume A[i], emit the node's gadget digits (in the
// frame the b-side will read: chained levels get suffix-rotated digits),
// and write the children A[2i], A[2i+1].
void expand_a_node(size_t i, std::vector<RlweCt> &A,
                   std::vector<uint64_t> &digits_out,
                   const bvks::KeySwitchKeySet &keys, const PirParams &pir_params,
                   size_t start_depth) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  int k_rel;
  const uint32_t alpha = node_galois(i, start_depth, k_rel, keys);
  RlweCt c_prime = A[i];
  digits_out = bvks::chain_a_side(c_prime, alpha, keys, pir_params);
  // On height that will run rotate-the-key (use_rotkey), rotate each chain
  // step's digits into the target frame (tau_{R_s}) so the b-side needs only ONE
  // gather of b. The predicate MUST match expand_b_node's so the digit frame
  // matches the b-side that reads it.
  const size_t depth = std::bit_width(i) - 1;
  if (keys.chained) {
    const auto &chain = keys.chain_for(alpha);
    if (use_rotkey(depth, chain.size(), keys.get(chain[0]).ell)) {

      const std::vector<uint32_t> R =
          suffix_targets(chain, static_cast<uint32_t>(2 * n));
      std::vector<uint64_t> tmp(n);
      uint64_t *dig = digits_out.data();
      size_t off = 0;  // per-step key.ell rows (matches chain_a_side)
      for (size_t st = 0; st < chain.size(); ++st) {
        const size_t lk = keys.get(chain[st]).ell;
        for (size_t row = 0; row < lk; ++row) {
          uint64_t *blk = dig + off + row * n;
          poly::automorphism_ntt(blk, n, R[st], tmp.data());
          std::memcpy(blk, tmp.data(), n * sizeof(uint64_t));
        }
        off += lk * n;
      }
    }
  }
  rlwe_add(A[i], c_prime, A[2 * i], q);
  rlwe_sub_inplace(A[i], c_prime, q);
  rlwe_shift(A[i], A[2 * i + 1], static_cast<size_t>(-k_rel), q, n);
}

// Per-query context shared by every b-side node: the NTT(x^{-2^d}) shift table
// and the per-target suffix-rotated key b-parts (query material, amortized
// across a level's nodes within one query).
struct BsideCtx {
  std::vector<std::vector<uint64_t>> xshift;
  std::unordered_map<uint32_t, std::vector<uint64_t>> rotkeyb;
  const bvks::KeySwitchKeySet &keys;
  const PirParams &pir_params;

  BsideCtx(const bvks::KeySwitchKeySet &k, const PirParams &p, size_t start_depth,
           size_t expan_height)
      : keys(k), pir_params(p) {
    constexpr size_t n = params::degree;
    const uint64_t q = p.get_q();
    const size_t height = expan_height - start_depth;
    xshift.resize(height);
    std::vector<uint64_t> delta(n);
    for (size_t d = 0; d < height; ++d) {
      const int k_rel = int{1} << d;
      delta.assign(n, 0);
      delta[0] = 1;
      xshift[d].assign(n, 0);
      poly::negacyclic_shift(delta.data(), n,
                                            static_cast<size_t>(-k_rel), q,
                                            xshift[d].data());
      poly::ntt_fwd(xshift[d].data(), n, q);
    }
  }

  const std::vector<uint64_t> &rotkeyb_for(uint32_t target) {
    auto it = rotkeyb.find(target);
    if (it != rotkeyb.end()) return it->second;
    constexpr size_t n = params::degree;
    const uint64_t q = pir_params.get_q();
    const auto &chain = keys.chain_for(target);
    const std::vector<uint32_t> R =
        suffix_targets(chain, static_cast<uint32_t>(2 * n));
    size_t total_rows = 0;
    for (uint32_t g : chain) total_rows += keys.get(g).ell;
    std::vector<uint64_t> rk(total_rows * n);
    size_t off = 0;  // per-step key.ell rows (matches the a-side digit layout)
    for (size_t st = 0; st < chain.size(); ++st) {
      const bvks::KeySwitchKey &k = keys.get(chain[st]);
      for (size_t row = 0; row < k.ell; ++row)
        poly::automorphism_ntt(k.b_part(row), n, R[st],
                                rk.data() + off + row * n);
      off += k.ell * n;
    }
    return rotkeyb.emplace(target, std::move(rk)).first->second;
  }
};

// B-side step for node i: consume B[i] (NTT) and the node's digits, write the
// children B[2i], B[2i+1]. The rotate-key/chain choice matches expand_a_node.
void expand_b_node(size_t i, std::vector<std::vector<uint64_t>> &B,
                   const std::vector<uint64_t> &digits, BsideCtx &ctx,
                   size_t start_depth, std::vector<uint64_t> &c_prime) {
  constexpr size_t n = params::degree;
  const bvks::KeySwitchKeySet &keys = ctx.keys;
  const PirParams &pir_params = ctx.pir_params;
  const uint64_t q = pir_params.get_q();
  int k_rel;
  const uint32_t alpha = node_galois(i, start_depth, k_rel, keys);
  const size_t d = std::bit_width(static_cast<size_t>(k_rel)) - 1;
  std::memcpy(c_prime.data(), B[i].data(), n * sizeof(uint64_t));
  const size_t depth = std::bit_width(i) - 1;
  const size_t u = keys.chained ? keys.chain_for(alpha).size() : 1;
  const size_t lk =
      keys.chained ? keys.get(keys.chain_for(alpha)[0]).ell : params::key_switch.ell;
  if (keys.chained && use_rotkey(depth, u, lk)) {
    const std::vector<uint64_t> &rk = ctx.rotkeyb_for(alpha);
    size_t n_rows = 0;
    for (uint32_t g : keys.chain_for(alpha)) n_rows += keys.get(g).ell;
    bvks::chain_b_side_rotate_key(c_prime.data(), alpha, digits.data(),
                                  rk.data(), n_rows, pir_params);
  } else {
    bvks::chain_b_side_rotate_ct(c_prime.data(), alpha, keys, pir_params,
                                 digits);
  }
  B[2 * i].resize(n);
  intel::hexl::EltwiseAddMod(B[2 * i].data(), B[i].data(), c_prime.data(), n, q);
  intel::hexl::EltwiseSubMod(B[i].data(), B[i].data(), c_prime.data(), n, q);
  B[2 * i + 1].resize(n);
  intel::hexl::EltwiseMultMod(B[2 * i + 1].data(), B[i].data(),
                              ctx.xshift[d].data(), n, q, 1);
}

}  // namespace

// Pass A: data-INDEPENDENT a-side. Carries a (unused half b = 0; the tree ops
// run on both halves but the zero half stays zero), emits per-node NTT digits,
// and returns the leaf a's. Run once (the query's a's are seed-fixed).
ExpandASideCache
expand_a_side(const std::vector<RlweCt> &roots, const bvks::KeySwitchKeySet &keys,
              const PirParams &pir_params, size_t height, size_t useful_cnt) {
  const TreeGeometry geo(height, useful_cnt);
  const size_t start_depth = geo.start_depth, capacity = geo.capacity;
  constexpr size_t n = params::degree;
  const size_t base = geo.base;

  std::vector<RlweCt> A(2 * capacity);
  for (size_t r = 0; r < roots.size(); ++r) {
    A[base + r].a = roots[r].a;
    A[base + r].b.assign(n, 0);
  }
  ExpandASideCache cache;
  cache.height = height;
  cache.useful_cnt = useful_cnt;
  cache.node_digits.resize(capacity);

  for (size_t i = base; i < capacity; ++i) {
    if (node_skipped(i, capacity, useful_cnt)) continue;
    expand_a_node(i, A, cache.node_digits[i], keys, pir_params, start_depth);
  }
  cache.leaf_a.resize(useful_cnt);
  for (size_t j = 0; j < useful_cnt; ++j)
    cache.leaf_a[j] = std::move(A[capacity + j].a);
  return cache;
}

// Pass B against a retained cache (the online path).
std::vector<RlweCt>
expand_b_side(const std::vector<RlweCt> &roots, const ExpandASideCache &cache,
              const bvks::KeySwitchKeySet &keys, const PirParams &pir_params) {
  const TreeGeometry geo(cache.height, cache.useful_cnt);
  const size_t start_depth = geo.start_depth, capacity = geo.capacity;
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const size_t base = geo.base;

  BsideCtx ctx(keys, pir_params, start_depth, start_depth + cache.height);
  std::vector<std::vector<uint64_t>> B(2 * capacity);
  for (size_t r = 0; r < roots.size(); ++r) {
    B[base + r] = roots[r].b;
    poly::ntt_fwd(B[base + r].data(), n, q);
  }
  std::vector<uint64_t> c_prime(n);
  for (size_t i = base; i < capacity; ++i) {
    if (node_skipped(i, capacity, cache.useful_cnt)) continue;
    expand_b_node(i, B, cache.node_digits[i], ctx, start_depth, c_prime);
  }
  std::vector<RlweCt> out(cache.useful_cnt);
  for (size_t j = 0; j < cache.useful_cnt; ++j) {
    out[j].b = std::move(B[capacity + j]);
    poly::ntt_inv(out[j].b.data(), n, q);
    out[j].a = cache.leaf_a[j];
    out[j].ntt_form = false;
  }
  return out;
}

// One-shot composition (the reference path used by the tests): the two passes run
// interleaved PER NODE, so only one node's digits exist at any
// time. Memory use stays small while the tree math is still implemented
// exactly once (the helpers above). Consumed parent slots are released as the
// walk descends.
std::vector<RlweCt>
expand_query_tree(const std::vector<RlweCt> &roots,
                  const bvks::KeySwitchKeySet &keys, const PirParams &pir_params,
                  size_t height, size_t useful_cnt) {
  const TreeGeometry geo(height, useful_cnt);
  const size_t start_depth = geo.start_depth, capacity = geo.capacity;
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const size_t base = geo.base;

  BsideCtx ctx(keys, pir_params, start_depth, start_depth + height);
  std::vector<RlweCt> A(2 * capacity);
  std::vector<std::vector<uint64_t>> B(2 * capacity);
  for (size_t r = 0; r < roots.size(); ++r) {
    A[base + r].a = roots[r].a;
    A[base + r].b.assign(n, 0);
    B[base + r] = roots[r].b;
    poly::ntt_fwd(B[base + r].data(), n, q);
  }
  std::vector<uint64_t> digits, c_prime(n);
  for (size_t i = base; i < capacity; ++i) {
    if (node_skipped(i, capacity, useful_cnt)) continue;
    expand_a_node(i, A, digits, keys, pir_params, start_depth);
    expand_b_node(i, B, digits, ctx, start_depth, c_prime);
    A[i] = RlweCt{};                       // parent consumed: release
    std::vector<uint64_t>().swap(B[i]);
  }
  std::vector<RlweCt> out(useful_cnt);
  for (size_t j = 0; j < useful_cnt; ++j) {
    out[j].b = std::move(B[capacity + j]);
    poly::ntt_inv(out[j].b.data(), n, q);
    out[j].a = std::move(A[capacity + j].a);
    out[j].ntt_form = false;
  }
  return out;
}
