#include "packing_pivotpack.h"
#include "arith.h"
#include "poly.h"
#include "hexl/hexl.hpp"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <utility>

// Halving mode (Lee and Yoon's MS-PackLWEs, TCHES 2026): every merge multiplies
// its sum and difference by 2^{-1} mod q before the key-switched automorphism,
// so no level doubles the noise of the levels below it, and the leaves are NOT
// pre-scaled by gamma^{-1}. PivotPIR always uses it (pivotpack_offline's `halving`);
// off is the original CDKS tree.

// v <- v * 2^{-1} mod q for odd q: an even value is shifted, an odd one gets q
// added first (v + q is even and below 2^63 because q < 2^62). Exact.
static void halve_inplace(uint64_t *v, size_t len, uint64_t q) {
  for (size_t j = 0; j < len; ++j) {
    const uint64_t x = v[j];
    v[j] = (x + (q & (uint64_t{0} - (x & 1)))) >> 1;
  }
}

namespace {

// The per-level automorphism targets: keys.level_targets for a chained set,
// the canonical tau_{2^level+1} otherwise (signalled by nullptr).
const uint32_t *pack_targets(const bvks::KeySwitchKeySet &keys) {
  return (keys.chained && !keys.level_targets.empty()) ? keys.level_targets.data()
                                                   : nullptr;
}

// The automorphism index of tree level `level` (1-based): the relaxed target
// when the key set has them, else 2^level + 1.
uint32_t level_alpha(const uint32_t *lvl, size_t level) {
  return lvl ? lvl[level - 1] : static_cast<uint32_t>((1u << level) + 1);
}

// gamma^{-1} * a_tilde_j for every leaf: the noise-free pre-scale that cancels
// the trace's gamma factor on the mask side (the InspiRING normalization). The
// modulus q = q1*q2 is COMPOSITE, so the inverse comes from ext-gcd (Fermat would
// be wrong).
uint64_t leaf_scale(size_t gamma, uint64_t q, bool halving) {
  if (halving) return 1;  // halving keeps the message scale level by level
  return arith::invmod(gamma % q, q);
}

std::vector<std::vector<uint64_t>> scaled_leaves(
    const std::vector<std::vector<uint64_t>> &a_ct_tilde, size_t gamma, uint64_t q,
    size_t n, bool halving) {
  const uint64_t ginv = leaf_scale(gamma, q, halving);
  std::vector<std::vector<uint64_t>> leaves(gamma, std::vector<uint64_t>(n));
  for (size_t j = 0; j < gamma; ++j)
    for (size_t k = 0; k < n; ++k)
      leaves[j][k] = arith::mulmod(a_ct_tilde[j][k], ginv, q);
  return leaves;
}

}  // namespace

bvks::KeySwitchKeySet gen_pivotpack_keys(const PirParams &pir_params,
                                    const RlweSk &sk, rng::Csprng &rng,
                                    size_t ell_ks, size_t b_ks) {
  constexpr size_t n = params::degree;
  const size_t logN = static_cast<size_t>(std::countr_zero(n));
  rng::Csprng a_rng(seeds::pivotpack_key_mask);

  bvks::KeySwitchKeySet keys;
  keys.chained = false;
  keys.keys.reserve(logN);
  for (size_t r = 1; r <= logN; r++) {
    const uint32_t alpha = static_cast<uint32_t>((1u << r) + 1);  // τ_{2^r+1}
    keys.keys.push_back(
        bvks::gen_key_switch_key(pir_params, sk, alpha, a_rng, rng, ell_ks, b_ks));
  }
  return keys;
}

bvks::KeySwitchKeySet gen_pivotpack_keys(const PirParams &pir_params,
                                    const RlweSk &sk,
                                    const std::vector<uint32_t> &gens,
                                    rng::Csprng &rng,
                                    size_t ell_ks, size_t b_ks) {
  constexpr size_t n = params::degree;
  // Level targets do not depend on gamma (it only sets how many levels a pack
  // uses), so the targets for gamma = n serve every gamma.
  std::vector<uint32_t> lvl = pivotpack_level_targets(gens, n, n);
  if (lvl.empty())
    throw std::runtime_error(
        "gen_pivotpack_keys: generators cannot reach every pack level");
  bvks::KeySwitchKeySet keys =
      bvks::gen_ksk_with_chain(pir_params, sk, gens, lvl,
                               seeds::pivotpack_key_mask, rng, ell_ks, b_ks);
  keys.level_targets = std::move(lvl);
  return keys;
}

// ---------------------------------------------------------------------------
// Mask-side tree walk. The offline pass walks the pack tree on the mask (a)
// halves alone, which are public, and stores every node's gadget digits. The
// flat form below turns those digits into the rows the online pass reads.
// ---------------------------------------------------------------------------

namespace {

// Reusable buffers of the tree passes (mask walk, flattening, update): one buffer per tree level, plus the
// monomial-shift table. Each recursion holds exactly one live value per level,
// so a fixed set of level buffers replaces what would otherwise be a pair of
// vectors per node, and a pack of gamma values visits gamma - 1 nodes for every
// block. That is the same situation the gadget sites are in (see Gadget in
// rgsw.h, whose buffers exist so the thousands of per-query external products
// are allocation-free) and the same thread_local pattern as g_galois_buffers in
// bv_keyswitch.cpp.
struct PackTreeBuffers {
  uint64_t q = 0;                             // modulus the shift table belongs to
  std::vector<std::vector<uint64_t>> xshift;  // NTT(X^(n >> level)) per level
  std::vector<std::vector<uint64_t>> child;   // the odd child's value, per level
  std::vector<RlweCt> node;                   // the node's own half, per level
};
thread_local PackTreeBuffers g_tree_buffers;

// Size the level buffers for a tree of `depth` levels and build the shift table
// the first time this modulus is seen. The table depends on the ring degree and
// the modulus alone, so one build serves every block and every query.
PackTreeBuffers &tree_buffers(uint64_t q, size_t n, size_t depth) {
  PackTreeBuffers &s = g_tree_buffers;
  if (s.q != q) {
    const size_t max_depth = static_cast<size_t>(std::countr_zero(n));
    s.xshift.assign(max_depth + 1, std::vector<uint64_t>());
    std::vector<uint64_t> delta(n, 0);
    for (size_t level = 1; level <= max_depth; ++level) {
      std::fill(delta.begin(), delta.end(), uint64_t{0});
      delta[0] = 1;
      s.xshift[level].assign(n, 0);
      poly::negacyclic_shift(delta.data(), n, n >> level, q,
                                            s.xshift[level].data());
      poly::ntt_fwd(s.xshift[level].data(), n, q);
    }
    s.q = q;
  }
  if (s.child.size() <= depth) {
    s.child.resize(depth + 1);
    s.node.resize(depth + 1);
  }
  for (size_t i = 0; i <= depth; ++i) {
    if (s.child[i].size() != n) s.child[i].assign(n, 0);
    if (s.node[i].a.size() != n) s.node[i].a.assign(n, 0);
  }
  return s;
}

// Reduce x in [0, 2q) to [0, q) with arithmetic alone: subtract q, then add it
// back when the subtraction went below zero (which the wrapped value's top bit
// reports, q being far below 2^63). Branch-free and free of comparisons, which
// is what lets the loops below vectorize.
inline uint64_t reduce_once(uint64_t x, uint64_t q) {
  const uint64_t t = x - q;
  return t + (q & (uint64_t{0} - (t >> 63)));
}

// out <- out + t and diff <- out - t in one pass over the coefficients. Inputs
// are in [0, q) and q stays below 2^62, so the intermediate sums fit.
inline void sum_and_diff(uint64_t *__restrict out, const uint64_t *__restrict t,
                         uint64_t *__restrict diff, size_t n, uint64_t q) {
  for (size_t j = 0; j < n; ++j) {
    const uint64_t e = out[j], v = t[j];
    out[j] = reduce_once(e + v, q);
    diff[j] = reduce_once(e + q - v, q);
  }
}

// The coefficient-domain form: shifted = X^step * odd is a rotation by `step`
// with a sign flip on the wrapped part, so the shift, the sum and the difference
// are one pass split at the wrap point. out <- out + shifted, diff <- out -
// shifted. step is in [1, n/2].
inline void shift_sum_and_diff(uint64_t *__restrict out,
                               const uint64_t *__restrict odd, size_t step,
                               uint64_t *__restrict diff, size_t n, uint64_t q) {
  for (size_t j = 0; j < step; ++j) {  // wrapped: shifted[j] = -odd[j + n - step]
    const uint64_t e = out[j], v = odd[j + n - step];
    out[j] = reduce_once(e + q - v, q);
    diff[j] = reduce_once(e + v, q);
  }
  for (size_t j = step; j < n; ++j) {  // straight: shifted[j] = odd[j - step]
    const uint64_t e = out[j], v = odd[j - step];
    out[j] = reduce_once(e + v, q);
    diff[j] = reduce_once(e + q - v, q);
  }
}

// Leaf j of the gamma-pack sits at coefficient index j * (n/gamma); the
// recursion runs over leaf indices (leaf, leaf_step = gamma >> level) and the
// monomial shift at level level is X^(n >> level).
//
// Mask-side node: merge the two child masks, key-switch the difference with
// chain_a_side, and append the node's digits. The append happens after both
// children have appended theirs, which fixes the order the data side replays.
// The node's value is written into `out`, which the parent supplies.
void pack_a_inner(size_t level, size_t leaf,
                  const std::vector<std::vector<uint64_t>> &leaves,
                  PackTreeBuffers &s, const bvks::KeySwitchKeySet &keys,
                  const PirParams &pir_params, uint64_t q, size_t n, size_t gamma,
                  std::vector<std::vector<uint64_t>> &digits_out, uint64_t *out,
                  const uint32_t *lvl, PivotPackUpdateState *cap, bool halving) {
  if (level == 0) {
    std::memcpy(out, leaves[leaf].data(), n * sizeof(uint64_t));
    return;
  }
  const size_t step = n >> level;
  const size_t leaf_step = gamma >> level;
  uint64_t *const child = s.child[level].data();
  RlweCt &node = s.node[level];  // only the mask half of the node is carried here
  pack_a_inner(level - 1, leaf, leaves, s, keys, pir_params, q, n, gamma, digits_out,
               out, lvl, cap, halving);
  pack_a_inner(level - 1, leaf + leaf_step, leaves, s, keys, pir_params, q, n, gamma,
               digits_out, child, lvl, cap, halving);

  shift_sum_and_diff(out, child, step, node.a.data(), n, q);
  if (halving) {
    halve_inplace(out, n, q);
    halve_inplace(node.a.data(), n, q);
  }

  const uint32_t alpha = level_alpha(lvl, level);
  digits_out.push_back(bvks::chain_a_side(node, alpha, keys, pir_params));
  intel::hexl::EltwiseAddMod(out, out, node.a.data(), n, q);
  if (cap) {
    // Post-order capture: this node's digits were just appended, so its index
    // is digits_out.size() - 1; record the value under (level, base).
    cap->pos_index[(static_cast<uint64_t>(level) << 32) | leaf] =
        digits_out.size() - 1;
    cap->node_values.emplace_back(out, out + n);
  }
}

}  // namespace

// Retained state of the mask-side walk: the packed mask polynomial plus one
// gadget-digit block per merge node, in post-order (both children before the
// node), the order the flat form's butterfly consumes them.
struct MaskWalk {
  size_t gamma = 0;
  std::vector<uint64_t> a_hat;                     // packed mask (coeff, n)
  std::vector<std::vector<uint64_t>> node_digits;  // gamma - 1 blocks, NTT form
};

static MaskWalk mask_walk(
    const std::vector<std::vector<uint64_t>> &a_ct_tilde,
    const bvks::KeySwitchKeySet &keys, size_t gamma,
    const PirParams &pir_params, bool halving, PivotPackUpdateState *upd) {
  constexpr size_t n = params::degree;
  assert(gamma > 0 && gamma <= n && n % gamma == 0 && std::has_single_bit(gamma) &&
         "gamma must be a power of two dividing the ring degree");
  const uint64_t q = pir_params.get_q();
  const size_t d = static_cast<size_t>(std::countr_zero(gamma));  // tree depth

  std::vector<std::vector<uint64_t>> leaves =
      scaled_leaves(a_ct_tilde, gamma, q, n, halving);

  PackTreeBuffers &s = tree_buffers(q, n, d);
  MaskWalk off;
  off.gamma = gamma;
  off.node_digits.reserve(gamma - 1);
  off.a_hat.assign(n, 0);
  if (upd) upd->node_values.reserve(gamma - 1);
  pack_a_inner(d, 0, leaves, s, keys, pir_params, q, n, gamma, off.node_digits,
               off.a_hat.data(), pack_targets(keys), upd, halving);
  if (upd) upd->leaves = std::move(leaves);
  return off;
}

// ---------------------------------------------------------------------------
// Flattened form of the data-side tree (see header). The butterfly below turns
// the per-node digit blocks of the mask-side walk into one flat row set, so
// the online pass is a single multiply-accumulate over the rows instead of a
// tree walk. Every operation is exact modular arithmetic, so the flat output
// equals the tree walk's output bit for bit.
// ---------------------------------------------------------------------------

namespace {

// Row set of one subtree during the butterfly: (source key galois index,
// automorphism index w) -> the ell concatenated R rows (NTT form). The ordered
// map fixes the final tag order, so the offline rows and the per-query key
// rows always align. Colliding tags add their rows (the same key row under the
// same rotation serves both corrections).
using FlatRowMap = std::map<std::pair<uint32_t, uint32_t>, std::vector<uint64_t>>;

// One node's digit block expanded into its fresh flat rows: (key galois index,
// rotation w, ell rows). Direct key: the whole block under the identity
// rotation. Chained key: one entry per chain step -- step j's correction
// passes through the rest of its own chain, so its digits arrive permuted by
// the chain suffix product s_j and tagged (g_j, s_j).
std::vector<std::tuple<uint32_t, uint32_t, std::vector<uint64_t>>>
node_fresh_rows(uint32_t alpha, const bvks::KeySwitchKeySet &keys,
                std::vector<uint64_t> &&block, size_t ell, uint64_t q, size_t n) {
  std::vector<std::tuple<uint32_t, uint32_t, std::vector<uint64_t>>> out;
  if (!keys.chained) {
    assert(block.size() == ell * n && "node digit block size disagrees with ell");
    out.emplace_back(alpha, uint32_t{1}, std::move(block));
    return out;
  }
  const uint32_t two_n = static_cast<uint32_t>(2 * n);
  const std::vector<uint32_t> &chain = keys.chain_for(alpha);
  assert(block.size() == chain.size() * ell * n &&
         "node digit block size disagrees with the chain length");
  std::vector<uint32_t> suffix(chain.size());
  uint32_t acc = 1;
  for (size_t j = chain.size(); j-- > 0;) {
    suffix[j] = acc;
    acc = static_cast<uint32_t>((static_cast<uint64_t>(acc) * chain[j]) % two_n);
  }
  for (size_t j = 0; j < chain.size(); ++j) {
    std::vector<uint64_t> rows(ell * n);
    const uint64_t *dj = block.data() + j * ell * n;
    if (suffix[j] == 1) {
      std::memcpy(rows.data(), dj, ell * n * sizeof(uint64_t));
    } else {
      for (size_t r = 0; r < ell; ++r)
        poly::automorphism_ntt(dj + r * n, n, suffix[j], rows.data() + r * n);
    }
    out.emplace_back(chain[j], suffix[j], std::move(rows));
  }
  return out;
}

// out[tag] += rows (move-in when the tag is fresh).
inline void flat_add_rows(FlatRowMap &out, uint32_t key_alpha, uint32_t w,
                          std::vector<uint64_t> &&rows, uint64_t q) {
  auto it = out.find({key_alpha, w});
  if (it == out.end()) {
    out.emplace(std::make_pair(key_alpha, w), std::move(rows));
  } else {
    intel::hexl::EltwiseAddMod(it->second.data(), it->second.data(), rows.data(),
                               rows.size(), q);
  }
}

// Butterfly over the stored node digits, mirroring the tree walk's recursion
// (even child, odd child, then this node's digits). A node at level j with
// stride s = n >> j and automorphism index t = 2^j + 1 combines the children's
// row sets E and O into
//   (m, w)   <- E(m, w) + X^s * O(m, w)
//   (m, t*w) <- tau_j(E(m, w) - X^s * O(m, w))
// and adds its own digits as the fresh rows (j, 1). E and O are structurally
// identical subtrees, so their tag sets coincide pair for pair. node_digits
// blocks are consumed by move. diff_buffer holds ell * n words.
FlatRowMap flatten_inner(size_t level, size_t &node,
                         std::vector<std::vector<uint64_t>> &node_digits,
                         const std::vector<std::vector<uint64_t>> &xshift,
                         size_t ell, uint64_t q, size_t n,
                         std::vector<uint64_t> &diff_buffer,
                         const bvks::KeySwitchKeySet &keys, const uint32_t *lvl,
                         bool halving) {
  FlatRowMap out;
  if (level == 0) return out;
  FlatRowMap even = flatten_inner(level - 1, node, node_digits, xshift, ell, q, n,
                                  diff_buffer, keys, lvl, halving);
  FlatRowMap odd = flatten_inner(level - 1, node, node_digits, xshift, ell, q, n,
                                 diff_buffer, keys, lvl, halving);
  assert(even.size() == odd.size());

  const uint32_t alpha = level_alpha(lvl, level);
  const uint32_t two_n = static_cast<uint32_t>(2 * n);
  for (auto &kv : even) {
    auto it = odd.find(kv.first);
    assert(it != odd.end() && "odd child misses a tag the even child has");
    std::vector<uint64_t> &e = kv.second;
    std::vector<uint64_t> &o = it->second;
    // o <- X^s * o, one pointwise NTT multiply per digit row.
    for (size_t r = 0; r < ell; ++r)
      intel::hexl::EltwiseMultMod(o.data() + r * n, o.data() + r * n,
                                  xshift[level].data(), n, q, 1);
    // e <- e + X^s*o and diff <- e - X^s*o in one pass (both stay in [0, q)).
    sum_and_diff(e.data(), o.data(), diff_buffer.data(), ell * n, q);
    if (halving) {
      halve_inplace(e.data(), ell * n, q);
      halve_inplace(diff_buffer.data(), ell * n, q);
    }
    // tau_j(diff) row by row, written into o's storage (its value is consumed).
    for (size_t r = 0; r < ell; ++r)
      poly::automorphism_ntt(diff_buffer.data() + r * n, n, alpha,
                              o.data() + r * n);
    const uint32_t w2 = static_cast<uint32_t>(
        (static_cast<uint64_t>(alpha) * kv.first.second) % two_n);
    flat_add_rows(out, kv.first.first, kv.first.second, std::move(e), q);
    flat_add_rows(out, kv.first.first, w2, std::move(o), q);
  }

  // The node's own correction enters as fresh rows (node_fresh_rows above).
  std::vector<uint64_t> &d = node_digits[node++];
  for (auto &fr : node_fresh_rows(alpha, keys, std::move(d), ell, q, n))
    flat_add_rows(out, std::get<0>(fr), std::get<1>(fr),
                  std::move(std::get<2>(fr)), q);
  return out;
}

}  // namespace

PivotPackTables pivotpack_offline(
    const std::vector<std::vector<uint64_t>> &a_ct_tilde,
    const bvks::KeySwitchKeySet &keys, size_t gamma,
    const PirParams &pir_params, bool halving, PivotPackUpdateState *upd) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const size_t d = static_cast<size_t>(std::countr_zero(gamma));  // tree depth

  // Every key must carry the same gadget length; the flat rows are laid out
  // ell per tag.
  const size_t ell = keys.keys.front().ell;
  for (const auto &k : keys.keys)
    assert(k.ell == ell &&
           "PivotPack requires one gadget length across the keys");

  // Mask-side walk, then the butterfly on its
  // stored digits.
  MaskWalk off_a =
      mask_walk(a_ct_tilde, keys, gamma, pir_params, halving, upd);
  if (upd) upd->node_digits = off_a.node_digits;  // the butterfly consumes them

  PackTreeBuffers &s = tree_buffers(q, n, d);
  std::vector<uint64_t> diff_buffer(ell * n);
  size_t node = 0;
  FlatRowMap root =
      flatten_inner(d, node, off_a.node_digits, s.xshift, ell, q, n, diff_buffer,
                    keys, pack_targets(keys), halving);
  assert(node == off_a.node_digits.size() &&
         "butterfly consumed a different node count than the mask-side walk");
  assert((keys.chained || root.size() == gamma - 1) &&
         "direct-key row set size disagrees with the tree node count");

  PivotPackTables off;
  off.gamma = gamma;
  off.ell = ell;
  off.halving = halving;
  off.a_hat = std::move(off_a.a_hat);
  off.tags.reserve(root.size());
  // The rows are stored once, as their two residue planes in log order (the
  // form the online kernel reads). An updatable database also keeps a 64-bit
  // copy in NTT slot order.
  const auto &crt = pir_params.get_composite_rns();
  const poly::NttLogOrder &log = poly::ntt_log_order(n);
  const size_t total_rows = root.size() * ell;
  if (upd) upd->rows.resize(total_rows * n);
  size_t idx = 0;
  for (auto &kv : root) {
    off.tags.push_back({kv.first.first, kv.first.second});
    if (upd)
      std::memcpy(upd->rows.data() + idx * ell * n, kv.second.data(),
                  ell * n * sizeof(uint64_t));
    scatter_limbs(off.rows32, kv.second.data(), ell, idx * ell, total_rows, crt,
                  log.slot_at.data());
    kv.second = {};  // release the row as soon as it is stored
    ++idx;
  }
  // Where each row reads the query's key table. Row (tag, i) pairs with
  // tau_w(digit row i of the tag's key). With w = (-1)^cw * 5^kw, that row at
  // position (c, t) is the key row at (c xor cw, t + kw), so the read starts
  // kw into the key row's coset c xor cw (PivotPackQueryBuffer's layout).
  for (const auto &k : keys.keys) off.key_alphas.push_back(k.alpha);
  for (size_t c = 0; c < 2; ++c) off.yoff[c].resize(total_rows);
  for (size_t tg = 0; tg < off.tags.size(); ++tg) {
    const size_t kappa =
        std::find(off.key_alphas.begin(), off.key_alphas.end(), off.tags[tg].key_alpha) -
        off.key_alphas.begin();
    assert(kappa < off.key_alphas.size() && "a row reads a key the set does not hold");
    const uint32_t dl = log.dlog[off.tags[tg].w >> 1];
    const size_t cw = dl / (n / 2), kw = dl % (n / 2);
    for (size_t i = 0; i < ell; ++i)
      for (size_t c = 0; c < 2; ++c)
        off.yoff[c][tg * ell + i] =
            static_cast<uint32_t>(((kappa * ell + i) * 2 + (c ^ cw)) * n + kw);
  }
  if (upd) {
    upd->tag_slot.clear();
    for (size_t tg = 0; tg < off.tags.size(); ++tg)
      upd->tag_slot[(static_cast<uint64_t>(off.tags[tg].key_alpha) << 32) |
                    off.tags[tg].w] = tg;
  }
  return off;
}

void pivotpack_prepare_query(const PivotPackTables &off,
                             const bvks::KeySwitchKeySet &keys,
                             PivotPackQueryBuffer &buffer,
                             const PirParams &pir_params) {
  constexpr size_t n = params::degree;
  const size_t ell = off.ell;
  const auto &crt = pir_params.get_composite_rns();
  const arith::BarrettU64 bk[2] = {arith::barrett_u64_setup(crt.q1),
                                   arith::barrett_u64_setup(crt.q2)};
  const poly::NttLogOrder &log = poly::ntt_log_order(n);
  // Each key data row, reduced mod q1 and q2, in log order, every coset twice
  // in a row. Nothing here depends on the tags: the rotations are the offsets
  // in off.yoff.
  for (size_t k = 0; k < 2; ++k) buffer.kbx[k].resize(off.key_alphas.size() * ell * 2 * n);
  for (size_t kappa = 0; kappa < off.key_alphas.size(); ++kappa) {
    const bvks::KeySwitchKey &key = keys.get(off.key_alphas[kappa]);
    if (key.rlev.size() < ell)
      throw std::invalid_argument("PivotPack key has fewer digit rows than the tables");
    for (size_t i = 0; i < ell; ++i) {
      const uint64_t *row = key.b_part(i);
      for (size_t k = 0; k < 2; ++k) {
        uint32_t *out = buffer.kbx[k].data() + (kappa * ell + i) * 2 * n;
        for (size_t c = 0; c < 2; ++c)
          for (size_t t = 0; t < n / 2; ++t) {
            const uint32_t v = static_cast<uint32_t>(
                arith::barrett_reduce_u64(row[log.slot_at[c * (n / 2) + t]], bk[k]));
            out[c * n + t] = v;
            out[c * n + n / 2 + t] = v;
          }
      }
    }
  }
  buffer.ready = true;
}

RlweCt pivotpack_online(const std::vector<uint64_t> &b_values,
                             const PivotPackTables &off,
                             const bvks::KeySwitchKeySet &keys,
                             PivotPackQueryBuffer &buffer,
                             const PirParams &pir_params) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const size_t gamma = off.gamma;
  const size_t stride = n / gamma;
  const size_t total_rows = off.tags.size() * off.ell;

  if (!buffer.ready)
    pivotpack_prepare_query(off, keys, buffer, pir_params);

  const auto &crt = pir_params.get_composite_rns();
  std::vector<uint64_t> sum(n, 0);
  macc_limb_planes_rotated(sum, off.rows32, buffer.kbx, off.yoff, total_rows, crt,
                           poly::ntt_log_order(n).slot_at.data());

  poly::ntt_inv(sum.data(), n, q);
  RlweCt out;
  out.ntt_form = false;
  out.b = std::move(sum);
  for (size_t j = 0; j < gamma; ++j)
    out.b[j * stride] = (out.b[j * stride] + b_values[j] % q) % q;
  out.a = off.a_hat;
  return out;
}

namespace {

// Delta transport for one-entry updates: push a node's digit-block DELTA (NTT
// form, already expanded to a fresh row with rotation w) through the ancestor
// merges of the butterfly, adding it into every affected flat row. At ancestor
// level r the node's subtree is the even child when bit (d - r) of `leaf` is
// zero; the merge sends even rows to tags (w) and (alpha_r * w, tau_{alpha_r} applied), and
// odd rows are first multiplied by X^(n >> r) with their tau branch negated.
// Depth-first with one ell*n buffer per level; `touched` collects row slots.
void transport_delta(uint32_t g, size_t r, size_t d, size_t leaf, uint32_t w,
                     bool neg, uint64_t *block, PivotPackTables &off,
                     PivotPackUpdateState &upd, const uint32_t *lvl,
                     PackTreeBuffers &s, size_t ell, uint64_t q, size_t n,
                     std::vector<std::vector<uint64_t>> &lvlbuf,
                     std::vector<size_t> &touched) {
  if (r > d) {
    const auto it = upd.tag_slot.find((static_cast<uint64_t>(g) << 32) | w);
    assert(it != upd.tag_slot.end() && "delta transport reached an unknown tag");
    // The update state's 64-bit rows; pivotpack_refresh_planes carries the
    // change into the planes.
    uint64_t *row = upd.rows.data() + it->second * ell * n;
    if (!neg)
      intel::hexl::EltwiseAddMod(row, row, block, ell * n, q);
    else
      intel::hexl::EltwiseSubMod(row, row, block, ell * n, q);
    touched.push_back(it->second);
    return;
  }
  const uint32_t two_n = static_cast<uint32_t>(2 * n);
  const uint32_t alpha = level_alpha(lvl, r);
  const bool odd_child = ((leaf >> (d - r)) & 1) != 0;
  if (odd_child)
    for (size_t i = 0; i < ell; ++i)
      intel::hexl::EltwiseMultMod(block + i * n, block + i * n,
                                  s.xshift[r].data(), n, q, 1);
  // Halving mode: this ancestor merge halves both its sum and its difference.
  if (off.halving) halve_inplace(block, ell * n, q);
  std::vector<uint64_t> &tb = lvlbuf[r];
  for (size_t i = 0; i < ell; ++i)
    poly::automorphism_ntt(block + i * n, n, alpha, tb.data() + i * n);
  const uint32_t w2 =
      static_cast<uint32_t>((static_cast<uint64_t>(alpha) * w) % two_n);
  transport_delta(g, r + 1, d, leaf, w, neg, block, off, upd, lvl, s, ell, q, n, lvlbuf, touched);
  transport_delta(g, r + 1, d, leaf, w2, neg != odd_child, tb.data(), off, upd,
                  lvl, s, ell, q, n, lvlbuf, touched);
}

}  // namespace

void pivotpack_update_leaf(PivotPackTables &off, PivotPackUpdateState &upd,
                           size_t leaf,
                           const std::vector<uint64_t> &a_tilde_new,
                           const bvks::KeySwitchKeySet &keys,
                           const PirParams &pir_params,
                           bool refresh_planes) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const size_t gamma = off.gamma;
  const size_t ell = off.ell;
  const size_t d = static_cast<size_t>(std::countr_zero(gamma));  // tree depth
  const uint32_t *lvl = pack_targets(keys);
  PackTreeBuffers &s = tree_buffers(q, n, d);
  assert(leaf < gamma && upd.leaves.size() == gamma &&
         upd.node_values.size() == gamma - 1);
  const auto pos_key = [](size_t level, size_t base) {
    return (static_cast<uint64_t>(level) << 32) | base;
  };

  // The new scaled leaf value (the gamma^{-1} normalization of the builder).
  const uint64_t ginv = leaf_scale(gamma, q, off.halving);
  std::vector<uint64_t> cur(n);
  for (size_t i = 0; i < n; ++i)
    cur[i] = arith::mulmod(a_tilde_new[i], ginv, q);
  upd.leaves[leaf] = cur;

  std::vector<std::vector<uint64_t>> lvlbuf(d + 1);
  for (size_t r = 1; r <= d; ++r) lvlbuf[r].assign(ell * n, 0);
  std::vector<size_t> touched;
  std::vector<uint64_t> sum(n), diff(n);

  // Walk the leaf's root path bottom-up: recompute each node's value and
  // digits, and transport the digit delta into the rows.
  for (size_t r = 1; r <= d; ++r) {
    const size_t base = leaf & ((size_t{1} << (d - r)) - 1);
    const bool path_is_odd = ((leaf >> (d - r)) & 1) != 0;
    const size_t sib_base = path_is_odd ? base : base + (gamma >> r);
    const std::vector<uint64_t> *sib =
        (r == 1) ? &upd.leaves[sib_base]
                 : &upd.node_values[upd.pos_index.at(pos_key(r - 1, sib_base))];
    const uint64_t *e = path_is_odd ? sib->data() : cur.data();
    const uint64_t *o = path_is_odd ? cur.data() : sib->data();
    std::memcpy(sum.data(), e, n * sizeof(uint64_t));
    shift_sum_and_diff(sum.data(), o, n >> r, diff.data(), n, q);
    if (off.halving) {
      halve_inplace(sum.data(), n, q);
      halve_inplace(diff.data(), n, q);
    }

    RlweCt node;
    node.a = diff;
    node.b.assign(n, 0);
    node.ntt_form = false;
    const uint32_t alpha = level_alpha(lvl, r);
    std::vector<uint64_t> nd = bvks::chain_a_side(node, alpha, keys, pir_params);
    intel::hexl::EltwiseAddMod(cur.data(), sum.data(), node.a.data(), n, q);

    const size_t idx = upd.pos_index.at(pos_key(r, base));
    std::vector<uint64_t> delta(nd.size());
    intel::hexl::EltwiseSubMod(delta.data(), nd.data(),
                               upd.node_digits[idx].data(), nd.size(), q);
    upd.node_digits[idx] = std::move(nd);
    upd.node_values[idx] = cur;

    for (auto &fr : node_fresh_rows(alpha, keys, std::move(delta), ell, q, n))
      transport_delta(std::get<0>(fr), r + 1, d, leaf, std::get<1>(fr),
                      /*neg=*/false, std::get<2>(fr).data(), off, upd, lvl, s,
                      ell, q, n, lvlbuf, touched);
  }

  // The root's value is the packed mask.
  off.a_hat = upd.node_values[upd.pos_index.at(pos_key(d, 0))];

  upd.dirty_slots.insert(upd.dirty_slots.end(), touched.begin(), touched.end());
  if (refresh_planes) pivotpack_refresh_planes(off, upd, pir_params);
}

void pivotpack_refresh_planes(PivotPackTables &off, PivotPackUpdateState &upd,
                              const PirParams &pir_params) {
  constexpr size_t n = params::degree;
  const size_t ell = off.ell;
  const auto &crt = pir_params.get_composite_rns();
  std::sort(upd.dirty_slots.begin(), upd.dirty_slots.end());
  upd.dirty_slots.erase(std::unique(upd.dirty_slots.begin(), upd.dirty_slots.end()),
                        upd.dirty_slots.end());
  const size_t total_rows = off.tags.size() * ell;
  const uint32_t *slot_at = poly::ntt_log_order(n).slot_at.data();
  for (size_t slot : upd.dirty_slots)
    scatter_limbs(off.rows32, upd.rows.data() + slot * ell * n, ell, slot * ell, total_rows, crt,
                  slot_at);
  upd.dirty_slots.clear();
}

std::vector<uint32_t> pivotpack_level_targets(const std::vector<uint32_t> &gens,
                                                size_t gamma, size_t n) {
  // Level l admits the coset 2^l + 1 modulo 2^(l+1).
  const uint32_t two_n = static_cast<uint32_t>(2 * n);
  const size_t d = static_cast<size_t>(std::countr_zero(gamma));
  const std::vector<int> len = bvks::mhks_chain_lengths(gens, two_n);
  std::vector<uint32_t> out(d);
  for (size_t level = 1; level <= d; ++level) {
    out[level - 1] = bvks::mhks_best_in_coset(len, (uint32_t{1} << level) + 1,
                                              uint32_t{1} << (level + 1), two_n);
    if (out[level - 1] == 0) return {};
  }
  return out;
}

size_t pivotpack_key_switches(const std::vector<uint32_t> &gens, size_t gamma, size_t n) {
  // Level l has gamma >> l merges, each a chain into the level's target.
  const std::vector<uint32_t> lvl = pivotpack_level_targets(gens, gamma, n);
  if (lvl.empty()) return SIZE_MAX;
  const std::vector<int> len = bvks::mhks_chain_lengths(gens, static_cast<uint32_t>(2 * n));
  size_t total = 0;
  for (size_t level = 1; level <= lvl.size(); ++level)
    total += (gamma >> level) * static_cast<size_t>(len[lvl[level - 1] >> 1]);
  return total;
}
