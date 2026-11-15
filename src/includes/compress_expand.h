#pragma once
#include "bv_keyswitch.h"
#include "csprng.h"
#include "pir.h"
#include "rlwe.h"
#include <cstdint>
#include <vector>

// ---------------------------------------------------------------------------
// CLIENT-SIDE QUERY COMPRESSION (the paper's Compress).
// compress_constants packs a list of w constants into ceil(w / 2^height) RLWE
// roots: constant j goes to root j / 2^height, at the bit-reversed slot of
// j % 2^height, pre-scaled by 1/2^height (which the height-deep expansion
// inverts, so expanded leaf j is an RLWE^* of consts[j]). The roots' a-parts
// come from a_rng. The caller picks the a-source to match its key model: the
// double-stateless queries seed a_rng from a public CRS seed (fresh secret per
// query; the server's DECOMPRESSION a-side expand_a_side becomes
// query-independent and cached). Single modulus.
std::vector<RlweCt> compress_constants(const PirParams &pir_params,
                                       const RlweSk &sk,
                                       const std::vector<uint64_t> &consts,
                                       size_t height, rng::Csprng &a_rng,
                                       rng::Csprng &noise_rng);

// The client's compressed selectors: for each fold level g, the bit
// sel_bits[g] times the fold gadget's ell_fold rows, compressed into one RLWE
// ciphertext (masks from seeds::selector_mask). After expansion, rlwe_to_rgsw on
// each group's leaves rebuilds RGSW(sel_bits[g]).
std::vector<RlweCt> compress_selectors(const PirParams &pir_params, const RlweSk &sk,
                                       const std::vector<uint64_t> &sel_bits,
                                       rng::Csprng &noise_rng);

// Server-side expansion: expand_query_tree / expand_a_side + expand_b_side
// below. Each of the R roots expands through `height` tree levels; leaf j
// (global, across roots) is an RLWE^* of constant j, and useful_cnt truncates
// the tail.

// ============================================================================
// Expansion core (the paper's Expansion): the split tree traversal. Pass A (expand_a_side) is data-independent -- it walks the tree
// on the CRS half and caches every node's gadget digits; Pass B
// (expand_b_side) replays the tree on the data half against the cache.
// expand_query_tree composes the two for one-shot (uncached) use.
// ============================================================================
struct ExpandASideCache {
  size_t height = 0, useful_cnt = 0;  // per-root expansion height; total leaves
  std::vector<std::vector<uint64_t>> node_digits;  // indexed by heap node
  std::vector<std::vector<uint64_t>> leaf_a;       // useful_cnt entries
};

ExpandASideCache expand_a_side(const std::vector<RlweCt> &roots,
                             const bvks::KeySwitchKeySet &keys,
                             const PirParams &pir_params, size_t height,
                             size_t useful_cnt);
std::vector<RlweCt> expand_b_side(const std::vector<RlweCt> &roots,
                                  const ExpandASideCache &cache,
                                  const bvks::KeySwitchKeySet &keys,
                                  const PirParams &pir_params);
// One-shot composition of the two passes: per-node interleave, only one
// node's digits alive at a time; the tests use it as the reference.
std::vector<RlweCt> expand_query_tree(const std::vector<RlweCt> &roots,
                                      const bvks::KeySwitchKeySet &keys,
                                      const PirParams &pir_params,
                                      size_t height, size_t useful_cnt);
