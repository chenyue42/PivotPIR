#pragma once
// PivotPack: LWE -> RLWE packing by a binary tree of automorphism key switches
// (the CDKS tree), with halving at every merge and MHKS keys (one key per
// generator, chained to every tree level). The server runs the tree in a
// flattened form: the offline pass walks the tree on the public mask halves and
// flattens it into tagged rows; the online pass is one multiply-accumulate of
// those rows against the query's key rows.
//
// The same code runs the original CDKS packing as a baseline: one key per tree
// level (the per-level gen_pivotpack_keys overload) and halving off.
#include "bv_keyswitch.h"
#include "lwe.h"
#include "limb_planes.h"
#include "pir.h"
#include "rlwe.h"
#include <cstdint>
#include <unordered_map>
#include <vector>


// Per-level pack keys (the CDKS baseline): one key per tree level tau_{2^r+1},
// r = 1..log2(n), no chains. ell_ks/b_ks = 0 uses the config key-switch
// gadget; nonzero picks a custom gadget for every key of the set. Key masks
// come from seeds::pivotpack_key_mask, noise from `rng`.
bvks::KeySwitchKeySet gen_pivotpack_keys(const PirParams &pir_params,
                                    const RlweSk &sk, rng::Csprng &rng,
                                    size_t ell_ks = 0, size_t b_ks = 0);

// PivotPack keys (MHKS): one key per generator, chains to the relaxed per-level
// pack targets (pivotpack_level_targets), which are stored in the set's
// level_targets so every pack function reads them from the keys. Throws if
// the generators cannot reach some level's coset.
bvks::KeySwitchKeySet gen_pivotpack_keys(const PirParams &pir_params,
                                    const RlweSk &sk,
                                    const std::vector<uint32_t> &gens,
                                    rng::Csprng &rng,
                                    size_t ell_ks = 0, size_t b_ks = 0);


// ---------------------------------------------------------------------------
// Flattened form of the data-side tree. The data-side value of every tree
// node is a sum of rows R * tau_w(key data row), so the whole tree collapses to
// one flat multiply-accumulate over tagged rows (m, w, i, R): m = tree level
// of the key, w = an automorphism index mod 2n, i = gadget digit index, R = an
// NTT-form polynomial built offline from the stored node digits. The output is
// the polynomial the tree evaluates, summed in a different order.
// Works with a direct key set (one key per tree level) and with a chained
// (MHKS) key set over a few generators: a chained key switch is a sequence of
// single-generator corrections, and each correction flattens to rows
// R * tau_w(k_b) exactly like a direct one -- the tag's key is the generator
// whose correction it is, and w composes the step's chain suffix with the
// ancestor automorphisms. All keys must carry the same gadget length.
// ---------------------------------------------------------------------------

// Retained state of the flat offline pass: the packed mask, one tag per
// distinct (key, automorphism index) pair, ell digit rows each, and the R
// rows in tag-major, digit-minor order. The rows are stored once, as their
// residues mod q1 and mod q2 in two 32-bit planes (rows32), in log order
// (poly::NttLogOrder). In that order the second operand of row r, the key
// row tau_w(k_b), is a rotation of k_b, so the online pass reads it from the
// query's small key table at the offset yoff holds (macc_limb_planes_rotated)
// and streams only the tables.
struct PivotPackTables {
  struct RowTag {
    uint32_t key_alpha = 0;  // galois index of the source key (direct set:
                              // the level target 2^m+1; chained set: the
                              // generator whose correction this row carries)
    uint32_t w = 0;           // automorphism index applied to the key data rows
  };
  size_t gamma = 0;
  size_t ell = 0;                   // digit rows per tag
  bool halving = false;             // built with halving (PivotPack) or not (CDKS)
  std::vector<uint64_t> a_hat;      // packed mask (coeff, n)
  std::vector<RowTag> tags;         // gamma - 1 entries
  // The tags.size() * ell rows (NTT form, log order) as two residue planes,
  // mod q1 and mod q2, in the tiled layout of limb_planes.h.
  std::vector<uint32_t> rows32[2];
  // The keys the rows read, in the order the query's key table stores them.
  std::vector<uint32_t> key_alphas;
  // yoff[c][r]: where row r reads the key table at a tile of coset c.
  std::vector<uint32_t> yoff[2];
};

// Per-query key table: the residues mod q1 and mod q2 of every key data row,
// in log order, each coset stored twice in a row so that a rotated read of 8
// values never wraps. Key kappa (tables.key_alphas), digit i, coset c starts
// at ((kappa * ell + i) * 2 + c) * n. 16 KB per key row and residue. Filled
// by the first pivotpack_online call with this buffer and reused by every
// later block of the same query; use a fresh buffer with a fresh key set.
struct PivotPackQueryBuffer {
  std::vector<uint32_t> kbx[2];
  bool ready = false;
};

// Companion state that makes the tables updatable per entry: the scaled leaf
// inputs, every tree node's mask value and digit block (post-order, the walk's
// layout), the (level, base) -> post-order index map, and the tag -> row slot
// map, and a 64-bit copy of the rows. Roughly triples the retained
// bytes per block; build it only for
// databases that take incremental updates.
struct PivotPackUpdateState {
  std::vector<std::vector<uint64_t>> leaves;       // scaled leaf inputs (coeff)
  std::vector<std::vector<uint64_t>> node_values;  // per-node mask value (coeff)
  std::vector<std::vector<uint64_t>> node_digits;  // per-node digit block (NTT)
  std::unordered_map<uint64_t, size_t> pos_index;  // (level<<32|base) -> index
  std::unordered_map<uint64_t, size_t> tag_slot;   // (galois<<32|w) -> row slot
  std::vector<size_t> dirty_slots;                 // rows updated in u64 form
                                                   // whose limb planes are stale
  // A 64-bit copy of the table rows. Updates add their deltas here
  // (cheap, contiguous) and pivotpack_refresh_planes re-reduces the touched rows
  // into the planes. Kept only for databases that take updates.
  std::vector<uint64_t> rows;
};

// One-entry update of the tables: leaf `leaf` gets the new mask input
// a_tilde_new (unscaled, as given to the offline builder). Recomputes the
// log2(gamma) tree nodes on the leaf's root path and pushes their digit
// DELTAS through the butterfly (the transport is linear), updating the
// affected rows and a_hat in place. Bit-identical to a full rebuild with the
// changed input. The deltas go into the 64-bit rows upd.rows, and
// pivotpack_refresh_planes reduces the touched rows into
// the residue planes. refresh_planes = false defers that step; call
// pivotpack_refresh_planes before the next query. A single deep update touches up to half the rows, so
// batching several updates under one refresh amortizes the dominant cost.
void pivotpack_update_leaf(PivotPackTables &off, PivotPackUpdateState &upd,
                           size_t leaf,
                           const std::vector<uint64_t> &a_tilde_new,
                           const bvks::KeySwitchKeySet &keys,
                           const PirParams &pir_params,
                           bool refresh_planes = true);

// Rebuild the residue planes of every row in upd.dirty_slots from the 64-bit
// rows, then clear the list.
void pivotpack_refresh_planes(PivotPackTables &off, PivotPackUpdateState &upd,
                              const PirParams &pir_params);

// Flat offline pass: the mask-side tree walk plus the butterfly that collapses
// the stored node digits into the tagged flat rows. Query-independent.
// Pass `upd` to capture the update companion state (see above).
PivotPackTables pivotpack_offline(
    const std::vector<std::vector<uint64_t>> &a_ct_tilde,
    const bvks::KeySwitchKeySet &keys, size_t gamma,
    const PirParams &pir_params, bool halving, PivotPackUpdateState *upd = nullptr);

// Per-query preparation: the key table of `buffer` (see PivotPackQueryBuffer).
// One call serves every block of the query.
void pivotpack_prepare_query(const PivotPackTables &off,
                             const bvks::KeySwitchKeySet &keys,
                             PivotPackQueryBuffer &buffer,
                             const PirParams &pir_params);

// Online per block: the flat multiply-accumulate of the table rows against
// the rotated key rows, then b_values[j] added at coefficient j * (n/gamma).
// Prepares `buffer` first if it is not ready.
RlweCt pivotpack_online(const std::vector<uint64_t> &b_values,
                             const PivotPackTables &off,
                             const bvks::KeySwitchKeySet &keys,
                             PivotPackQueryBuffer &buffer,
                             const PirParams &pir_params);

// Relaxed per-level pack targets over a generator set. Level ell of the pack
// tree does not need the exact index 2^ell + 1: the merge only constrains the
// automorphism's action on the two message classes (fix j = 0 mod 2c, negate
// in place j = c mod 2c, c = n >> ell), which any alpha = 2^ell + 1
// (mod 2^{ell+1}) satisfies; junk positions keep their 2-adic class under any
// odd index, so the tree's cancellation structure is unchanged. This searches
// the coset of every level for the member with the shortest chain over `gens`
// (breadth-first over x -> x*g mod 2n) and returns one index per level
// 1..log2(gamma), or an empty vector if some level's coset is unreachable.
std::vector<uint32_t> pivotpack_level_targets(const std::vector<uint32_t> &gens,
                                                size_t gamma, size_t n);

// Weighted chain cost of the pack tree over `gens` with relaxed targets:
// sum over levels of (node count) * (shortest chain into the level's coset).
// SIZE_MAX if some level's coset is unreachable.
size_t pivotpack_key_switches(const std::vector<uint32_t> &gens, size_t gamma,
                              size_t n);
