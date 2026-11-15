#pragma once
// PivotPIR's compile-time parameters and public seeds, in one place.
//
// The runtime values that follow from them (the primes q1, q2, q_res and
// the NTT roots) are computed once by PirParams (pir.h). The database shape
// (rows, the first-dimension width M, gamma) is a runtime choice of the
// caller, see PivotPirShape in pivotpir.h.
#include "csprng.h"
#include <array>
#include <cstddef>
#include <cstdint>

typedef unsigned __int128 uint128_t;

namespace params {
using std::size_t;

// ---------------------------------------------------------------------------
// Ring, moduli and noise
// ---------------------------------------------------------------------------
// Ring degree n of R = Z[X]/(X^n + 1), and the LWE dimension of the first
// dimension.
constexpr size_t degree = 2048;
// q = q1 * q2, two 30-bit NTT primes. The kernels that read tables work on
// the two residues in 32-bit lanes; everything else sees one 60-bit modulus.
// Security: tools/security_estimate.py.
constexpr std::array<size_t, 2> q_limb_widths = {30, 30};
constexpr size_t q_width = q_limb_widths[0] + q_limb_widths[1];
// Plaintext modulus p = 2^plain_width. Five 12-bit entries share one 64-bit word
// of the squished database.
constexpr size_t plain_width = 12;
// The response is switched to a 22-bit prime q_res.
constexpr size_t q_res_width = 22;
// Error standard deviation (as in Spiral and InsPIRe). Secrets are dense
// ternary.
constexpr double noise_std_dev = 2.55;
// Store the database centered in [-p/2, p/2). The first dimension's noise
// grows with the squared norm of the entries, and centering divides it by
// four. The scan keeps entries in [0, p) and uses the identity
//   sum_k (D_k - p/2) b_k = sum_k D_k b_k - (p/2) sum_k b_k,
// so the hint is built from centered entries and the online scan subtracts
// one shared scalar. The client adds p/2 back after decryption.
constexpr bool center_plaintext = true;

// ---------------------------------------------------------------------------
// Selector expansion
// ---------------------------------------------------------------------------
// Levels of the MHKS expansion tree: 2^6 = 64 leaves, one per selector digit.
// fold_levels * fold.ell must fit in them.
constexpr size_t tree_height = 6;

// ---------------------------------------------------------------------------
// Gadgets: (ell, B) as in the paper, with log_B = log2 B
// ---------------------------------------------------------------------------
// log_B = 0 is exact decomposition with base 2^ceil(q_width / ell). log_B > 0
// with ell * log_B < q_width is approximate: the low q_width - ell * log_B
// bits are dropped, which lowers the noise up to a cliff. Tune with
// `--test decomp` and `--test lwe_bench`.
struct GadgetShape {
  size_t ell;    // number of digits
  size_t log_B;  // log2 of the base B; 0 for the exact base
};

// Expansion keys (MHKS, one generator).
constexpr GadgetShape key_switch{3, 14};
// K_conv, the RLWE-to-RGSW conversion. 2 * 19 = 38 bits; the 22 dropped bits
// multiply s^2, and 22 is the limit.
constexpr GadgetShape conversion{2, 19};
// The CMux fold's external products. 6 * 4 = 24 bits; dropping 40 (ell = 5)
// is past the cliff. The fold noise sits under the packing's, so more digits
// buy little: (8, 3) gains 0.3 to 0.5 bit for about 30% more fold time.
constexpr GadgetShape fold{6, 4};
// PivotPack's gadget. One digit is the cheapest packing; its noise sits under
// the budget only because PivotPack halves at every merge.
constexpr GadgetShape pivotpack{1, 29};
// InspiRING's packing gadget (the baseline).
constexpr GadgetShape inspiring_pack{1, 29};

// ---------------------------------------------------------------------------
// PivotPack generators
// ---------------------------------------------------------------------------
// The two MHKS generators of the packing tree. Among all pairs {5, g} at
// n = 2048, {5, 1647} needs the fewest key switches (3192) and puts the fewest
// on one leaf's path (108). Eight pairs tie on both counts, g = 111 + 512 k;
// any of them would do. `--test pivotpack_pair_sweep` recomputes the ranking
// and checks this pair against it; rerun it after changing the degree, and
// `--test pack_pl_sweep` for the gadget.
constexpr std::array<uint32_t, 2> pivotpack_gens = {5, 1647};

// log2 of the base of a gadget site: log_B, or the exact base for log_B = 0.
// `width` is the bit width of the modulus the site decomposes (default q).
constexpr size_t resolve_base(size_t ell, size_t log_B, size_t width = q_width) {
  return log_B ? log_B : (width + ell - 1) / ell;
}
constexpr size_t resolve_base(GadgetShape g) { return resolve_base(g.ell, g.log_B); }
// A site is approximate when its digits leave low bits undecomposed.
constexpr bool is_approx(size_t ell, size_t log_B, size_t width = q_width) {
  return log_B != 0 && ell * log_B < width;
}
constexpr bool is_approx(GadgetShape g) { return is_approx(g.ell, g.log_B); }
}  // namespace params

// ---------------------------------------------------------------------------
// Public seeds
// ---------------------------------------------------------------------------
// The masks (a-halves) of everything the server precomputes on come from
// fixed public seeds, so the precomputation is per database and shared by all
// clients. The b-halves are fresh per query, under a fresh secret, so queries
// stay unlinkable. Each seed is its own name, used as the ChaCha20 key.
//
// The seeds must be distinct. Two ciphertexts or key rows with the same mask
// under one secret leak the difference of their messages: for example, a
// shared mask between the PivotPack and expansion keys leaks a small-error
// relation between tau_5(s) and tau_65(s).
namespace seeds {
// The first dimension's matrix A (the LWE query's masks). The hint D*A is then
// computed once per database.
constexpr rng::Seed first_dim_matrix{"pivotpir/first-dim-matrix"};
// The compressed selector ciphertext. Its mask makes the expansion's a-side
// query-independent (ExpandASideCache).
constexpr rng::Seed selector_mask{"pivotpir/selector-mask"};
// The MHKS expansion keys.
constexpr rng::Seed expansion_key_mask{"pivotpir/expansion-key-mask"};
// The PivotPack keys. The PivotPack tables depend on them and on the hint.
constexpr rng::Seed pivotpack_key_mask{"pivotpir/pivotpack-key-mask"};
// The InspiRING keys (baseline).
constexpr rng::Seed inspiring_key_mask{"pivotpir/inspiring-key-mask"};

static_assert(first_dim_matrix != selector_mask && first_dim_matrix != expansion_key_mask &&
                  first_dim_matrix != pivotpack_key_mask && first_dim_matrix != inspiring_key_mask &&
                  selector_mask != expansion_key_mask && selector_mask != pivotpack_key_mask &&
                  selector_mask != inspiring_key_mask && expansion_key_mask != pivotpack_key_mask &&
                  expansion_key_mask != inspiring_key_mask && pivotpack_key_mask != inspiring_key_mask,
              "public seeds must be distinct");
}  // namespace seeds
