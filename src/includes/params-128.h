#pragma once
// PivotPIR's compile-time parameters and public seeds at 128-bit security.
// This file has the layout of params.h and differs from it in q, the error
// width and the gadgets. Nothing includes it: to build with this set, copy it
// over params.h.
//
// Security. n = 2048, q = q1 * q2 with two 27-bit primes, dense ternary
// secret, error standard deviation sqrt(40), unbounded samples. The lattice
// estimator (LWE.estimate with arora-gb denied, the cost model of
// tools/security_estimate.py) gives 128.8 bits as the minimum over its attacks.
// ReinsPIRe's benchmark runs with the same degree, modulus width, secret and
// error variance.
//
// Correctness. The target is a failure probability below 2^-40 per query: the
// Gaussian tail of the response noise with a union bound over the n
// coefficients. With p = 2^12 and the gadgets below, the measured response
// noise gives 2^-87 at 5 fold levels and 2^-54 at 8 fold levels (256 blocks,
// every selector bit set). The noise model agrees with both measurements and
// gives 2^-42 at 10 fold levels, the deepest fold the selector leaves allow.
// In the convention of tools/noise_estimator.py, the gap over the expected
// largest of n noise coefficients, these are budgets of 1.5, 1.2 and 1.1
// bits, and 2^-40 is a budget of 1.06 bits. Every measured query decrypted.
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
// q = q1 * q2, two 27-bit NTT primes. The kernels that read tables work on
// the two residues in 32-bit lanes; everything else sees one 54-bit modulus.
constexpr std::array<size_t, 2> q_limb_widths = {27, 27};
constexpr size_t q_width = q_limb_widths[0] + q_limb_widths[1];
// Plaintext modulus p = 2^plain_width. Five 12-bit entries share one 64-bit word
// of the squished database.
constexpr size_t plain_width = 12;
// The response is switched to a 22-bit prime q_res. Each bit is 512 bytes of
// response. A 21-bit q_res meets the target up to 8 fold levels. A 20-bit
// q_res meets it only with fold{8, 3}.
constexpr size_t q_res_width = 22;
// Error standard deviation sqrt(40). Security depends on q / sigma: at this q
// the level is 128.0 bits at sigma = 5.2 and 125.5 bits at sigma = 2.55.
// Secrets are dense ternary. A 53-bit q with sigma = 3.2 has the same level
// and the same relative noise, with ciphertexts 2% smaller.
constexpr double noise_std_dev = 6.3246;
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
// fold_levels * fold.ell must fit in them: with fold.ell = 6 that is 10 fold
// levels, 1024 blocks.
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

// Expansion keys (MHKS, one generator). 5 * 9 = 45 bits. The expansion noise
// is multiplied by the secret's norm in the conversion and then by the fold
// gadget, so it needs the most digits. (6, 8) has one key row more and a
// budget 0.4 bit larger. (4, 10) has one key row less and meets the target
// only with fold{8, 3} and at most 5 fold levels.
constexpr GadgetShape key_switch{5, 9};
// K_conv, the RLWE-to-RGSW conversion. 2 * 19 = 38 bits; the 16 dropped bits
// multiply s^2, whose squared norm is about 2 ||s||^4. (2, 18) costs 0.4 bit
// and (2, 20) costs 0.2 bit.
constexpr GadgetShape conversion{2, 19};
// The CMux fold's external products. 6 * 4 = 24 bits. The fold's digits cost
// fold time and selector leaves but no key rows. (8, 3) has a budget 0.5 bit
// larger, a third more fold work and at most 8 fold levels.
constexpr GadgetShape fold{6, 4};
// PivotPack's gadget. One digit is the cheapest packing; its noise sits under
// the budget only because PivotPack halves at every merge. Packing alone
// leaves about 3 bits; 2^25 measures the same and 2^24 one bit less.
constexpr GadgetShape pivotpack{1, 26};
// InspiRING's packing gadget (the baseline).
constexpr GadgetShape inspiring_pack{1, 26};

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
