#pragma once
// Pivot-Ring's own parameters. The ring (degree n, modulus q, error width,
// secret distribution), the plaintext modulus p and the response modulus
// q_res come from PivotPIR's params.h, so both schemes run on the same ring
// and share its security level.
#include "csprng.h"
#include "params.h"
#include <cstddef>

namespace ring_params {
using params::GadgetShape;
using std::size_t;

// ---------------------------------------------------------------------------
// Query expansion
// ---------------------------------------------------------------------------
// A query is up to `num_roots` compressed ciphertexts. The server expands each
// through `tree_height` levels, so a query has at most
// num_roots * 2^tree_height leaves. The leaves hold the one-hot vector of the
// first dimension and the selectors of the fold. More roots give a wider
// first dimension and a larger request; a taller tree gives more leaves per
// root and more expansion noise.
constexpr size_t tree_height = 8;
constexpr size_t num_roots = 2;
constexpr size_t leaf_capacity = num_roots << tree_height;

// ---------------------------------------------------------------------------
// Gadgets: (ell, B) with log_B = log2 B, as in PivotPIR's params.h
// ---------------------------------------------------------------------------
// Expansion key (MHKS, one generator). Its noise passes the first dimension,
// which multiplies it by the norm of a database polynomial, so this site sets
// most of the response noise.
constexpr GadgetShape key_switch{6, 9};
// Conversion key K_conv = RLev(s^2). 2 * 21 = 42 bits; the dropped bits
// multiply s^2, whose squared norm is about 2 ||s||^4.
constexpr GadgetShape conversion{2, 21};
// The CMux fold's external products. 3 * 8 = 24 bits. The fold's digits cost
// fold time and leaves but no key rows.
constexpr GadgetShape fold{3, 8};

// log2 of a site's base and whether its digits leave low bits undecomposed.
constexpr size_t log_base(GadgetShape g) { return params::resolve_base(g); }
constexpr bool approx(GadgetShape g) { return params::is_approx(g); }
}  // namespace ring_params

namespace ring_seeds {
// Masks (a-components) of the compressed query. They are public, so the mask
// side of the expansion and of the first dimension does not depend on the
// query and the server computes it once. The expansion key's masks come from
// PivotPIR's seeds::expansion_key_mask.
constexpr rng::Seed query_mask{"pivotring/query-mask"};
}  // namespace ring_seeds
