#include "arith.h"
#include "bv_keyswitch.h"
#include "gadget.h"
#include "tests.h"
#include <cassert>
#include <cmath>
#include <random>

// ============================================================================
// Unit test: gadget decomposition, exact and approximate, at every level the
// code uses it -- single values, whole polynomials (the fold fold site), and
// the key-switch site (params::key_switch).
//
// A gadget decomposition writes a value v modulo q as ell signed digits in
// base 2^b so that sum_i digit[i] * gadget[i] = v (mod q), where gadget[i]
// are fixed scaled powers of the base (the "gadget table"). Every
// homomorphic external product in this codebase is built on this identity,
// and its noise grows with the digit magnitudes, so both the correctness
// and the error size of the decomposition matter.
//
// Two modes are swept over random values:
//   exact  (ell*b >= bit width of q): reconstruction must return v exactly.
//   approx (ell*b <  bit width of q): the lowest (q_bits - ell*b) bits of v
//          are rounded away (the "drop"). This shortens the digits, and in
//          exchange the reconstruction may differ from v by at most
//          2^(drop-1). The test measures the maximum error over many random
//          values and checks it against that bound.
//
// A failure means the decomposition or the gadget table is wrong, which
// would corrupt every external product and therefore every query result.
// ============================================================================

namespace {

using arith::int128_t;

// Reconstruct the value from its digits and the gadget table. Both arrays
// store the most significant digit first.
// reversed=false: correct pairing digit[i] <-> gadget[i].
// reversed=true : flipped pairing digit[i] <-> gadget[ell-1-i] -- expected to
//                 be wrong; used to demonstrate that the order matters.
uint64_t reconstruct(const uint64_t *digits, const std::vector<uint64_t> &gadget,
                     size_t ell, uint64_t q, bool reversed) {
  int128_t acc = 0;
  for (size_t i = 0; i < ell; ++i) {
    const int64_t d = arith::center(digits[i], q);
    const uint64_t g = reversed ? gadget[ell - 1 - i] : gadget[i];
    acc += static_cast<int128_t>(d) * static_cast<int128_t>(g);
  }
  int64_t m = static_cast<int64_t>(acc % static_cast<int128_t>(q));
  if (m < 0) m += static_cast<int64_t>(q);
  return static_cast<uint64_t>(m);
}

double log2_or_zero(double x) { return x <= 0.0 ? 0.0 : std::log2(x); }

// ----------------------------------------------------------------------------
// Sub-case: single-value decompose -> reconstruct across a base sweep.
// With b >= ceil(q_bits/ell) the ell digits cover every bit of q, so the
// decomposition is exact; smaller b leaves the low bits uncovered and
// switches to the approximate mode. Every swept b keeps ell * b at or below
// 60 bits, so the digit math stays inside int64.
// ----------------------------------------------------------------------------
void check_value_decompose(PirParams &pir_params, rng::Csprng &rng) {
  const uint64_t q = pir_params.get_q();
  const size_t q_bits = pir_params.get_ct_mod_width();
  const size_t ell = 4;
  const size_t trials = 200000;
  std::uniform_int_distribution<uint64_t> dist(0, q - 1);

  BENCH_PRINT("q_bits=" << q_bits << ", q=" << q << ", ell=" << ell
               << ", trials=" << trials);
  BENCH_PRINT("exact base_log2 = ceil(q_bits/ell) = "
               << pir_params.get_base_log2_for(ell));

  for (size_t b : {15u, 14u, 13u, 12u, 11u, 10u, 8u}) {
    const bool approx = ell * b < q_bits;
    const size_t drop = approx ? q_bits - ell * b : 0;

    const std::vector<uint64_t> gad =
        (approx ? gadget::table_approx(ell, b, q_bits, q)
                : gadget::table(ell, b, q));

    int64_t max_err = 0;
    double sum_sq = 0.0;
    uint64_t digits[16];
    for (size_t t = 0; t < trials; ++t) {
      const uint64_t v = dist(rng);
      if (approx) {
        gadget::decompose_value_approx(v, b, q, q_bits, digits, ell);
      } else {
        gadget::decompose_value(v, b, q, digits, ell);
      }
      const uint64_t r = reconstruct(digits, gad, ell, q, /*reversed=*/false);
      const int64_t err = arith::center((r + q - v) % q, q);
      const int64_t ae = std::llabs(err);
      if (ae > max_err) max_err = ae;
      sum_sq += static_cast<double>(err) * static_cast<double>(err);
    }

    const double rms = std::sqrt(sum_sq / trials);
    const int64_t err_bound = (drop > 0) ? (int64_t{1} << (drop - 1)) : 0;
    const bool within_bound = (max_err <= err_bound);
    BENCH_PRINT((approx ? "approx" : "exact ")
                 << " b=" << b << " (cover " << ell * b << "/" << q_bits
                 << ", drop " << drop << "): max|err|=2^"
                 << log2_or_zero(static_cast<double>(max_err)) << " rms=2^"
                 << log2_or_zero(rms) << "  bound 2^"
                 << (drop > 0 ? static_cast<double>(drop) - 1.0 : 0.0)
                 << (within_bound ? "  [OK]" : "  [OVER BOUND]"));
    CHECK(within_bound,
          "decomposition error exceeds the drop bound at b=" + std::to_string(b));
  }
}

// ----------------------------------------------------------------------------
// Sub-case: the order convention. With EXACT decomposition the correct
// pairing reconstructs perfectly, while the reversed pairing reconstructs
// nothing meaningful. This is why gadget::decompose_poly stores its digits
// most significant first, in the same order as the gadget table rows.
// ----------------------------------------------------------------------------
void check_order_convention(PirParams &pir_params, rng::Csprng &rng) {
  const uint64_t q = pir_params.get_q();
  const size_t q_bits = pir_params.get_ct_mod_width();
  const size_t ell = 4;
  std::uniform_int_distribution<uint64_t> dist(0, q - 1);

  const size_t b = pir_params.get_base_log2_for(ell);  // exact
  const std::vector<uint64_t> gad = gadget::table(ell, b, q);
  int64_t max_ok = 0, max_rev = 0;
  uint64_t digits[16];
  for (size_t t = 0; t < 10000; ++t) {
    const uint64_t v = dist(rng);
    gadget::decompose_value(v, b, q, digits, ell);
    max_ok = std::max<int64_t>(
        max_ok, std::llabs(arith::center((reconstruct(digits, gad, ell, q, false) + q - v) % q, q)));
    max_rev = std::max<int64_t>(
        max_rev, std::llabs(arith::center((reconstruct(digits, gad, ell, q, true) + q - v) % q, q)));
  }
  BENCH_PRINT("order check (exact): correct-pairing max|err|=2^"
               << log2_or_zero((double)max_ok) << ", reversed-pairing max|err|=2^"
               << log2_or_zero((double)max_rev) << " (reversed should be ~q=2^"
               << q_bits << ")");
  CHECK(max_ok == 0, "correct digit/gadget pairing must reconstruct exactly");
}

// ----------------------------------------------------------------------------
// Sub-case: gadget decomposition round trip on whole polynomials at the
// fold-stage (fold) gadget site, in BOTH modes. The exact mode must
// reconstruct EXACTLY: its unbalanced most significant digit absorbs the top
// bits the other digits do not cover. The approximate mode rounds away the
// lowest (q_bits - L*base_log2) bits, so reconstruction is only required to
// land within half that rounding step. (This is also why an exact gadget
// built at an approximate site's (L, base) would carry noise on the scale of
// q/B^(L-1) and must never be constructed by accident; see the Gadget
// constructor note.)
// ----------------------------------------------------------------------------
void check_decompose_reconstruct(PirParams &pir_params, rng::Csprng &rng) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const size_t q_bits = pir_params.get_ct_mod_width();
  const uint64_t half_q = q >> 1;
  const size_t L = pir_params.get_ell_fold(), base_log2 = pir_params.get_log_B_fold();
  for (const bool approx : {true, false}) {
    if (approx && L * base_log2 >= q_bits) continue;  // approx needs dropped bits
    std::vector<uint64_t> x(n);
    for (auto &v : x) v = rng() % q;
    std::vector<std::vector<uint64_t>> rows(L, std::vector<uint64_t>(n));
    std::vector<uint64_t *> row_ptrs(L);
    for (size_t i = 0; i < L; i++) row_ptrs[i] = rows[i].data();
    std::vector<int64_t> buffer(n);
    gadget::decompose_poly(x.data(), n, q, L, base_log2, q_bits, approx,
                                 row_ptrs.data(), buffer.data());
    auto gadget_table = approx ? gadget::table_approx(L, base_log2, q_bits, q)
                               : gadget::table(L, base_log2, q);
    // The design tolerance of the mode: exact must reconstruct with zero
    // error; approximate may be off by up to half the rounding step
    // 2^(q_bits - L*base_log2).
    const uint64_t bound =
        approx ? (uint64_t{1} << (q_bits - L * base_log2 - 1)) : 0;
    for (size_t k = 0; k < n; k++) {
      uint128_t acc = 0;
      for (size_t r = 0; r < L; r++)
        acc += (static_cast<uint128_t>(rows[r][k]) * gadget_table[r]) % q;
      const uint64_t y = (uint64_t)(acc % q);
      uint64_t d = (x[k] + q - y) % q;
      if (d > half_q) d = q - d;
      CHECK(d <= bound, "decompose/reconstruct error exceeds bound");
    }
  }
  BENCH_PRINT("fold-site poly decompose->reconstruct: approx within delta/2, exact exact [OK]");
}

// ----------------------------------------------------------------------------
// Sub-case: the signed gadget decomposition used by key-switching keys.
// This pins the KEY-SWITCH SITE specifically, at the params::key_switch gadget the
// key-switching keys carry (the generic primitive is covered by the sweeps
// above).
//
// A key-switching key stores its secret material in gadget-decomposed form:
// a value modulo q is written as key_switch.ell signed digits in base B = 2^base_log2,
// so that the digit-weighted sum of the gadget entries gives the value back.
// Small digits keep the key-switching noise small, so the test checks both
// that the reconstruction is right and that every digit stays small.
//
// The test runs in the same mode the pipeline installs (see
// bvks::gen_key_switch_key): approximate when the config sets a nonzero
// approximate base, exact otherwise. In the approximate mode the lowest
// `drop` bits of the value are rounded away, so reconstruction is only
// required to land within half the rounding step, 2^(drop-1).
//
// Checks per random value:
//   1. reconstruction against the same gadget table the keys carry is within
//      the tolerance (0 in the exact mode);
//   2. digit magnitudes: balanced digits are at most B/2; the most
//      significant digit absorbs any carry and may reach B.
// A failure means every key switch (and therefore the whole query
// expansion) would be too noisy or plainly wrong.
// ----------------------------------------------------------------------------
void test_signed_decompose(PirParams &pir_params) {
  const size_t q_bits = pir_params.get_ct_mod_width();
  const size_t base_log2 = bvks::key_switch_base_log2(pir_params);
  const bool approx = params::is_approx(params::key_switch);
  const uint64_t B = uint64_t(1) << base_log2;
  const uint64_t q = pir_params.get_q();
  const uint64_t half_q = q >> 1;
  const size_t drop = approx ? (q_bits - params::key_switch.ell * base_log2) : 0;
  // Reconstruction tolerance: exact = 0; approximate = the rounding grid
  // 2^(drop-1). drop = q_bits - ell * base_log2 <= q_bits - 1 <= 63 (ell >= 1
  // and base_log2 >= 1), so the shift below is always in range.
  assert(drop <= 63);
  uint64_t tol = 0;
  if (drop > 0) tol = uint64_t{1} << (drop - 1);

  // The SAME gadget table the keys carry (MSB-first; in the approximate mode
  // the entries are scaled by 2^drop).
  const std::vector<uint64_t> gadget_tbl =
      approx ? gadget::table_approx(params::key_switch.ell, base_log2, q_bits, q)
             : gadget::table(params::key_switch.ell, base_log2, q);

  rng::Csprng rng(42);
  constexpr size_t num_tests = 10000;
  size_t max_digit_mag = 0;
  uint64_t worst_diff = 0;
  size_t recon_fail = 0, mag_fail = 0;

  for (size_t t = 0; t < num_tests; ++t) {
    const uint64_t val = rng() % q;
    uint64_t digits[params::key_switch.ell];
    if (approx)
      gadget::decompose_value_approx(val, base_log2, q, q_bits, digits,
                                           params::key_switch.ell);
    else
      gadget::decompose_value(val, base_log2, q, digits, params::key_switch.ell);

    // 1. Reconstruction against the gadget table: within tol of val.
    uint128_t reconstructed = 0;
    for (size_t i = 0; i < params::key_switch.ell; ++i)
      reconstructed = (reconstructed +
                       static_cast<uint128_t>(digits[i]) * gadget_tbl[i]) % q;
    uint64_t diff = (val + q - static_cast<uint64_t>(reconstructed)) % q;
    if (diff > half_q) diff = q - diff;
    if (diff > worst_diff) worst_diff = diff;
    if (diff > tol) ++recon_fail;

    // 2. Digit magnitudes: balanced digits <= B/2; the most significant
    //    digit is unbalanced (it absorbs any carry), so allow it up to B.
    for (size_t i = 0; i < params::key_switch.ell; ++i) {
      const uint64_t mag = (digits[i] > half_q) ? (q - digits[i]) : digits[i];
      if (mag > max_digit_mag) max_digit_mag = mag;
      if (mag > (i == 0 ? B : B / 2)) ++mag_fail;
    }
  }

  BENCH_PRINT("signed decompose: " << num_tests << " values, mode="
              << (approx ? "approx" : "exact") << " base_log2=" << base_log2
              << " drop=" << drop << ", worst |recon - val|=" << worst_diff
              << " (tol=" << tol << "), max digit magnitude=" << max_digit_mag
              << " (B/2=" << (B / 2) << ")");
  run_case("KS gadget reconstruction within tolerance", [&] {
    CHECK(recon_fail == 0, std::to_string(recon_fail) +
          " value(s) reconstructed off by more than the drop grid");
  });
  run_case("KS gadget signed digit magnitudes within bounds", [&] {
    CHECK(mag_fail == 0, std::to_string(mag_fail) +
          " digit(s) exceeded the signed magnitude bound");
  });
}

}  // namespace

void PirTest::test_decomp() {
  print_func_name(__FUNCTION__);

  PirParams pir_params;
  rng::Csprng rng(0xC0FFEE);

  run_case("value decompose->reconstruct within bound (base sweep)", [&] {
    check_value_decompose(pir_params, rng);
  });
  PRINT_BAR;
  run_case("digit/gadget order convention (exact pairing reconstructs)", [&] {
    check_order_convention(pir_params, rng);
  });
  PRINT_BAR;
  run_case("fold-site poly decompose->reconstruct round trip", [&] {
    check_decompose_reconstruct(pir_params, rng);
  });
  PRINT_BAR;
  // Key-switch site (params::key_switch): runs its own two run_case sub-cases.
  test_signed_decompose(pir_params);
}
