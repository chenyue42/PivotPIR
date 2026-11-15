#include "rgsw.h"
#include "gadget.h"
#include "params.h"
#include "poly.h"
#include "rlwe.h"
#include "hexl/hexl.hpp"
#include <cassert>
#include <cstring>

namespace {

// Decompose one coefficient-form polynomial into g.ell digit rows (NTT form),
// written to g.digits starting at row `first_row`.
void decompose_into(Gadget &g, const uint64_t *poly, size_t first_row) {
  constexpr size_t n = params::degree;
  if (g.work.size() != n) g.work.resize(n);
  gadget::decompose_ntt(poly, n, g.q, g.ell, g.base_log2, g.q_bits, g.approx,
                        g.digits.data() + first_row * n, g.work.data());
}

// out = sum_j digits[j] * rows[j] over `ell` rows, both halves (b, a), NTT
// form. init = true writes `out`; init = false adds to it.
void gadget_matmul(Gadget &g, const uint64_t *digits, const std::vector<uint64_t> *rows,
                   size_t ell, RlweCt &out, bool init) {
  constexpr size_t n = params::degree;
  if (init) {
    if (out.b.size() != n) out.resize(n);
  } else {
    assert(out.b.size() == n && "gadget_matmul(init=false) needs a prior init=true");
  }
  if (g.tmp.size() != n) g.tmp.resize(n);
  for (size_t k = 0; k < 2; ++k) {
    uint64_t *const o = (k == 0) ? out.b.data() : out.a.data();
    poly::ntt_inner_product(
        o, ell, [&](size_t j) { return digits + j * n; },
        [&](size_t j) { return rows[j].data() + k * n; }, g.tmp.data(), n, g.q,
        /*accumulate=*/!init);
  }
  out.ntt_form = true;
}

// One row [b || a] of an RLev or RGSW from a ciphertext.
std::vector<uint64_t> as_row(const RlweCt &ct) {
  std::vector<uint64_t> row(ct.b);
  row.insert(row.end(), ct.a.begin(), ct.a.end());
  return row;
}

}  // namespace

void cmux(Gadget &g, const RgswCt &bit, RlweCt &x, RlweCt &y, RlweCt &result) {
  constexpr size_t n = params::degree;
  rlwe_sub_inplace(y, x, g.q);       // y <- y - x
  external_product(g, bit, y, y);    // y <- bit*(y-x), NTT form
  rlwe_ntt_inv_inplace(y, g.q, n);
  if (&result == &x) rlwe_add_inplace(x, y, g.q);  // result = x + bit*(y-x)
  else               rlwe_add(x, y, result, g.q);
}

void external_product(Gadget &g, const RgswCt &rgsw, const RlweCt &ct, RlweCt &out) {
  // Both halves are decomposed before anything is written, so `out` may alias
  // `ct`. Rows [0, ell) are g^{-1}(b) and pair with the RGSW's first half;
  // rows [ell, 2 ell) are g^{-1}(a) and pair with its second half.
  constexpr size_t n = params::degree;
  if (g.digits.size() < 2 * g.ell * n) g.digits.resize(2 * g.ell * n);
  decompose_into(g, ct.b.data(), 0);
  decompose_into(g, ct.a.data(), g.ell);
  gadget_matmul(g, g.digits.data(), rgsw.data(), g.ell, out, /*init=*/true);
  gadget_matmul(g, g.digits.data() + g.ell * n, rgsw.data() + g.ell, g.ell, out,
                /*init=*/false);
}

void gadget_product(Gadget &g, const uint64_t *poly, const RlevCt &rlev, RlweCt &out) {
  // out = <g^{-1}(poly), rlev> = RLWE(poly * msg(rlev)), NTT form.
  constexpr size_t n = params::degree;
  if (g.digits.size() < g.ell * n) g.digits.resize(g.ell * n);
  decompose_into(g, poly, 0);
  gadget_matmul(g, g.digits.data(), rlev.data(), g.ell, out, /*init=*/true);
}

void rlwe_to_rgsw(Gadget &g, std::vector<RlweCt> query, const RlevCt &rlev_s2,
                 RgswCt &output) {
  // query holds ell RLWE rows with phases m * g_i, in coefficient form.
  constexpr size_t n = params::degree;
  const size_t ell = query.size();
  assert(!query.empty() && !query[0].ntt_form);
  output.resize(2 * ell);
  // First half, RLev(m): the query rows themselves, in NTT form.
  for (size_t i = 0; i < ell; i++) {
    output[i] = as_row(query[i]);
    poly::ntt_fwd(output[i].data(), n, g.q);
    poly::ntt_fwd(output[i].data() + n, n, g.q);
  }
  // Second half, RLev(-s*m). For a row (a, b) with phase b - a*s = m*g_i, the
  // gadget product a (.) RLev(s^2) has phase a*s^2, and adding b into the a
  // slot (a noiseless trivial term) gives phase a*s^2 - b*s = -s*m*g_i. b in
  // NTT form is the first half's row.
  RlweCt &gp = g.conv_gp;
  for (size_t i = 0; i < ell; i++) {
    gadget_product(g, query[i].a.data(), rlev_s2, gp);
    intel::hexl::EltwiseAddMod(gp.a.data(), gp.a.data(), output[i].data(), n, g.q);
    output[ell + i] = as_row(gp);
  }
}

RlevCt encrypt_rlev(Gadget &g, const std::vector<uint64_t> &msg, const RlweSk &sk, size_t slot,
                    rng::Csprng &a_rng, rng::Csprng &noise_rng) {
  constexpr size_t n = params::degree;
  assert(msg.size() == n);
  assert(slot < 2);

  const double sigma = params::noise_std_dev;
  const uint64_t q = g.q;
  // gadget_table[r] = B^(ell-1-r) mod q, MSB first (scaled by 2^drop when
  // approximate, to pair with the approximate decomposition).
  const std::vector<uint64_t> gadget_table =
      gadget::table_for(g.ell, g.base_log2, g.approx, g.q_bits, q);
  RlevCt output(g.ell, std::vector<uint64_t>(2 * n));

  RlweCt ct;
  for (size_t r = 0; r < g.ell; ++r) {
    // Fresh Enc_sk(0) in coefficient form (a from a_rng, e from noise_rng).
    encrypt_zero(sk, n, q, sigma, a_rng, noise_rng, ct, /*ntt_form=*/false);

    // Add gadget * msg into the chosen slot. slot=0 puts the message in the
    // phase (RLev(msg)); slot=1 puts it in the a component so the phase
    // becomes -msg·g·s (RLev(-msg·s)).
    const uint64_t weight = gadget_table[r];
    uint64_t *target = (slot == 0) ? ct.b.data() : ct.a.data();
    for (size_t coef = 0; coef < n; ++coef) {
      const uint64_t mj = msg[coef] % q;
      const uint64_t val =
          static_cast<uint64_t>(static_cast<uint128_t>(mj) * weight % q);
      target[coef] = (target[coef] + val) % q;
    }

    // NTT in place, then concatenate into the row [b || a].
    poly::ntt_fwd(ct.b.data(), n, q);
    poly::ntt_fwd(ct.a.data(), n, q);
    std::memcpy(output[r].data(),     ct.b.data(), n * sizeof(uint64_t));
    std::memcpy(output[r].data() + n, ct.a.data(), n * sizeof(uint64_t));
  }

  return output;
}

RgswCt encrypt_rgsw(Gadget &g, std::vector<uint64_t> const &plaintext,
                   const RlweSk &sk, rng::Csprng &rng) {
  // RGSW(m) = [ RLev(m) ; RLev(-m*s) ] -- the two slot variants of encrypt_rlev.
  RgswCt output = encrypt_rlev(g, plaintext, sk, /*slot=*/0, rng, rng);
  RgswCt half2 = encrypt_rlev(g, plaintext, sk, /*slot=*/1, rng, rng);
  output.insert(output.end(), std::make_move_iterator(half2.begin()),
                std::make_move_iterator(half2.end()));
  return output;
}
RlweCt cmux_fold(Gadget &g, const std::vector<RgswCt> &selectors, std::vector<RlweCt> cts,
                 const std::function<void(size_t, const RlweCt &)> &after_level) {
  const size_t width = size_t{1} << selectors.size();
  assert(!cts.empty() && cts.size() <= width && "more ciphertexts than the fold selects");
  if (cts.size() < width) {
    RlweCt zero;  // a noiseless encryption of zero
    zero.a.assign(cts[0].a.size(), 0);
    zero.b.assign(cts[0].b.size(), 0);
    zero.ntt_form = cts[0].ntt_form;
    cts.resize(width, zero);
  }
  for (size_t level = 0, half = width / 2; half > 0; ++level, half /= 2) {
    for (size_t i = 0; i < half; ++i)
      cmux(g, selectors[level], cts[i], cts[i + half], cts[i]);
    if (after_level) after_level(level, cts[0]);
  }
  return std::move(cts[0]);
}

RlevCt gen_conv_key(const PirParams &pir_params, const RlweSk &sk, rng::Csprng &rng) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  std::vector<uint64_t> neg_s(sk.data.begin(), sk.data.begin() + n);
  poly::ntt_inv(neg_s.data(), n, q);
  for (auto &c : neg_s) c = c ? q - c : 0;
  Gadget g = Gadget::conv(pir_params);
  return encrypt_rlev(g, neg_s, sk, /*slot=*/1, rng, rng);
}
