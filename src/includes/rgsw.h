#pragma once
// RLev and RGSW ciphertexts, the gadget products on them, the RLWE-to-RGSW
// conversion and the CMux fold. Definitions in rgsw.cpp.
#include "csprng.h"
#include "pir.h"
#include "rlwe.h"
#include <functional>
#include <vector>

// Both containers are stacks of [b || a] ciphertext rows in NTT form; the
// row count is the contract:
//   RlevCt: ell rows      -- RLev(m), the gadget-scaled encryptions of one message
//   RgswCt:  2*ell rows    -- RGSW(m) = RLev(m) rows then RLev(-s*m) rows
typedef std::vector<std::vector<uint64_t>> RlevCt;
typedef std::vector<std::vector<uint64_t>> RgswCt;

// One gadget site: the decomposition parameters (ell digits of base
// 2^base_log2, exact or approximate) fixed at construction, plus the buffers
// the operations below reuse, so the many external products of a fold do not
// allocate. The operations are free functions that take the site first.
struct Gadget {
  size_t ell;
  size_t base_log2;
  // Approximate gadget: the digits cover only the top ell*base_log2 bits of q
  // and decomposition rounds the rest away. Requires ell*base_log2 <= q_bits.
  bool approx;
  uint64_t q;
  size_t q_bits;

  // Buffers, sized on first use. Every operation below writes them, which is
  // why the operations take the gadget by non-const reference and why one
  // gadget (and the server that owns it) serves one thread at a time.
  std::vector<uint64_t> digits;  // up to 2*ell rows of n digits, NTT form
  std::vector<int64_t> work;     // decomposition scratch, n values
  std::vector<uint64_t> tmp;     // inner-product scratch, n values
  RlweCt conv_gp;                // rlwe_to_rgsw: one gadget product
  std::vector<uint64_t> conv_b;  // rlwe_to_rgsw: b in NTT form

  // `approx` has no default on purpose: every site states its mode.
  Gadget(const PirParams &pir_params, size_t ell_in, size_t base_log2_in, bool approx_in)
      : ell(ell_in), base_log2(base_log2_in), approx(approx_in), q(pir_params.get_q()),
        q_bits(pir_params.get_ct_mod_width()) {}
  // The two sites of params.h: K_conv (params::conversion) and the fold
  // (params::fold).
  static Gadget conv(const PirParams &p) {
    return Gadget(p, p.get_ell_conv(), p.get_log_B_conv(), p.get_conv_approx());
  }
  static Gadget fold(const PirParams &p) {
    return Gadget(p, p.get_ell_fold(), p.get_log_B_fold(), p.get_fold_approx());
  }
};

// CMux gate (CGGI): result = x + (y - x) boxdot RGSW(bit) -- selects y when
// bit = 1, x when bit = 0, without revealing the bit. MUTATES y; result may
// alias x.
void cmux(Gadget &g, const RgswCt &bit, RlweCt &x, RlweCt &y, RlweCt &result);

// The fold: a binary CMux tree that selects cts[index] with selectors[l] =
// RGSW(bit l of index), most significant bit first. cts is padded with zero
// ciphertexts to 2^selectors.size() entries and consumed. after_level, when
// given, is called with each level's number and the first survivor (for noise
// measurements).
RlweCt cmux_fold(Gadget &g, const std::vector<RgswCt> &selectors, std::vector<RlweCt> cts,
                 const std::function<void(size_t, const RlweCt &)> &after_level = {});

// External product RGSW(m) boxdot ct -> out: decompose both halves of ct
// (coefficient form) and take the inner product with the RGSW rows. `out`
// comes out in NTT form and may alias `ct`. m should be 0 or 1 to keep the
// noise small.
void external_product(Gadget &g, const RgswCt &rgsw, const RlweCt &ct, RlweCt &out);

// Gadget product: (one coefficient-form polynomial) (.) RLev -> RLWE (NTT
// form). Decomposes `poly` into ell balanced digits and accumulates the inner
// product against `rlev` (ell rows). Half an external product.
void gadget_product(Gadget &g, const uint64_t *poly, const RlevCt &rlev,
                    RlweCt &out);

// Convert ell RLWE rows (the gadget-scaled selector rows, coefficient form)
// into one RGSW ciphertext using the conversion key RLev(s^2): the first RGSW
// half is the rows themselves; the second is one gadget product per row plus
// a noiseless trivial term. Halves compute and key material versus a full
// RGSW(s) key.
void rlwe_to_rgsw(Gadget &g, std::vector<RlweCt> query, const RlevCt &rlev_s2,
                 RgswCt &output);

// Encrypt a plaintext polynomial as a full RGSW in NTT form (2*ell rows).
RgswCt encrypt_rgsw(Gadget &g, std::vector<uint64_t> const &plaintext,
                   const RlweSk &sk, rng::Csprng &rng);

// Encrypt one RLev: ell rows, row r = RLWE_sk(msg * B^(ell-1-r)) in NTT form,
// message injected into component `slot` (0 -> phase msg*g, RLev(msg);
// 1 -> phase -msg*g*s, RLev(-msg*s)). The conversion key is
// encrypt_rlev(-s, slot=1); a key-switching key is encrypt_rlev(-tau(s), 0).
// The mask a comes from a_rng (a public seed when the server must re-derive
// it), the noise from noise_rng; pass the same rng for both otherwise.
RlevCt encrypt_rlev(Gadget &g, std::vector<uint64_t> const &msg,
                    const RlweSk &sk, size_t slot, rng::Csprng &a_rng,
                    rng::Csprng &noise_rng);

// The conversion key K_conv = RLev(s^2) for the secret sk (NTT form), with the
// conversion gadget (params::conversion). It is encrypt_rlev(-s, slot=1): the
// slot-1 injection puts -msg*s into the phase, so -s gives +s^2. rlwe_to_rgsw
// rebuilds the RLev(s) half of each selector from it. Fresh with every query.
RlevCt gen_conv_key(const PirParams &pir_params, const RlweSk &sk, rng::Csprng &rng);
