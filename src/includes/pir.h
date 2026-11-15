#pragma once

#include "params.h"
#include <bit>
#include <cstdint>
#include <vector>

// q = q1 * q2 and its NTT roots.
struct CompositeRnsTables {
  uint64_t q1 = 0;              // first RNS limb (params::q_limb_widths[0] bits)
  uint64_t q2 = 0;              // second RNS limb (params::q_limb_widths[1] bits)
  uint64_t q1_inv_mod_q2 = 0;   // for CRT-compose hot path
};

class PirParams {
public:
  PirParams();
  PirParams(const PirParams &pir_params) = default;

  // Ciphertext modulus bit width.
  inline size_t get_ct_mod_width() const { return params::q_width; }
  inline uint64_t get_q_res() const { return q_res_; }
  // Response size in bytes: one ciphertext = two polynomials, each
  // coefficient stored at the mod-switched width ceil(log2(q_res)).
  inline size_t get_response_size() const {
    const size_t w = std::bit_width(q_res_ - 1);
    return (2 * params::degree * w + 7) / 8;
  }

  // Gadget sites (see params.h): length, resolved base, approximate flag.
  // Exact base for an arbitrary length (= resolve with base knob 0).
  inline size_t get_base_log2_for(size_t ell) const { return params::resolve_base(ell, 0); }
  // Fold (CMux) gadget, the fold site.
  inline size_t get_ell_fold() const { return params::fold.ell; }
  inline size_t get_log_B_fold() const { return params::resolve_base(params::fold); }
  inline bool get_fold_approx() const { return params::is_approx(params::fold); }
  // Gadget-product (RLWE->RGSW) gadget.
  inline size_t get_ell_conv() const { return params::conversion.ell; }
  inline size_t get_log_B_conv() const { return params::resolve_base(params::conversion); }
  inline bool get_conv_approx() const { return params::is_approx(params::conversion); }

  inline uint64_t get_plain_mod() const { return plain_mod_; }
  // Offset subtracted from every stored database coefficient (0 when the
  // config does not center).
  inline uint64_t get_plain_offset() const {
    return params::center_plaintext ? plain_mod_ / 2 : 0;
  }
  // THE ciphertext modulus: one uint64_t Q (composite q1*q2 on every config).
  inline uint64_t get_q() const { return q_; }
  inline const CompositeRnsTables &get_composite_rns() const { return composite_rns_; }
  inline size_t get_expan_height() const { return params::tree_height; }
  // Standard deviation σ of the Gaussian error distribution used during
  // encryption and key generation. Defined in params::noise_std_dev.
  inline double get_noise_std_dev() const { return params::noise_std_dev; }


  void print_params() const;

private:
  uint64_t q_res_ = 0;
  uint64_t plain_mod_ = 0;
  uint64_t q_ = 0;
  CompositeRnsTables composite_rns_;

  // Populate q_ and composite_rns_, and register the CRT-combined 2n-th root
  // (poly::register_ntt_root) so later NTT calls on the composite modulus
  // pick it up (HEXL's default constructor assumes a prime).
  void init_composite_rns();
};
