#include "pir.h"
#include "params.h"
#include "arith.h"
#include "poly.h"
#include "hexl/hexl.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>

void PirParams::init_composite_rns() {
  // Two NTT-friendly primes, q = q1 * q2. The table-reading kernels split
  // values into (mod q1, mod q2) for 32x32->64 multiplies; everything else
  // (decomposition, key switching, external products) sees one 60-bit modulus.
  std::vector<size_t> rns_bits(params::q_limb_widths.begin(), params::q_limb_widths.end());
  auto rns_primes = arith::ntt_primes(rns_bits, params::degree);
  const uint64_t q1 = rns_primes[0];
  const uint64_t q2 = rns_primes[1];
  const uint64_t crt_mod = q1 * q2;
  const uint64_t w1 = intel::hexl::MinimalPrimitiveRoot(2 * params::degree, q1);
  const uint64_t w2 = intel::hexl::MinimalPrimitiveRoot(2 * params::degree, q2);
  const uint64_t q1_inv = arith::invmod(q1, q2);
  if (q1_inv == 0) throw std::runtime_error("PirParams: q1 and q2 must be coprime");
  const uint64_t w_crt = arith::crt_compose(w1 % q1, w2 % q2, q1, q2, q1_inv);
  poly::register_ntt_root(params::degree, crt_mod, w_crt);
  q_ = crt_mod;
  composite_rns_.q1 = q1;
  composite_rns_.q2 = q2;
  composite_rns_.q1_inv_mod_q2 = q1_inv;
}

PirParams::PirParams() {
  init_composite_rns();

  // =============== Plaintext modulus ===============
  plain_mod_ = uint64_t{1} << params::plain_width;

  // =============== Small modulus for mod-switch ===============
  q_res_ = arith::ntt_primes({params::q_res_width}, params::degree)[0];
}

void PirParams::print_params() const {
  std::cout << std::string(78, '=') << std::endl;
  std::cout << "                            PIR PARAMETERS" << std::endl;
  std::cout << std::string(78, '=') << std::endl;

  auto field = [](const std::string &label, const std::string &value) {
    std::string padded = "  " + label;
    if (padded.size() < 32) padded.resize(32, ' ');
    std::cout << padded << ": " << value << std::endl;
  };
  auto num = [&field](const std::string &label, auto value) {
    field(label, std::to_string(value));
  };
  auto gadget = [&field](const std::string &label, params::GadgetShape g) {
    field(label, "ell = " + std::to_string(g.ell) + ", B = 2^" +
                     std::to_string(params::resolve_base(g)) +
                     (params::is_approx(g) ? " (approximate)" : " (exact)"));
  };
  auto with_bits = [](uint64_t v) {
    return std::to_string(v) + " (" +
           std::to_string(static_cast<int>(std::ceil(std::log2(v)))) + " bits)";
  };

  std::cout << " query expansion" << std::endl;
  num("tree height", get_expan_height());

  std::cout << " gadgets" << std::endl;
  gadget("expansion key switch", params::key_switch);
  gadget("conversion", params::conversion);
  gadget("fold", params::fold);
  gadget("PivotPack", params::pivotpack);

  std::cout << " ring and moduli" << std::endl;
  num("ring degree", params::degree);
  field("secret key", "dense ternary");
  field("ciphertext modulus q", with_bits(q_));
  field("plaintext modulus p", with_bits(plain_mod_));
  field("response modulus q_res", with_bits(q_res_));
  field("q = q1 * q2", std::to_string(composite_rns_.q1) + " * " + std::to_string(composite_rns_.q2));
  std::cout << std::string(78, '=') << std::endl;
}
