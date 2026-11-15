#include "pivot_ring.h"
#include "gadget.h"
#include "pivotpir.h"
#include "arith.h"
#include "poly.h"
#include <algorithm>
#include <stdexcept>

// ---------------------------------------------------------------------------
// Shared by client and server
// ---------------------------------------------------------------------------

Gadget ring_gadget(const PirParams &pir_params, params::GadgetShape shape) {
  return Gadget(pir_params, shape.ell, ring_params::log_base(shape), ring_params::approx(shape));
}

bvks::KeySwitchKeySet ring_expand_keys(const PirParams &pir_params, const RlweSk &sk,
                                       rng::Csprng &rng) {
  const size_t height = ring_params::tree_height;
  const std::vector<uint32_t> generators{bvks::expansion_generator(params::degree, height)};
  return bvks::gen_expand_keys(pir_params, sk, generators, height, rng,
                               ring_params::key_switch.ell,
                               ring_params::log_base(ring_params::key_switch));
}

RlevCt ring_conv_key(const PirParams &pir_params, const RlweSk &sk, rng::Csprng &rng) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  // K_conv is encrypt_rlev(-s, slot 1): that slot puts -msg * s into the
  // phase, so the message -s gives s^2.
  std::vector<uint64_t> neg_s(sk.data.begin(), sk.data.begin() + n);
  poly::ntt_inv(neg_s.data(), n, q);
  for (auto &c : neg_s) c = c ? q - c : 0;
  Gadget g = ring_gadget(pir_params, ring_params::conversion);
  return encrypt_rlev(g, neg_s, sk, /*slot=*/1, rng, rng);
}

std::vector<RlweCt> ring_compress(const PirParams &pir_params, const RlweSk &sk,
                                  const std::vector<uint64_t> &consts, rng::Csprng &noise_rng) {
  rng::Csprng mask_rng(ring_seeds::query_mask);
  return compress_constants(pir_params, sk, consts, ring_params::tree_height, mask_rng,
                            noise_rng);
}

static size_t poly_bytes() { return (params::degree * params::q_width + 7) / 8; }

size_t ring_query_bytes(const RingShape &shape) { return shape.roots() * poly_bytes(); }

size_t ring_key_bytes() {
  return (ring_params::key_switch.ell + ring_params::conversion.ell) * poly_bytes();
}

size_t ring_response_bytes(const PirParams &pir_params) { return pir_params.get_response_size(); }

ResponseNoise response_noise(const PirParams &pir_params, const RlweSk &sk,
                             const RlweCt &response) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q_res(), p = pir_params.get_plain_mod();
  // The secret at the response modulus: -1 becomes q_res - 1.
  std::vector<uint64_t> s(sk.data.begin(), sk.data.begin() + n);
  poly::ntt_inv(s.data(), n, pir_params.get_q());
  for (auto &c : s) c = c > 1 ? q - 1 : c;
  poly::ntt_fwd(s.data(), n, q);
  // phase = b - a * s
  std::vector<uint64_t> phase(n);
  for (size_t i = 0; i < n; ++i) phase[i] = response.a[i] % q;
  poly::ntt_fwd(phase.data(), n, q);
  for (size_t i = 0; i < n; ++i) phase[i] = arith::mulmod(phase[i], s[i], q);
  poly::ntt_inv(phase.data(), n, q);
  ResponseNoise noise;
  for (size_t i = 0; i < n; ++i) {
    const uint64_t diff = (response.b[i] % q + q - phase[i]) % q;
    // p * phase modulo q_res, centered: the message cancels and p * error remains.
    const uint64_t scaled = arith::mulmod(diff, p % q, q);
    const double centered = scaled > q / 2 ? static_cast<double>(q - scaled) : static_cast<double>(scaled);
    noise.largest = std::max(noise.largest, centered);
    noise.sum_squares += centered * centered;
  }
  return noise;
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

PivotRingClient::PivotRingClient(const PirParams &pir_params, RingShape shape)
    : pir_params_(pir_params), shape_(shape), rng_(rng::Csprng::from_os()) {}

PivotRingRequest PivotRingClient::query(size_t index) {
  if (index >= shape_.polys()) throw std::invalid_argument("query: index past the database");
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params_.get_q(), p = pir_params_.get_plain_mod();
  sk_ = gen_secret_key(n, q, rng_);

  const size_t column = index % shape_.first_dim, row = index / shape_.first_dim;
  const size_t levels = shape_.fold_levels(), ell = ring_params::fold.ell;

  // One constant per leaf. The one-hot vector carries Delta = round(q / p) at
  // the wanted column. Fold level g carries its selector bit times the fold
  // gadget, most significant bit of the row first.
  std::vector<uint64_t> consts(shape_.leaves(), 0);
  consts[column] = (q + p / 2) / p;
  const std::vector<uint64_t> gadget_rows =
      gadget::table_for(ell, ring_params::log_base(ring_params::fold),
                        ring_params::approx(ring_params::fold), params::q_width, q);
  for (size_t g = 0; g < levels; ++g) {
    if (((row >> (levels - 1 - g)) & 1) == 0) continue;
    for (size_t c = 0; c < ell; ++c) consts[shape_.first_dim + g * ell + c] = gadget_rows[c];
  }

  PivotRingRequest req;
  req.roots = ring_compress(pir_params_, sk_, consts, rng_);
  req.expand_keys = ring_expand_keys(pir_params_, sk_, rng_);
  req.conv_key = ring_conv_key(pir_params_, sk_, rng_);
  return req;
}

std::vector<uint16_t> PivotRingClient::decode(const RlweCt &response, int *budget_bits,
                                              uint64_t *noise_norm) const {
  constexpr size_t n = params::degree;
  if (sk_.data.size() != n) throw std::logic_error("decode: no query was made");
  const RlwePt pt = decrypt_response(pir_params_, sk_, response, budget_bits, noise_norm);
  // The database is stored centered; add p/2 back.
  const uint64_t p = pir_params_.get_plain_mod(), offset = pir_params_.get_plain_offset();
  std::vector<uint16_t> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint16_t>((pt.data[i] + offset) % p);
  return out;
}
