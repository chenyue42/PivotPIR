#pragma once
// Pivot-Ring: single-server PIR with a ring first dimension, built on the
// PivotPIR library (query compression and MHKS expansion, RLWE-to-RGSW
// conversion, the CMux fold).
//
// The server keeps nothing per client. A request carries the compressed query
// and the two keys the server needs to expand and fold it:
//
//   client  roots        a few RLWE ciphertexts that hold, compressed, the
//                        one-hot vector of the first dimension and the fold
//                        selectors
//           expand_keys  one MHKS generator key
//           conv_key     K_conv = RLev(s^2)
//
//   server  expand           roots -> one RLWE ciphertext per leaf
//           convert          selector leaves -> one RGSW ciphertext per level
//           first dimension  sum over the columns of (database polynomial) *
//                            (one-hot leaf): one ciphertext per row
//           fold             CMux tree over the rows
//           modulus switch   q -> q_res
//
// The masks of the roots and of the expansion key come from public seeds. The
// mask (a) side of the expansion and of the first dimension therefore does
// not depend on the query, and the server computes it once per database.
// Online it works on the body (b) side only.
#include "bv_keyswitch.h"
#include "compress_expand.h"
#include "pir.h"
#include "rgsw.h"
#include "ring_shape.h"
#include "rlwe.h"
#include <cstdint>
#include <vector>

// ---------------------------------------------------------------------------
// Shared by client and server
// ---------------------------------------------------------------------------

// Everything the client sends with one query.
struct PivotRingRequest {
  std::vector<RlweCt> roots;          // compressed query
  bvks::KeySwitchKeySet expand_keys;  // MHKS expansion key
  RlevCt conv_key;                    // K_conv = RLev(s^2)
};

// A gadget site of ring_params.h at the ciphertext modulus.
Gadget ring_gadget(const PirParams &pir_params, params::GadgetShape shape);
// The expansion key for the secret sk: one generator, chained to every level.
bvks::KeySwitchKeySet ring_expand_keys(const PirParams &pir_params, const RlweSk &sk,
                                       rng::Csprng &rng);
// The conversion key K_conv = RLev(s^2) with the conversion gadget.
RlevCt ring_conv_key(const PirParams &pir_params, const RlweSk &sk, rng::Csprng &rng);
// Compress one constant per leaf into roots; leaf j expands to an encryption
// of consts[j]. The masks come from ring_seeds::query_mask.
std::vector<RlweCt> ring_compress(const PirParams &pir_params, const RlweSk &sk,
                                  const std::vector<uint64_t> &consts, rng::Csprng &noise_rng);

// Request and response sizes in bytes, with every polynomial bit-packed at
// its modulus. Only b-components travel: the masks come from seeds.
size_t ring_query_bytes(const RingShape &shape);
size_t ring_key_bytes();
size_t ring_response_bytes(const PirParams &pir_params);

// The noise of a response under the secret sk, for measurements. Both values
// are in the unit of noise_budget (PivotPIR's rlwe.h): the error scaled by p
// at the response modulus, so decryption fails when a coefficient reaches
// q_res / 2. `largest` is the infinity norm and `sum_squares` the sum of the
// n squared coefficients.
struct ResponseNoise {
  double largest = 0;
  double sum_squares = 0;
};
ResponseNoise response_noise(const PirParams &pir_params, const RlweSk &sk, const RlweCt &response);

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------
class PivotRingClient {
 public:
  PivotRingClient(const PirParams &pir_params, RingShape shape);

  // A query for polynomial `index`, under a fresh secret.
  PivotRingRequest query(size_t index);

  // The n entries of the queried polynomial. budget_bits receives the noise
  // budget of the response and noise_norm the norm behind it (see
  // decrypt_response in PivotPIR's pivotpir.h).
  std::vector<uint16_t> decode(const RlweCt &response, int *budget_bits = nullptr,
                               uint64_t *noise_norm = nullptr) const;
  // The noise of a response to the last query.
  ResponseNoise noise(const RlweCt &response) const { return response_noise(pir_params_, sk_, response); }

 private:
  PirParams pir_params_;
  RingShape shape_;
  rng::Csprng rng_;
  RlweSk sk_;  // the secret of the last query
};

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------
class PivotRingServer {
 public:
  PivotRingServer(const PirParams &pir_params, RingShape shape);

  // ---- Offline, once per database. setup() runs the three steps in order.
  void setup(const std::vector<uint16_t> &db);
  // Store the database: polys() polynomials of n entries in [0, p), one
  // polynomial after another. The server keeps them in NTT form.
  void encode_database(const std::vector<uint16_t> &db);
  // The mask side of the expansion. Independent of the database.
  void setup_expansion();
  // The mask side of the first dimension. Needs the two steps above.
  void setup_first_dimension();

  // ---- Online. answer() runs the stages below in order.
  RlweCt answer(const PivotRingRequest &req);
  std::vector<RlweCt> expand(const PivotRingRequest &req) const;
  // Consumes the selector leaves.
  std::vector<RgswCt> convert(std::vector<RlweCt> &leaves, const PivotRingRequest &req);
  // Reads the bodies of the one-hot leaves and returns one ciphertext per row.
  std::vector<RlweCt> first_dimension(const std::vector<RlweCt> &leaves);
  RlweCt fold(std::vector<RlweCt> rows, const std::vector<RgswCt> &selectors);
  void switch_modulus(RlweCt &ct) const;

  // ---- Updates. Each one leaves the server as a full setup() with the
  // changed database would.
  std::vector<uint16_t> read_record(size_t index) const;
  void update_record(size_t index, const std::vector<uint16_t> &entries);
  void update_entry(size_t index, size_t position, uint16_t value);

  // Bytes the server keeps: the database in NTT form, and the tables of the
  // two mask sides.
  size_t database_bytes() const;
  size_t table_bytes() const;

  // True when both servers hold the same database and tables.
  bool same_state(const PivotRingServer &other) const;

 private:
  // The first-dimension product for one polynomial per column (coefficient
  // form modulo q): one polynomial per row, in coefficient form modulo q.
  // It works limb by limb and composes the two results.
  std::vector<std::vector<uint64_t>> scan(const std::vector<const uint64_t *> &columns);
  // One polynomial of n entries, centered, in NTT form modulo limb 0 or 1 of q.
  void encode_limb(const uint16_t *entries, size_t limb, uint64_t *out) const;

  PirParams pir_params_;
  RingShape shape_;
  Gadget conv_gadget_, fold_gadget_;

  // The database in NTT form, one array per limb of q, slot-major (see
  // ring_kernels.h).
  std::vector<uint32_t> db_[2];
  // Mask side of the expansion: the digits of every substitution and the
  // masks of the leaves.
  bvks::KeySwitchKeySet expand_mask_keys_;
  ExpandASideCache expand_cache_;
  // Mask side of the first dimension: the mask of each row's ciphertext.
  std::vector<std::vector<uint64_t>> row_masks_;

  // Scratch of scan(), kept between queries.
  std::vector<uint32_t> query_limbs_[2];
  std::vector<uint64_t> product_limbs_[2];
};
