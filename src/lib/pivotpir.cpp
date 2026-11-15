#include "pivotpir.h"
#include "first_dim.h"
#include "lwe.h"
#include "poly.h"
#include <bit>
#include <cassert>
#include <stdexcept>
#include <string>

// PivotPack's generators as the key generator takes them.
static std::vector<uint32_t> pivotpack_gens() {
  return {params::pivotpack_gens.begin(), params::pivotpack_gens.end()};
}

size_t PivotPirShape::fold_levels() const {
  return static_cast<size_t>(std::bit_width(blocks() - 1));
}

void PivotPirShape::check() const {
  const size_t n = params::degree;
  if (gamma == 0 || gamma > n || n % gamma != 0 || rows == 0 || rows % gamma != 0 ||
      rows % 4 != 0 || M == 0)
    throw std::invalid_argument(
        "PivotPIR shape: gamma must divide n and the row count, and rows % 4 == 0");
  if (M > (size_t{1} << 22))
    throw std::invalid_argument("PivotPIR shape: M above 2^22 overflows the scan's accumulators");
  if (fold_levels() * params::fold.ell > (size_t{1} << params::tree_height))
    throw std::invalid_argument(
        "PivotPIR shape: too many blocks for one selector root; raise params::tree_height");
}

// ===========================================================================
// Client
// ===========================================================================

PivotPirClient::PivotPirClient(const PirParams &pir_params, PivotPirShape shape)
    : pir_params_(pir_params), shape_(shape) {
  shape.check();
}

void PivotPirClient::new_secret() {
  rng::Csprng rng = rng::Csprng::from_os();
  sk_ = gen_secret_key(params::degree, pir_params_.get_q(), rng);
}

std::vector<uint64_t> PivotPirClient::first_dimension_query(size_t col,
                                                            rng::Csprng &rng) const {
  const LweSk s = lwe_key_from_sk(sk_, params::degree, pir_params_.get_q());
  return fst_dim_query(pir_params_, shape_.M, s, col, rng);
}

void PivotPirClient::add_selectors(PivotPirRequest &req, size_t block,
                                   rng::Csprng &rng) const {
  const size_t levels = shape_.fold_levels();
  if (levels == 0) return;
  std::vector<uint64_t> bits(levels);  // the block index, most significant bit first
  for (size_t i = 0; i < levels; ++i) bits[i] = (block >> (levels - 1 - i)) & 1;
  req.selector_roots = compress_selectors(pir_params_, sk_, bits, rng);
}

void PivotPirClient::add_expand_keys(PivotPirRequest &req, rng::Csprng &rng) const {
  if (shape_.fold_levels() == 0) return;  // one block: nothing to fold
  req.expand_keys = bvks::gen_expand_keys(pir_params_, sk_, rng);
}

void PivotPirClient::add_conv_key(PivotPirRequest &req, rng::Csprng &rng) const {
  if (shape_.fold_levels() == 0) return;  // one block: nothing to fold
  req.conv_key = gen_conv_key(pir_params_, sk_, rng);
}

void PivotPirClient::add_packing_keys(PivotPirRequest &req, rng::Csprng &rng) const {
  req.pivotpack_keys = gen_pivotpack_keys(pir_params_, sk_, pivotpack_gens(), rng,
                                          params::pivotpack.ell, params::pivotpack.log_B);
}

PivotPirRequest PivotPirClient::query(size_t block, size_t col) {
  rng::Csprng rng = rng::Csprng::from_os();
  return query(block, col, rng);
}

PivotPirRequest PivotPirClient::query(size_t block, size_t col, rng::Csprng &rng) {
  if (block >= shape_.blocks() || col >= shape_.M)
    throw std::out_of_range("query: the database has no such block or column");
  new_secret();
  PivotPirRequest req;
  req.query = first_dimension_query(col, rng);
  add_selectors(req, block, rng);
  add_expand_keys(req, rng);
  add_conv_key(req, rng);
  add_packing_keys(req, rng);
  return req;
}

std::vector<uint64_t> PivotPirClient::decode(const RlweCt &response, int *budget_bits,
                                             uint64_t *noise_norm) const {
  constexpr size_t n = params::degree;
  if (sk_.data.size() != n) throw std::logic_error("decode: no query was made");
  if (response.a.size() != n || response.b.size() != n)
    throw std::invalid_argument("decode: the response is not a ciphertext of degree n");
  // PivotPack puts entry j at coefficient j * (n / gamma).
  const size_t stride = n / shape_.gamma;
  const RlwePt pt =
      decrypt_response(pir_params_, sk_, response, budget_bits, noise_norm, shape_.gamma, stride);
  // The database is stored centered; add p/2 back.
  const uint64_t p = pir_params_.get_plain_mod(), offset = pir_params_.get_plain_offset();
  std::vector<uint64_t> out(shape_.gamma);
  for (size_t j = 0; j < shape_.gamma; ++j) out[j] = (pt.data[j * stride] + offset) % p;
  return out;
}

RlwePt decrypt_response(const PirParams &pir_params, const RlweSk &sk, const RlweCt &response,
                        int *budget_bits, uint64_t *noise_norm, size_t num_slots,
                        size_t stride) {
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q_res();
  // The secret under q_res: coefficient form, -1 re-encoded as q_res - 1,
  // back to NTT form.
  RlweSk sk_small;
  sk_small.data.assign(sk.data.begin(), sk.data.begin() + n);
  poly::ntt_inv(sk_small.data.data(), n, pir_params.get_q());
  for (auto &c : sk_small.data) c = (c > 1) ? q - 1 : c;
  poly::ntt_fwd(sk_small.data.data(), n, q);
  // The modulus switch's rounding can leave coefficients equal to q_res.
  RlweCt ct = response;
  for (auto &c : ct.b) c %= q;
  for (auto &c : ct.a) c %= q;
  RlwePt pt;
  const int budget = decrypt_and_budget(ct, sk_small, n, q, pir_params.get_plain_mod(), pt,
                                        noise_norm, num_slots, stride);
  if (budget_bits) *budget_bits = budget;
  return pt;
}

// ===========================================================================
// Server
// ===========================================================================

PivotPirServer::PivotPirServer(const PirParams &pir_params, PivotPirShape shape,
                               bool updatable)
    : pir_params_(pir_params), shape_(shape), updatable_(updatable),
      conv_gadget_(Gadget::conv(pir_params)),
      fold_gadget_(Gadget::fold(pir_params)) {
  shape.check();
}

void PivotPirServer::setup(std::vector<uint16_t> db) {
  setup_first_dimension(std::move(db));
  setup_packing();
  setup_expansion();
}

void PivotPirServer::setup_first_dimension(std::vector<uint16_t> db) {
  if (db.size() != shape_.rows * shape_.M)
    throw std::invalid_argument("database size != rows * M");
  // A larger entry would spill into its neighbour's 12-bit lane of the
  // squished database, while the hint would still be built from its value.
  const uint64_t p = pir_params_.get_plain_mod();
  for (uint16_t entry : db)
    if (entry >= p) throw std::invalid_argument("database entry >= p");
  hint_ = fst_dim_hint(pir_params_, db.data(), shape_.rows, shape_.M);
  squished_db_ = squish_db(db.data(), shape_.rows, shape_.M);
  if (updatable_) db_ = std::move(db);
}

std::vector<uint64_t> PivotPirServer::leaf_input(size_t row) const {
  LweCt lwe;
  lwe.a = hint_[row];
  lwe.b = 0;  // the offline pass reads only the mask half
  return std::move(lwe_to_trivial_rlwe(lwe, params::degree, pir_params_.get_q()).a);
}

void PivotPirServer::setup_packing() {
  // The tables read only the keys' public masks, which every query's keys
  // share, so a throwaway secret builds them.
  rng::Csprng rng = rng::Csprng::from_os();
  const RlweSk throwaway = gen_secret_key(params::degree, pir_params_.get_q(), rng);
  const size_t gamma = shape_.gamma, blocks = shape_.blocks();
  std::vector<std::vector<uint64_t>> inputs(gamma);
  mask_keys_ = gen_pivotpack_keys(pir_params_, throwaway, pivotpack_gens(), rng,
                                  params::pivotpack.ell, params::pivotpack.log_B);
  pivotpack_.assign(blocks, {});
  if (updatable_) pivotpack_update_.assign(blocks, {});
  for (size_t blk = 0; blk < blocks; ++blk) {
    for (size_t j = 0; j < gamma; ++j) inputs[j] = leaf_input(blk * gamma + j);
    pivotpack_[blk] = pivotpack_offline(inputs, mask_keys_, gamma, pir_params_, /*halving=*/true,
                                        updatable_ ? &pivotpack_update_[blk] : nullptr);
  }
}

void PivotPirServer::setup_expansion() {
  // The roots and the expansion key share public masks across all queries,
  // so a throwaway secret and zero selector bits give the same mask side.
  const size_t levels = shape_.fold_levels();
  if (levels == 0) return;
  rng::Csprng rng = rng::Csprng::from_os();
  const RlweSk throwaway = gen_secret_key(params::degree, pir_params_.get_q(), rng);
  expand_mask_keys_ = bvks::gen_expand_keys(pir_params_, throwaway, rng);
  const std::vector<RlweCt> roots = compress_selectors(
      pir_params_, throwaway, std::vector<uint64_t>(levels, 0), rng);
  expand_cache_ = expand_a_side(roots, expand_mask_keys_, pir_params_,
                                pir_params_.get_expan_height(),
                                levels * pir_params_.get_ell_fold());
}

std::vector<RgswCt> PivotPirServer::selectors(const PivotPirRequest &req) {
  return convert_selectors(expand_selectors(req), req);
}

std::vector<RlweCt> PivotPirServer::expand_selectors(const PivotPirRequest &req) const {
  if (shape_.fold_levels() == 0) return {};
  return expand_b_side(req.selector_roots, expand_cache_, req.expand_keys, pir_params_);
}

std::vector<RgswCt> PivotPirServer::convert_selectors(std::vector<RlweCt> slots,
                                                     const PivotPirRequest &req) {
  const size_t levels = shape_.fold_levels();
  std::vector<RgswCt> sel(levels);
  if (levels == 0) return sel;
  const size_t ell = pir_params_.get_ell_fold();
  for (size_t i = 0; i < levels; ++i) {
    std::vector<RlweCt> group(std::make_move_iterator(slots.begin() + i * ell),
                              std::make_move_iterator(slots.begin() + (i + 1) * ell));
    rlwe_to_rgsw(conv_gadget_, std::move(group), req.conv_key, sel[i]);
  }
  return sel;
}

std::vector<uint64_t> PivotPirServer::first_dimension(const PivotPirRequest &req) const {
  return fst_dim_scan(pir_params_, squished_db_.data(), shape_.rows, shape_.M, req.query);
}

std::vector<RlweCt> PivotPirServer::pack(const std::vector<uint64_t> &scan,
                                         const PivotPirRequest &req) const {
  const size_t gamma = shape_.gamma, blocks = shape_.blocks();
  std::vector<RlweCt> packed(blocks);
  std::vector<uint64_t> b(gamma);
  PivotPackQueryBuffer buffer;  // this query's rotated key rows, shared by all blocks
  for (size_t blk = 0; blk < blocks; ++blk) {
    for (size_t j = 0; j < gamma; ++j) b[j] = scan[blk * gamma + j];
    packed[blk] = pivotpack_online(b, pivotpack_[blk], req.pivotpack_keys, buffer, pir_params_);
  }
  return packed;
}

RlweCt PivotPirServer::fold(std::vector<RlweCt> blocks, const std::vector<RgswCt> &selectors) {
  return cmux_fold(fold_gadget_, selectors, std::move(blocks));
}

void PivotPirServer::switch_modulus(RlweCt &ct) const {
  rlwe_mod_switch_inplace(ct, pir_params_.get_q(), pir_params_.get_q_res());
}

// The client's key set must have the structure of the server's own (built
// from the same public parameters): the online passes read digit counts,
// chains and level targets from the request's keys while they walk tables
// that were laid out for the server's.
static bool same_structure(const bvks::KeySwitchKeySet &theirs,
                           const bvks::KeySwitchKeySet &ours) {
  if (theirs.chained != ours.chained || theirs.keys.size() != ours.keys.size() ||
      theirs.chains != ours.chains || theirs.level_targets != ours.level_targets)
    return false;
  for (size_t i = 0; i < ours.keys.size(); ++i) {
    const bvks::KeySwitchKey &t = theirs.keys[i], &o = ours.keys[i];
    if (t.alpha != o.alpha || t.ell != o.ell || t.base_log2 != o.base_log2 ||
        t.approx != o.approx || t.rlev.size() != o.ell)
      return false;
    for (const auto &row : t.rlev)
      if (row.size() != 2 * params::degree) return false;
  }
  return true;
}

void PivotPirServer::check_request(const PivotPirRequest &req) const {
  constexpr size_t n = params::degree;
  auto reject = [](const char *what) {
    throw std::invalid_argument(std::string("malformed request: ") + what);
  };
  if (req.query.size() != shape_.M) reject("the query vector does not have M values");
  if (!same_structure(req.pivotpack_keys, mask_keys_)) reject("PivotPack keys");
  if (shape_.fold_levels() == 0) return;  // one block: no selectors and no fold
  if (req.selector_roots.size() != 1 || req.selector_roots[0].a.size() != n ||
      req.selector_roots[0].b.size() != n || req.selector_roots[0].ntt_form)
    reject("selector root");
  if (!same_structure(req.expand_keys, expand_mask_keys_)) reject("expansion keys");
  if (req.conv_key.size() != pir_params_.get_ell_conv()) reject("conversion key");
  for (const auto &row : req.conv_key)
    if (row.size() != 2 * n) reject("conversion key");
}

RlweCt PivotPirServer::answer(const PivotPirRequest &req) {
  check_request(req);
  std::vector<RgswCt> sel = selectors(req);
  RlweCt out = fold(pack(first_dimension(req), req), sel);
  switch_modulus(out);
  return out;
}

void PivotPirServer::update(size_t row, size_t col, uint16_t value) {
  constexpr size_t n = params::degree;
  if (!updatable_) throw std::logic_error("server was built without update support");
  if (row >= shape_.rows || col >= shape_.M) throw std::out_of_range("update: no such entry");
  if (value >= pir_params_.get_plain_mod()) throw std::invalid_argument("update: value >= p");
  const uint64_t q = pir_params_.get_q();
  const uint16_t old = db_[row * shape_.M + col];
  if (old == value) return;
  db_[row * shape_.M + col] = value;
  // The squished word: entry col sits in word col % W, 12-bit lane col / W.
  const size_t W = squished_width(shape_.M);
  uint64_t &word = squished_db_[row * W + col % W];
  const unsigned shift = static_cast<unsigned>(12 * (col / W));
  word = (word & ~(uint64_t{0xFFF} << shift)) | (uint64_t{value} << shift);
  // The hint row: H_row += (value - old) * A[col,:].
  const uint64_t delta = (static_cast<uint64_t>(value) + q - old) % q;
  fst_dim_hint_update_entry(pir_params_, hint_[row].data(), col, delta);
  // The PivotPack rows on the changed leaf's path.
  const size_t blk = row / shape_.gamma;
  pivotpack_update_leaf(pivotpack_[blk], pivotpack_update_[blk], row % shape_.gamma,
                       leaf_input(row), mask_keys_, pir_params_);
}
