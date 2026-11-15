#include "pivot_ring.h"
#include "arith.h"
#include "poly.h"
#include "ring_kernels.h"
#include <algorithm>
#include <stdexcept>

namespace {
constexpr size_t n = params::degree;
}

PivotRingServer::PivotRingServer(const PirParams &pir_params, RingShape shape)
    : pir_params_(pir_params),
      shape_(shape),
      conv_gadget_(ring_gadget(pir_params, ring_params::conversion)),
      fold_gadget_(ring_gadget(pir_params, ring_params::fold)) {
  if (shape.first_dim == 0 || shape.rest == 0)
    throw std::invalid_argument("PivotRingServer: empty shape");
  if (shape.leaves() > ring_params::leaf_capacity)
    throw std::invalid_argument("PivotRingServer: the shape needs more leaves than a query has");
}

// ---------------------------------------------------------------------------
// Offline
// ---------------------------------------------------------------------------

void PivotRingServer::setup(const std::vector<uint16_t> &db) {
  encode_database(db);
  setup_expansion();
  setup_first_dimension();
}

void PivotRingServer::encode_limb(const uint16_t *entries, size_t limb, uint64_t *out) const {
  const auto &crt = pir_params_.get_composite_rns();
  const uint64_t q_limb = limb == 0 ? crt.q1 : crt.q2;
  const uint64_t p = pir_params_.get_plain_mod(), offset = pir_params_.get_plain_offset();
  uint64_t largest = 0;
  for (size_t i = 0; i < n; ++i) {
    const uint64_t v = entries[i];
    largest = std::max(largest, v);
    // Centered entry v - p/2, as a residue of the limb.
    out[i] = v >= offset ? v - offset : v + (q_limb - offset);
  }
  if (largest >= p) throw std::invalid_argument("database entry >= p");
  poly::ntt_fwd(out, n, q_limb);
}

void PivotRingServer::encode_database(const std::vector<uint16_t> &db) {
  const size_t polys = shape_.polys();
  if (db.size() != polys * n) throw std::invalid_argument("database size != polys * n");
  for (auto &limb : db_) limb.assign(n * polys, 0);

  // Polynomials are encoded a tile at a time and then transposed into the
  // slot-major layout, 16 slots at once. Each pass over the tile reads one
  // cache line of every polynomial and writes 16 sequential streams, one per
  // slot. A tile is large so that the streams are long, and small enough to
  // stay in the cache.
  constexpr size_t tile = 1024, stride = 16;
  const size_t tile_polys = std::min(tile, polys);
  std::vector<uint64_t> poly(n);
  std::vector<uint32_t> encoded(tile_polys * n);
  for (size_t base = 0; base < polys; base += tile) {
    const size_t count = std::min(tile, polys - base);
    for (size_t limb = 0; limb < 2; ++limb) {
      for (size_t t = 0; t < count; ++t) {
        encode_limb(db.data() + (base + t) * n, limb, poly.data());
        uint32_t *row = encoded.data() + t * n;
        for (size_t i = 0; i < n; ++i) row[i] = static_cast<uint32_t>(poly[i]);
      }
      uint32_t *limb_db = db_[limb].data() + base;
      for (size_t slot0 = 0; slot0 < n; slot0 += stride)
        for (size_t t = 0; t < count; ++t) {
          const uint32_t *row = encoded.data() + t * n + slot0;
          for (size_t k = 0; k < stride; ++k) limb_db[(slot0 + k) * polys + t] = row[k];
        }
    }
  }
}

void PivotRingServer::setup_expansion() {
  // The roots and the expansion key have public masks, shared by all queries.
  // A throwaway secret and zero constants therefore give the same mask side.
  rng::Csprng rng = rng::Csprng::from_os();
  const RlweSk throwaway = gen_secret_key(n, pir_params_.get_q(), rng);
  expand_mask_keys_ = ring_expand_keys(pir_params_, throwaway, rng);
  const std::vector<RlweCt> roots =
      ring_compress(pir_params_, throwaway, std::vector<uint64_t>(shape_.leaves(), 0), rng);
  expand_cache_ = expand_a_side(roots, expand_mask_keys_, pir_params_, ring_params::tree_height,
                                shape_.leaves());
}

void PivotRingServer::setup_first_dimension() {
  if (db_[0].empty() || expand_cache_.leaf_a.size() < shape_.first_dim)
    throw std::logic_error("setup_first_dimension: run encode_database and setup_expansion first");
  // The first dimension is linear, so the masks of its outputs are the
  // product of the database with the masks of the one-hot leaves.
  std::vector<const uint64_t *> leaf_masks(shape_.first_dim);
  for (size_t c = 0; c < shape_.first_dim; ++c) leaf_masks[c] = expand_cache_.leaf_a[c].data();
  row_masks_ = scan(leaf_masks);
}

std::vector<std::vector<uint64_t>> PivotRingServer::scan(
    const std::vector<const uint64_t *> &columns) {
  const size_t cols = shape_.first_dim, rows = shape_.rest;
  const auto &crt = pir_params_.get_composite_rns();
  const uint64_t limbs[2] = {crt.q1, crt.q2};
  constexpr size_t tile = 16;
  std::vector<uint64_t> buffer(tile * n);
  // The product of each limb, in coefficient form, row after row.
  std::vector<uint64_t> residues[2];

  for (size_t limb = 0; limb < 2; ++limb) {
    const uint64_t q_limb = limbs[limb];
    const auto reduce = arith::barrett_u64_setup(q_limb);
    query_limbs_[limb].resize(n * cols);
    product_limbs_[limb].resize(n * rows);

    // The query in the kernel's form: reduce to the limb, NTT, slot-major.
    for (size_t base = 0; base < cols; base += tile) {
      const size_t count = std::min(tile, cols - base);
      for (size_t t = 0; t < count; ++t) {
        uint64_t *poly = buffer.data() + t * n;
        for (size_t i = 0; i < n; ++i)
          poly[i] = arith::barrett_reduce_u64(columns[base + t][i], reduce);
        poly::ntt_fwd(poly, n, q_limb);
      }
      for (size_t slot = 0; slot < n; ++slot) {
        uint32_t *run = query_limbs_[limb].data() + slot * cols + base;
        for (size_t t = 0; t < count; ++t) run[t] = static_cast<uint32_t>(buffer[t * n + slot]);
      }
    }

    ring_matvec(db_[limb].data(), query_limbs_[limb].data(), product_limbs_[limb].data(), rows,
                cols, n, q_limb);

    // Back to coefficient form, a few rows at a time so that each slot's run
    // of the product array is read once.
    residues[limb].resize(rows * n);
    for (size_t base = 0; base < rows; base += tile) {
      const size_t count = std::min(tile, rows - base);
      for (size_t slot = 0; slot < n; ++slot) {
        const uint64_t *run = product_limbs_[limb].data() + slot * rows + base;
        for (size_t t = 0; t < count; ++t) residues[limb][(base + t) * n + slot] = run[t];
      }
      for (size_t t = 0; t < count; ++t)
        poly::ntt_inv(residues[limb].data() + (base + t) * n, n, q_limb);
    }
  }

  std::vector<std::vector<uint64_t>> out(rows, std::vector<uint64_t>(n));
  for (size_t r = 0; r < rows; ++r)
    for (size_t i = 0; i < n; ++i)
      out[r][i] = arith::crt_compose(residues[0][r * n + i], residues[1][r * n + i], crt.q1,
                                     crt.q2, crt.q1_inv_mod_q2);
  return out;
}

// ---------------------------------------------------------------------------
// Online
// ---------------------------------------------------------------------------

RlweCt PivotRingServer::answer(const PivotRingRequest &req) {
  std::vector<RlweCt> leaves = expand(req);
  const std::vector<RgswCt> selectors = convert(leaves, req);
  RlweCt response = fold(first_dimension(leaves), selectors);
  switch_modulus(response);
  return response;
}

std::vector<RlweCt> PivotRingServer::expand(const PivotRingRequest &req) const {
  if (req.roots.size() != shape_.roots())
    throw std::invalid_argument("expand: wrong number of roots for this database");
  return expand_b_side(req.roots, expand_cache_, req.expand_keys, pir_params_);
}

std::vector<RgswCt> PivotRingServer::convert(std::vector<RlweCt> &leaves,
                                             const PivotRingRequest &req) {
  const size_t levels = shape_.fold_levels(), ell = ring_params::fold.ell;
  std::vector<RgswCt> selectors(levels);
  for (size_t g = 0; g < levels; ++g) {
    const auto first = leaves.begin() + shape_.first_dim + g * ell;
    std::vector<RlweCt> group(std::make_move_iterator(first), std::make_move_iterator(first + ell));
    rlwe_to_rgsw(conv_gadget_, std::move(group), req.conv_key, selectors[g]);
  }
  return selectors;
}

std::vector<RlweCt> PivotRingServer::first_dimension(const std::vector<RlweCt> &leaves) {
  if (row_masks_.size() != shape_.rest)
    throw std::logic_error("first_dimension: the server is not set up");
  std::vector<const uint64_t *> bodies(shape_.first_dim);
  for (size_t c = 0; c < shape_.first_dim; ++c) bodies[c] = leaves[c].b.data();
  std::vector<std::vector<uint64_t>> products = scan(bodies);
  std::vector<RlweCt> rows(shape_.rest);
  for (size_t r = 0; r < shape_.rest; ++r) {
    rows[r].b = std::move(products[r]);
    rows[r].a = row_masks_[r];
    rows[r].ntt_form = false;
  }
  return rows;
}

RlweCt PivotRingServer::fold(std::vector<RlweCt> rows, const std::vector<RgswCt> &selectors) {
  const size_t levels = selectors.size();
  if (levels == 0) return std::move(rows[0]);
  // Level 0 pairs row i with row i + half. A row without a partner stays as
  // it is: a query for it has selector bit 0, and a query with bit 1 selects
  // among the rows that do have partners.
  size_t half = size_t{1} << (levels - 1);
  for (size_t i = 0; i + half < rows.size(); ++i)
    cmux(fold_gadget_, selectors[0], rows[i], rows[i + half], rows[i]);
  rows.resize(half);
  for (size_t level = 1; level < levels; ++level) {
    half /= 2;
    for (size_t i = 0; i < half; ++i)
      cmux(fold_gadget_, selectors[level], rows[i], rows[i + half], rows[i]);
  }
  return std::move(rows[0]);
}

void PivotRingServer::switch_modulus(RlweCt &ct) const {
  rlwe_mod_switch_inplace(ct, pir_params_.get_q(), pir_params_.get_q_res());
}

// ---------------------------------------------------------------------------
// Updates
// ---------------------------------------------------------------------------

std::vector<uint16_t> PivotRingServer::read_record(size_t index) const {
  const size_t polys = shape_.polys();
  if (index >= polys) throw std::invalid_argument("read_record: index past the database");
  // One limb is enough: the centered entries are far below it.
  const uint64_t q_limb = pir_params_.get_composite_rns().q1;
  const uint64_t offset = pir_params_.get_plain_offset();
  std::vector<uint64_t> poly(n);
  for (size_t slot = 0; slot < n; ++slot) poly[slot] = db_[0][slot * polys + index];
  poly::ntt_inv(poly.data(), n, q_limb);
  std::vector<uint16_t> entries(n);
  for (size_t i = 0; i < n; ++i) entries[i] = static_cast<uint16_t>((poly[i] + offset) % q_limb);
  return entries;
}

void PivotRingServer::update_record(size_t index, const std::vector<uint16_t> &entries) {
  const size_t polys = shape_.polys();
  if (index >= polys) throw std::invalid_argument("update_record: index past the database");
  if (entries.size() != n) throw std::invalid_argument("update_record: a record has n entries");
  const auto &crt = pir_params_.get_composite_rns();
  const uint64_t limbs[2] = {crt.q1, crt.q2};
  const size_t row = index / shape_.first_dim, column = index % shape_.first_dim;

  // Per limb: replace the stored polynomial, and multiply the difference by
  // the mask of the record's one-hot leaf. The mask of the record's row
  // changes by that product. The other rows and the expansion do not change.
  std::vector<uint64_t> change[2];
  std::vector<uint64_t> fresh(n), leaf_mask(n);
  for (size_t limb = 0; limb < 2; ++limb) {
    const uint64_t q_limb = limbs[limb];
    encode_limb(entries.data(), limb, fresh.data());
    for (size_t i = 0; i < n; ++i) leaf_mask[i] = expand_cache_.leaf_a[column][i] % q_limb;
    poly::ntt_fwd(leaf_mask.data(), n, q_limb);
    change[limb].resize(n);
    for (size_t slot = 0; slot < n; ++slot) {
      uint32_t &stored = db_[limb][slot * polys + index];
      const uint64_t delta = fresh[slot] >= stored ? fresh[slot] - stored : fresh[slot] + q_limb - stored;
      change[limb][slot] = arith::mulmod(delta, leaf_mask[slot], q_limb);
      stored = static_cast<uint32_t>(fresh[slot]);
    }
    poly::ntt_inv(change[limb].data(), n, q_limb);
  }
  const uint64_t q = pir_params_.get_q();
  uint64_t *mask = row_masks_[row].data();
  for (size_t i = 0; i < n; ++i) {
    const uint64_t sum =
        mask[i] + arith::crt_compose(change[0][i], change[1][i], crt.q1, crt.q2, crt.q1_inv_mod_q2);
    mask[i] = sum >= q ? sum - q : sum;
  }
}

void PivotRingServer::update_entry(size_t index, size_t position, uint16_t value) {
  if (position >= n) throw std::invalid_argument("update_entry: position past the record");
  std::vector<uint16_t> entries = read_record(index);
  entries[position] = value;
  update_record(index, entries);
}

// ---------------------------------------------------------------------------
// Sizes and comparison
// ---------------------------------------------------------------------------

size_t PivotRingServer::database_bytes() const {
  return (db_[0].size() + db_[1].size()) * sizeof(uint32_t);
}

size_t PivotRingServer::table_bytes() const {
  size_t words = 0;
  for (const auto &mask : row_masks_) words += mask.size();
  for (const auto &digits : expand_cache_.node_digits) words += digits.size();
  for (const auto &mask : expand_cache_.leaf_a) words += mask.size();
  return words * sizeof(uint64_t);
}

bool PivotRingServer::same_state(const PivotRingServer &other) const {
  return db_[0] == other.db_[0] && db_[1] == other.db_[1] && row_masks_ == other.row_masks_;
}
