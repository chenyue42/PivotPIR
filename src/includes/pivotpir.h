#pragma once
// PivotPIR: the protocol assembled from the primitives.
//
// The database is a rows x M matrix of plaintext entries (values < p). The
// client asks for one column of one block, where a block is gamma consecutive
// rows; the answer is one RLWE ciphertext holding those gamma entries.
//
//   client   query():   the LWE query vector for the column (first dimension),
//                       one compressed RLWE ciphertext for the fold selectors,
//                       and fresh keys: the MHKS expansion key, K_conv and the
//                       PivotPack keys. Every query uses a fresh secret.
//   server   setup():   once per database: the hint D*A, the squished
//                       database, the PivotPack tables and the expansion's mask
//                       side. None of it depends on any client.
//            answer():  selectors (expand + convert), first dimension,
//                       PivotPack, fold, modulus switch. Each stage is also a
//                       public method, so benchmarks can time them.
//            update():  one changed entry patches the squished word, one hint
//                       row and the PivotPack rows on one leaf's path.
//   client   decode():  decrypts the response into the block's gamma entries.
//
// Threads. The library runs on one core. A client or a server object holds
// scratch buffers, so one object serves one thread at a time. Different
// objects may run in different threads: the library's own scratch buffers and
// lookup tables are per thread. Construct the first PirParams before starting
// threads.
#include "bv_keyswitch.h"
#include "compress_expand.h"
#include "rgsw.h"
#include "packing_pivotpack.h"
#include "pir.h"
#include "rlwe.h"
#include <cstdint>
#include <vector>

struct PivotPirShape {
  size_t rows = 0, M = 0, gamma = params::degree;
  size_t blocks() const { return rows / gamma; }
  // Fold tree height ceil(log2(blocks)); missing leaves are zero ciphertexts.
  size_t fold_levels() const;
  // Throws std::invalid_argument unless gamma divides n and the row count,
  // rows % 4 == 0, 0 < M <= 2^22 (the scan adds a row's products without
  // reducing, first_dim.h), and the fold's selectors fit in one expansion
  // tree: fold_levels() * fold.ell <= 2^tree_height (1024 blocks today).
  void check() const;
};

// Decrypt a response switched to q_res under the secret sk (stored under q).
// budget_bits and noise_norm, when given, receive the noise budget and the
// noise's infinity norm (see noise_budget) over the coefficients
// j * stride, j < num_slots (num_slots = 0: all n).
RlwePt decrypt_response(const PirParams &pir_params, const RlweSk &sk, const RlweCt &response,
                        int *budget_bits = nullptr, uint64_t *noise_norm = nullptr,
                        size_t num_slots = 0, size_t stride = 1);

// Everything the client sends with one query.
struct PivotPirRequest {
  std::vector<uint64_t> query;           // first-dimension LWE query vector (M values)
  std::vector<RlweCt> selector_roots;    // compressed fold selectors
  bvks::KeySwitchKeySet expand_keys;     // MHKS expansion key
  RlevCt conv_key;                       // K_conv = RLev(s^2)
  bvks::KeySwitchKeySet pivotpack_keys;  // PivotPack keys
};

class PivotPirClient {
 public:
  PivotPirClient(const PirParams &pir_params, PivotPirShape shape);

  // A query for column `col` of block `block`, under a fresh secret. The
  // secret is kept until decode() reads the response, and replaced by the next
  // query. Throws std::out_of_range if the database has no such entry.
  PivotPirRequest query(size_t block, size_t col);
  // The same with the caller's noise source, for reproducible tests. The
  // public masks are the same in every query, so privacy needs noise that
  // never repeats: two queries with equal noise reveal the difference of what
  // they ask for. Outside tests use the overload above, which draws the noise
  // from the operating system.
  PivotPirRequest query(size_t block, size_t col, rng::Csprng &rng);
  // The block's gamma entries from the server's response. Throws if no query
  // was made or the response is not one ciphertext of degree n.
  std::vector<uint64_t> decode(const RlweCt &response, int *budget_bits = nullptr,
                               uint64_t *noise_norm = nullptr) const;

  // The query's parts, separately (for timing). query() calls them in order.
  void new_secret();
  std::vector<uint64_t> first_dimension_query(size_t col, rng::Csprng &rng) const;
  void add_selectors(PivotPirRequest &req, size_t block, rng::Csprng &rng) const;
  // The two keys that turn the selector root into RGSW selectors: the MHKS
  // expansion key and K_conv. Both are skipped when there is one block.
  void add_expand_keys(PivotPirRequest &req, rng::Csprng &rng) const;
  void add_conv_key(PivotPirRequest &req, rng::Csprng &rng) const;
  void add_packing_keys(PivotPirRequest &req, rng::Csprng &rng) const;

 private:
  PirParams pir_params_;
  PivotPirShape shape_;
  RlweSk sk_;  // the current query's secret, until the next query
};

class PivotPirServer {
 public:
  PivotPirServer(const PirParams &pir_params, PivotPirShape shape,
                 bool updatable = false);

  // Offline, once per database: db holds rows * M entries below p, row-major.
  void setup(std::vector<uint16_t> db);
  // The offline stages separately (for timing); setup() calls them in order.
  void setup_first_dimension(std::vector<uint16_t> db);
  void setup_packing();
  void setup_expansion();

  // Online: one query's answer, and its stages. A request comes from an
  // untrusted client, and its sizes and key structure drive what the stages
  // read. answer() checks them first (check_request); the stage methods are
  // public for timing and assume a checked request.
  RlweCt answer(const PivotPirRequest &req); // overall structure
  // Throws std::invalid_argument unless req has exactly the shape this
  // server's tables were built for: M query values, one selector root, key
  // sets with the server's generators, gadgets and chains, and rows of 2n
  // words. Values are not range-checked: a request with values outside
  // [0, q) only spoils its own answer.
  void check_request(const PivotPirRequest &req) const;
  std::vector<RgswCt> selectors(const PivotPirRequest &req);  // expand, then convert
  std::vector<RlweCt> expand_selectors(const PivotPirRequest &req) const;
  std::vector<RgswCt> convert_selectors(std::vector<RlweCt> slots, const PivotPirRequest &req);
  std::vector<uint64_t> first_dimension(const PivotPirRequest &req) const;
  std::vector<RlweCt> pack(const std::vector<uint64_t> &scan, const PivotPirRequest &req) const;
  RlweCt fold(std::vector<RlweCt> blocks, const std::vector<RgswCt> &selectors);
  void switch_modulus(RlweCt &ct) const;

  // One changed entry: D[row][col] = value < p. Needs updatable = true.
  void update(size_t row, size_t col, uint16_t value);

  const PivotPirShape &shape() const { return shape_; }
  // Stored state, for size reports.
  const std::vector<uint64_t> &squished_db() const { return squished_db_; }
  const std::vector<std::vector<uint64_t>> &hint() const { return hint_; }
  const std::vector<PivotPackTables> &pivotpack_tables() const { return pivotpack_; }
  const ExpandASideCache &expansion_cache() const { return expand_cache_; }

 private:
  std::vector<uint64_t> leaf_input(size_t row) const;  // PivotPack input of one hint row

  PirParams pir_params_;
  PivotPirShape shape_;
  bool updatable_;
  std::vector<uint16_t> db_;             // kept only when updatable
  std::vector<uint64_t> squished_db_;    // the database as the scan reads it
  std::vector<std::vector<uint64_t>> hint_;
  bvks::KeySwitchKeySet mask_keys_;      // PivotPack key masks (public)
  bvks::KeySwitchKeySet expand_mask_keys_;  // expansion key masks (public)
  std::vector<PivotPackTables> pivotpack_;
  std::vector<PivotPackUpdateState> pivotpack_update_;
  ExpandASideCache expand_cache_;
  Gadget conv_gadget_, fold_gadget_;
};
