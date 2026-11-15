#include "pivotpir.h"
#include "tests.h"
#include <random>
#include <stdexcept>
#include <string>

// ============================================================================
// PivotPIR end to end through the library entry points, small and fast.
//
// A random database of 4 blocks x M = 2048 columns, served with update
// support. Several queries for random (block, column) pairs, each under a
// fresh client secret, must decode to the database's column. A few entries
// then change through PivotPirServer::update, and queries for their records
// must return the new values. Then the trust boundaries: a shape with more
// blocks than one selector root holds, malformed requests and responses, and
// database entries of p or more must all be refused with an exception.
// Random seed, printed.
// ============================================================================
void PirTest::test_pivotpir_e2e() {
  print_func_name(__FUNCTION__);
  PirParams pir_params;
  const uint64_t p = pir_params.get_plain_mod();
  rng::Csprng rng(pick_seed(0));
  std::mt19937_64 pick(rng());

  PivotPirShape shape;
  shape.gamma = params::degree;
  shape.rows = 4 * shape.gamma;
  shape.M = 2048;
  std::vector<uint16_t> db(shape.rows * shape.M);
  for (auto &x : db) x = static_cast<uint16_t>(rng() % p);

  PivotPirServer server(pir_params, shape, /*updatable=*/true);
  server.setup(db);
  PivotPirClient client(pir_params, shape);

  auto check_query = [&](size_t block, size_t col) {
    const PivotPirRequest req = client.query(block, col, rng);
    const std::vector<uint64_t> got = client.decode(server.answer(req));
    size_t wrong = 0;
    for (size_t j = 0; j < shape.gamma; ++j)
      wrong += got[j] != db[(block * shape.gamma + j) * shape.M + col];
    CHECK(wrong == 0, std::to_string(wrong) + " entries wrong in block " +
                          std::to_string(block) + ", column " + std::to_string(col));
  };

  run_case("random queries decode to the database (fresh secret each)", [&] {
    for (int t = 0; t < 4; ++t) check_query(pick() % shape.blocks(), pick() % shape.M);
  });
  run_case("a query with noise from the operating system decodes", [&] {
    const size_t block = pick() % shape.blocks(), col = pick() % shape.M;
    const std::vector<uint64_t> got = client.decode(server.answer(client.query(block, col)));
    size_t wrong = 0;
    for (size_t j = 0; j < shape.gamma; ++j)
      wrong += got[j] != db[(block * shape.gamma + j) * shape.M + col];
    CHECK(wrong == 0, std::to_string(wrong) + " entries wrong");
  });
  run_case("updated entries are returned by later queries", [&] {
    for (int t = 0; t < 3; ++t) {
      const size_t row = pick() % shape.rows, col = pick() % shape.M;
      const uint16_t value = static_cast<uint16_t>(pick() % p);
      server.update(row, col, value);
      db[row * shape.M + col] = value;
      check_query(row / shape.gamma, col);
    }
  });

  // Whether calling f throws the exception type E.
  auto throws = [](auto f, auto is_expected) {
    try { f(); } catch (const std::exception &e) { return is_expected(e); }
    return false;
  };
  auto invalid = [](const std::exception &e) {
    return dynamic_cast<const std::invalid_argument *>(&e) != nullptr;
  };
  auto out_of_range = [](const std::exception &e) {
    return dynamic_cast<const std::out_of_range *>(&e) != nullptr;
  };

  run_case("malformed requests are refused before the server reads them", [&] {
    const PivotPirRequest good = client.query(1, 2, rng);
    server.check_request(good);  // the unmodified request passes
    const auto refused = [&](const char *what, auto mutate) {
      PivotPirRequest bad = good;
      mutate(bad);
      CHECK(throws([&] { server.answer(bad); }, invalid),
            std::string("the server accepted a request with ") + what);
    };
    refused("a short query vector", [](PivotPirRequest &r) { r.query.pop_back(); });
    refused("no selector root", [](PivotPirRequest &r) { r.selector_roots.clear(); });
    refused("two selector roots",
            [](PivotPirRequest &r) { r.selector_roots.push_back(r.selector_roots[0]); });
    refused("a short selector root", [](PivotPirRequest &r) { r.selector_roots[0].b.pop_back(); });
    refused("a missing PivotPack key", [](PivotPirRequest &r) { r.pivotpack_keys.keys.pop_back(); });
    refused("a PivotPack key without rows",
            [](PivotPirRequest &r) { r.pivotpack_keys.keys[0].rlev.clear(); });
    refused("a short PivotPack key row",
            [](PivotPirRequest &r) { r.pivotpack_keys.keys[1].rlev[0].pop_back(); });
    refused("an expansion key claiming more digits",
            [](PivotPirRequest &r) { r.expand_keys.keys[0].ell += 1; });
    refused("an expansion key with a zero gadget base",
            [](PivotPirRequest &r) { r.expand_keys.keys[0].base_log2 = 0; });
    refused("a longer expansion chain", [](PivotPirRequest &r) {
      auto &chain = r.expand_keys.chains.begin()->second;
      chain.push_back(chain.empty() ? r.expand_keys.keys[0].alpha : chain[0]);
    });
    refused("other expansion level targets",
            [](PivotPirRequest &r) { r.expand_keys.level_targets[0] += 2; });
    refused("a direct expansion key set", [](PivotPirRequest &r) { r.expand_keys.chained = false; });
    refused("a short conversion key", [](PivotPirRequest &r) { r.conv_key.pop_back(); });
    refused("a short conversion key row", [](PivotPirRequest &r) { r.conv_key[0].resize(7); });
  });

  run_case("the client refuses bad indices and malformed responses", [&] {
    CHECK(throws([&] { client.query(shape.blocks(), 0, rng); }, out_of_range),
          "a block index past the database was accepted");
    CHECK(throws([&] { client.query(0, shape.M, rng); }, out_of_range),
          "a column index past the database was accepted");
    PivotPirClient idle(pir_params, shape);
    RlweCt response = server.answer(client.query(0, 0, rng));
    CHECK(throws([&] { idle.decode(response); },
                 [](const std::exception &e) {
                   return dynamic_cast<const std::logic_error *>(&e) != nullptr;
                 }),
          "decode before any query did not throw");
    response.a.pop_back();
    CHECK(throws([&] { client.decode(response); }, invalid), "a short response was decoded");
  });

  run_case("database entries of p or more are refused", [&] {
    std::vector<uint16_t> bad(db);
    bad[bad.size() / 2] = static_cast<uint16_t>(p);
    PivotPirServer other(pir_params, shape);
    CHECK(throws([&] { other.setup_first_dimension(bad); }, invalid),
          "setup accepted an entry equal to p");
    CHECK(throws([&] { server.update(0, 0, static_cast<uint16_t>(p)); }, invalid),
          "update accepted a value equal to p");
  });

  run_case("a shape with too many blocks for one selector root is refused", [&] {
    // fold.ell digits per fold level must fit in the 2^tree_height leaves.
    const size_t max_levels = (size_t{1} << params::tree_height) / params::fold.ell;
    PivotPirShape big = shape;
    big.rows = (size_t{1} << (max_levels + 1)) * big.gamma;  // one level too many
    auto refused = [&](auto make) {
      try { make(); } catch (const std::invalid_argument &) { return true; }
      return false;
    };
    CHECK(refused([&] { PivotPirClient c(pir_params, big); }), "the client accepted it");
    CHECK(refused([&] { PivotPirServer s(pir_params, big); }), "the server accepted it");
    big.rows /= 2;  // exactly max_levels levels: accepted
    CHECK(!refused([&] { PivotPirClient c(pir_params, big); }), "the client refused the largest shape");
    PivotPirShape wide = shape;
    wide.M = (size_t{1} << 22) + 1;
    CHECK(refused([&] { PivotPirServer s(pir_params, wide); }), "M above 2^22 was accepted");
  });
}
