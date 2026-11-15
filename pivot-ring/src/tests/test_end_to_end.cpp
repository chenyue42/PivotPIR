#include "tests.h"
#include "csprng.h"
#include "pivot_ring.h"
#include <cstdio>

std::vector<uint16_t> random_database(size_t entries, uint64_t p, uint64_t seed) {
  rng::Csprng rng(seed, /*label=*/1);
  std::vector<uint16_t> db(entries);
  // Four entries from each 64-bit word.
  for (size_t i = 0; i < entries; i += 4) {
    uint64_t word = rng();
    for (size_t k = 0; k < 4 && i + k < entries; ++k, word >>= 16)
      db[i + k] = static_cast<uint16_t>((word & 0xFFFF) % p);
  }
  return db;
}

namespace {
constexpr size_t n = params::degree;

// Query `index` and compare the answer with the database. Returns the noise
// budget of the response, or -1 on a wrong answer.
int query_and_check(PivotRingClient &client, PivotRingServer &server,
                    const std::vector<uint16_t> &db, size_t index) {
  const PivotRingRequest req = client.query(index);
  const RlweCt response = server.answer(req);
  int budget = 0;
  const std::vector<uint16_t> record = client.decode(response, &budget);
  for (size_t i = 0; i < n; ++i)
    if (record[i] != db[index * n + i]) return -1;
  return budget;
}
}  // namespace

int test_end_to_end(const Options &opt) {
  PirParams pir_params;
  int failures = 0;
  // A one-root shape with an odd number of rows, a shape without a fold, and
  // a planned shape that uses several roots.
  RingShape tiny;
  tiny.first_dim = 32;
  tiny.rest = 7;
  RingShape flat;
  flat.first_dim = 48;
  flat.rest = 1;
  for (const RingShape &shape : {tiny, flat, RingShape::plan(2000)}) {
    const std::vector<uint16_t> db =
        random_database(shape.polys() * n, pir_params.get_plain_mod(), opt.seed);
    PivotRingServer server(pir_params, shape);
    server.setup(db);
    PivotRingClient client(pir_params, shape);
    int min_budget = 1 << 20;
    size_t wrong = 0;
    const size_t last = shape.polys() - 1;
    for (size_t index : {size_t{0}, size_t{1}, last / 3, last / 2 + 1, last - 1, last}) {
      const int budget = query_and_check(client, server, db, index);
      if (budget < 0) ++wrong;
      else if (budget < min_budget) min_budget = budget;
    }
    std::printf("  first dimension %3zu, rows %3zu, %zu fold levels, %zu roots: %s",
                shape.first_dim, shape.rest, shape.fold_levels(), shape.roots(),
                wrong ? "WRONG ANSWER" : "ok");
    if (!wrong) std::printf(", smallest budget %d bits", min_budget);
    std::printf("\n");
    failures += wrong != 0;
  }
  std::printf("test_end_to_end: %s\n", failures ? "FAILED" : "passed");
  return failures;
}

int test_updates(const Options &opt) {
  PirParams pir_params;
  const uint64_t p = pir_params.get_plain_mod();
  RingShape shape;
  shape.first_dim = 32;
  shape.rest = 7;
  std::vector<uint16_t> db = random_database(shape.polys() * n, p, opt.seed);
  PivotRingServer server(pir_params, shape);
  server.setup(db);
  PivotRingClient client(pir_params, shape);
  int failures = 0;

  // One changed entry, a whole changed record, and a second entry in a
  // record that already changed.
  auto change_entry = [&](size_t index, size_t position) {
    const uint16_t value = static_cast<uint16_t>((db[index * n + position] + 1234) % p);
    db[index * n + position] = value;
    server.update_entry(index, position, value);
  };
  change_entry(3, 17);
  const size_t record_index = shape.polys() - 2;
  std::vector<uint16_t> record = random_database(n, p, opt.seed + 1);
  std::copy(record.begin(), record.end(), db.begin() + record_index * n);
  server.update_record(record_index, record);
  change_entry(record_index, 2047);

  // The updated server holds what a server built from the changed database holds.
  PivotRingServer rebuilt(pir_params, shape);
  rebuilt.setup(db);
  const bool same = server.same_state(rebuilt);
  std::printf("  updated server equals a rebuilt one: %s\n", same ? "yes" : "NO");
  failures += !same;
  // And it answers with the changed records.
  for (size_t index : {size_t{3}, record_index, size_t{4}}) {
    const bool ok = query_and_check(client, server, db, index) >= 0;
    std::printf("  query for record %zu after the updates: %s\n", index, ok ? "ok" : "WRONG ANSWER");
    failures += !ok;
  }
  const bool read_back = server.read_record(record_index) ==
                         std::vector<uint16_t>(db.begin() + record_index * n,
                                               db.begin() + (record_index + 1) * n);
  std::printf("  read_record returns the changed record: %s\n", read_back ? "yes" : "NO");
  failures += !read_back;
  std::printf("test_updates: %s\n", failures ? "FAILED" : "passed");
  return failures;
}
