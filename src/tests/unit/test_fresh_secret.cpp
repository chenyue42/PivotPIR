#include "arith.h"
#include "compress_expand.h"
#include "tests.h"
#include <algorithm>

// ============================================================================
// Unit test: a fresh secret key per query is what hides repeated queries.
//
// In the double-stateless setting, every query ciphertext's random mask half
// (the "a" half) is derived from a public seed both sides share, so two
// queries for the same index have IDENTICAL masks. Only the data halves
// ("b" halves), b = a*s + e + encoded query, are transmitted. The test
// compares the transmitted b halves of two queries for the SAME index:
//
//   - Two independent clients (two fresh secrets s1, s2): the difference of
//     the b halves contains a*(s1 - s2), a full-width pseudorandom value, so
//     the queries look unrelated. The test requires the largest centered
//     coefficient difference to exceed q/8.
//   - One client reusing its secret: a*s cancels in the difference, leaving
//     only the small fresh noise. The server could then see that the two
//     queries ask for the same entry. The test requires the difference to
//     stay at fresh-noise scale, demonstrating the leak.
//
// A failure on the first check means query privacy is broken (equal queries
// would be linkable even with fresh secrets); a failure on the second means
// the reuse leak did not appear, i.e. the difference held more than fresh
// noise.
// ============================================================================
void PirTest::test_fresh_secret() {
  print_func_name(__FUNCTION__);
  PirParams pir_params;
  const size_t n = params::degree;
  const uint64_t q = pir_params.get_q();  // the ciphertext modulus
  // One fixed selector query: the fold bits of one target block.
  const std::vector<uint64_t> bits = {1, 0, 1, 1, 0};

  // Largest centered coefficient difference |b1 - b2| over the first n
  // coefficients of the data half of every query ciphertext.
  auto max_body_gap = [&](const std::vector<RlweCt> &q1,
                          const std::vector<RlweCt> &q2) {
    int64_t worst = 0;
    for (size_t r = 0; r < q1.size(); ++r)
      for (size_t j = 0; j < n; ++j) {
        const uint64_t d = (q1[r].b[j] + q - q2[r].b[j]) % q;
        worst = std::max<int64_t>(worst, std::llabs(arith::center(d, q)));
      }
    return worst;
  };
  rng::Csprng rng(pick_seed(0));
  auto query = [&](const RlweSk &sk) { return compress_selectors(pir_params, sk, bits, rng); };
  auto fresh_secret = [&] {
    rng::Csprng os = rng::Csprng::from_os();
    return gen_secret_key(params::degree, q, os);
  };

  // Two independent clients = two fresh secrets, same query.
  const RlweSk c1 = fresh_secret(), c2 = fresh_secret();
  const int64_t fresh_gap = max_body_gap(query(c1), query(c2));

  // One client, two equal queries = the accidental-reuse case.
  const RlweSk c3 = fresh_secret();
  const int64_t reuse_gap = max_body_gap(query(c3), query(c3));

  // Ceiling for the reuse case: the difference of two encryptions under the
  // same secret holds only the two fresh noise terms (plus compression
  // noise), many orders of magnitude below q. 2^20 is generous for that
  // noise scale while staying far below the q/8 bar a mask-sized term
  // would clear.
  const int64_t reuse_ceiling = int64_t{1} << 20;

  BENCH_PRINT("fresh secrets: max |b1-b2| = " << fresh_gap
              << "   (q/8 = " << (q >> 3) << ")");
  BENCH_PRINT("reused secret: max |b1-b2| = " << reuse_gap
              << "   (fresh noise only)");

  run_case("fresh secret hides equal queries; reuse exposes them", [&] {
    CHECK(fresh_gap > static_cast<int64_t>(q >> 3),
          "fresh-secret query halves are not separated (a*(s1-s2) too small)");
    CHECK(reuse_gap < reuse_ceiling,
          "reused-secret halves differ by more than fresh noise");
  });
}
