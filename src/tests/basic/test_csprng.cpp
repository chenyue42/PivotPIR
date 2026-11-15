#include "csprng.h"
#include "tests.h"
#include <algorithm>
#include <vector>

// ============================================================================
// Sanity checks for Csprng, the project's seeded cryptographic random number
// generator.
//
// Two properties are load-bearing for the protocol:
//   1. Determinism: the same (seed, label) pair must reproduce the identical
//      output stream. The client and the server both derive the random mask
//      half of certain ciphertexts from a public seed they share, so they
//      must expand that seed to exactly the same values.
//   2. Separation: a different seed, or the same seed with a different label
//      (the label is a second input that keeps independent uses of one seed
//      from colliding), must give an unrelated stream; and two generators
//      seeded from the operating system must differ from each other.
//
// A failure means seed-derived values would disagree between client and
// server, or randomness that must be independent would repeat.
// ============================================================================
void PirTest::test_csprng() {
  print_func_name(__FUNCTION__);
  // Draw k values from a fresh generator (taken by rvalue reference: Csprng
  // owns an OpenSSL context and is move-only).
  auto draw = [](rng::Csprng &&g, size_t k) {
    std::vector<uint64_t> v(k);
    for (auto &x : v) x = g();
    return v;
  };

  const auto a = draw(rng::Csprng(12345), 64);
  const auto a2 = draw(rng::Csprng(12345), 64);       // same seed, same label
  const auto b = draw(rng::Csprng(12346), 64);        // different seed
  const auto c = draw(rng::Csprng(12345, 1), 64);     // same seed, label 1
  const auto os1 = draw(rng::Csprng::from_os(), 64);
  const auto os2 = draw(rng::Csprng::from_os(), 64);

  run_case("Csprng deterministic + domain-separated", [&] {
    CHECK(a == a2, "same (seed,label) must give the same stream");
    CHECK(a != b, "different seeds must give different streams");
    CHECK(a != c, "different labels must give different streams");
    CHECK(os1 != os2, "OS-seeded streams must differ between constructions");
  });

  run_case("Csprng deterministic across the refill boundary", [&] {
    // The internal keystream buffer holds 512 64-bit words; drawing more than
    // that forces at least one refill, so this checks that reproducibility
    // holds across buffer refills too.
    const auto long1 = draw(rng::Csprng(777), 600);
    const auto long2 = draw(rng::Csprng(777), 600);
    CHECK(long1 == long2, "same seed must reproduce the stream across a refill");
    // The prefix must match a shorter draw of the same seed.
    const auto short1 = draw(rng::Csprng(777), 64);
    CHECK(std::equal(short1.begin(), short1.end(), long1.begin()),
          "a shorter draw must be a prefix of a longer draw with the same seed");
  });
}
