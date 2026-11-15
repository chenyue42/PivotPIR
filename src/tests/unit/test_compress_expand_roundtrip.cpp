#include "arith.h"
#include "bv_keyswitch.h"
#include "compress_expand.h"
#include "rlwe.h"
#include "tests.h"
#include <limits>
#include <sstream>

// ============================================================================
// Unit test: query compression / expansion round trip.
//
// The client packs 2^height known constants into ciphertexts (compression);
// the server recovers one ciphertext per constant by walking a binary tree
// of Galois automorphisms and key switches (expansion). This is how a whole
// PIR query travels inside a few ciphertexts. The test packs 512 constants,
// expands them back, decrypts every leaf, and requires each recovered
// constant to equal what was packed. A failure means the expansion delivers
// wrong query values to the server, so the server would select wrong data.
//
// A ciphertext has two halves: the "a" half is the random mask, derived from
// a public seed both sides share, and the "b" half carries the data. The
// expansion therefore splits into two passes: the pass over the a halves
// depends only on the seed, so the server runs it once per database and
// caches the result; the pass over the b halves is the only per-query work.
// The test times both passes separately.
//
// The sweep over G = 1..height varies how many base automorphism keys the
// client ships. Each tree level needs its own automorphism; an automorphism
// with no key of its own is reached by chaining the available ones, which
// costs extra key switches. More keys mean shorter chains and a larger
// request. Correctness must hold at every G; the printed chain lengths and
// timings show the trade-off.
// ============================================================================
void PirTest::test_compress_expand_roundtrip() {
  print_func_name(__FUNCTION__);
  PirParams pir_params;
  constexpr size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const uint64_t p = pir_params.get_plain_mod();
  const uint64_t delta = q / p;
  rng::Csprng rng(4242);                          // any fixed seed: deterministic test
  const RlweSk sk = gen_secret_key(n, q, rng);    // NTT form under q

  const size_t height = 9;  // fixed 9-level tree, independent of the config height
  const size_t num_leaves = size_t{1} << height;  // pack all 2^height leaves

  // Known messages, one per leaf. The message (j*7+3) % p varies with the
  // leaf index j, so neighboring leaves carry different values and a
  // misrouted leaf is visible. Every decrypted leaf is compared against this
  // vector directly.
  std::vector<uint64_t> consts(num_leaves);
  for (size_t j = 0; j < num_leaves; ++j)
    consts[j] = (j * 7 + 3) % p;

  // The compressed form carries the messages scaled by delta = q/p, so each
  // expanded leaf is a valid BFV encryption of its message.
  std::vector<uint64_t> scaled(num_leaves);
  for (size_t j = 0; j < num_leaves; ++j)
    scaled[j] = arith::mulmod(delta, consts[j], q);

  // Compress at the full tree depth: all leaves hang under one root, so a
  // single ciphertext comes back. Any fixed seed works for the mask rng;
  // both sides just need the same one.
  rng::Csprng a_rng(seeds::selector_mask);
  std::vector<RlweCt> packed =
      compress_constants(pir_params, sk, scaled, height, a_rng, rng);

  BENCH_PRINT("compress-expand round trip: height=" << height << ", " << num_leaves
              << " leaves; generator sweep G=1.." << height);

  for (size_t G = 1; G <= height; ++G) {
    // Ship keys for the automorphisms of the G deepest tree levels:
    // x -> x^((n >> r) + 1) for r = height-1 down to height-G. The deepest
    // one alone can reach every level by chaining; each extra key shortens
    // the chains of the levels above it.
    std::vector<uint32_t> gens;
    for (size_t g = 0; g < G; ++g)
      gens.push_back(static_cast<uint32_t>((n >> (height - 1 - g)) + 1));
    bvks::KeySwitchKeySet keys = bvks::gen_expand_keys(pir_params, sk, gens, height, rng);

    // Chain lengths, reported to show the compute cost of shipping few keys:
    // chain_len[r] = key switches needed to realize the automorphism of tree
    // level r from the shipped keys, and the weighted total
    // tot_rot = sum_r chain_len[r] * 2^r, because level r runs on 2^r nodes.
    std::vector<size_t> chain_len(height);
    size_t tot_rot = 0;
    for (size_t r = 0; r < height; ++r) {
      chain_len[r] = keys.chain_for(keys.level_targets[r]).size();
      tot_rot += chain_len[r] << r;
    }

    // Pass over the a halves: seed-derived only, built once per database and
    // cached.
    STOPWATCH(a0);
    ExpandASideCache cache = expand_a_side(packed, keys, pir_params, height, num_leaves);
    const double a_ms = ELAPSED_MS(a0);

    // Pass over the b halves: the only per-query work; take the best of
    // reps = 3 runs to smooth scheduling jitter.
    const size_t reps = 3;
    double b_ms = std::numeric_limits<double>::max();
    std::vector<RlweCt> leaves;
    for (size_t r = 0; r < reps; ++r) {
      STOPWATCH(b0);
      std::vector<RlweCt> out = expand_b_side(packed, cache, keys, pir_params);
      b_ms = std::min(b_ms, ELAPSED_MS(b0));
      if (r == 0) leaves = std::move(out);
    }

    // Decrypt each leaf and compare its constant term to the packed message.
    size_t wrong = 0;
    RlwePt pt;
    for (size_t j = 0; j < num_leaves; ++j) {
      decrypt_and_budget(leaves[j], sk, n, q, p, pt);
      if (pt.data[0] != consts[j]) ++wrong;
    }

    std::ostringstream gs, us;
    for (size_t i = 0; i < gens.size(); ++i) gs << (i ? "," : "") << gens[i];
    for (size_t r = 0; r < height; ++r) us << (r ? "," : "") << chain_len[r];
    BENCH_PRINT("  G=" << G << " gens={" << gs.str() << "} tot_rot=" << tot_rot
                << " chain_len=[" << us.str() << "]  |  a-side(cached) " << a_ms
                << " ms   b-side " << b_ms << " ms (best of " << reps << ")  |  "
                << (num_leaves - wrong) << "/" << num_leaves << " recovered");
    run_case("expansion recovers every packed constant (G=" + std::to_string(G) + ")", [&] {
      CHECK(wrong == 0, std::to_string(wrong) +
            " leaf/leaves decrypted to the wrong packed constant at G=" +
            std::to_string(G));
    });
  }

  // One-shot path: the same compressed roots through expand_query_tree (the
  // per-node interleave of the a/b passes), checked by the same round trip.
  run_case("one-shot expand_query_tree recovers every packed constant", [&] {
    std::vector<uint32_t> gens{bvks::expansion_generator(n, height)};
    bvks::KeySwitchKeySet keys =
        bvks::gen_expand_keys(pir_params, sk, gens, height, rng);
    std::vector<RlweCt> leaves =
        expand_query_tree(packed, keys, pir_params, height, num_leaves);
    size_t wrong = 0;
    RlwePt pt;
    for (size_t j = 0; j < num_leaves; ++j) {
      decrypt_and_budget(leaves[j], sk, n, q, p, pt);
      if (pt.data[0] != consts[j]) ++wrong;
    }
    CHECK(wrong == 0, std::to_string(wrong) +
          " leaf/leaves decrypted to the wrong packed constant (one-shot path)");
  });
}
