#include "compress_expand.h"
#include "rgsw.h"
#include "rlwe.h"
#include "tests.h"

// ============================================================================
// Derived fold selectors versus fresh ones, across a gadget grid.
//
// The fold is a binary tree of CMux steps over 32 encrypted blocks; each
// level needs one selection bit in RGSW form (a "selector"). Selectors can
// reach the server two ways:
//
//   * fresh (reference): the client encrypts one RGSW ciphertext per level
//     and sends them all -- simple, and a large request;
//   * derived: the client sends one compressed query; the server expands it
//     through the automorphism tree into RLWE ciphertexts and converts each
//     level's group of them into RGSW using a conversion key (an encryption
//     of the negated secret key). Only this path is cheap enough to ship.
//
// The derived path has three gadgets to tune: the expansion keys (lKS, bKS),
// the conversion key (ell_conv, B_conv), and for each a base value b = 0 selects
// the exact decomposition while b > 0 selects the approximate one that
// drops low bits. The test runs the SAME fold with derived selectors at
// each grid point and prints, per row: the request size in KB, a direct
// probe of the expansion noise (see below), and the noise-budget staircase
// down the fold levels. The fresh-selector run at the end is the reference
// row. Two rows use a single expansion generator, showing the smallest-key
// option where deeper tree levels pay longer chains of generator
// substitutions.
//
// Noise probe: the queried index has a fold level whose selection bit is 0.
// The expanded ciphertext at that level encrypts 0, so its measured budget
// reads the expansion noise directly, before conversion touches it.
//
// Every grid point is a known-working operating point, so every row must
// decrypt the full block. A FAILURE means expansion, conversion, or the
// fold broke at a setting the pipeline is allowed to use.
// ============================================================================
void PirTest::test_selector_compare() {
  print_func_name(__FUNCTION__);
  PirParams pir_params;
  const size_t   n     = params::degree;
  const uint64_t q     = pir_params.get_q();
  const uint64_t p     = pir_params.get_plain_mod();
  const double   sigma = pir_params.get_noise_std_dev();
  rng::Csprng rng(7);
  rng::Csprng sk_rng = rng::Csprng::from_os();
  const RlweSk client_sk = gen_secret_key(params::degree, pir_params.get_q(), sk_rng);
  const RlweSk &sk = client_sk;
  // Target 21 = binary 10101, so some fold levels have selection bit 0
  // (needed for the zero-slot noise probe).
  const size_t n_blocks = 32, levels = 5, target = 21;

  // Fold inputs: block j encrypts the polynomial with coefficients
  // (j*11 + 3 + k) % p. The constants 11 and 3 are arbitrary; they only
  // make every block's polynomial distinct from every other block's.
  std::vector<std::vector<uint64_t>> msgs(n_blocks, std::vector<uint64_t>(n, 0));
  for (size_t j = 0; j < n_blocks; j++)
    for (size_t k = 0; k < n; k++) msgs[j][k] = (j * 11 + 3 + k) % p;
  auto make_cts = [&] {
    std::vector<RlweCt> cts(n_blocks);
    for (size_t j = 0; j < n_blocks; j++)
      encrypt_message(msgs[j], sk, n, q, p, sigma, rng, cts[j]);
    return cts;
  };
  std::vector<uint64_t> bits(levels);
  for (size_t i = 0; i < levels; i++)
    bits[i] = (target >> (levels - 1 - i)) & 1;

  // Remaining decryption headroom (in bits) of a ciphertext.
  auto block_budget = [&](const RlweCt &ct) {
    RlwePt pt;
    return decrypt_and_budget(ct, sk, n, q, p, pt);
  };
  const size_t ell_fold = pir_params.get_ell_fold();
  Gadget fold_g(pir_params, ell_fold, pir_params.get_log_B_fold(), pir_params.get_fold_approx());
  // Run the whole CMux fold with the given selectors; record the per-level
  // budget staircase and how many coefficients of the surviving block match
  // the target block's message.
  auto run_fold = [&](std::vector<RlweCt> cts, std::vector<RgswCt> &sels,
                      std::string &stair, size_t &match) {
    cts[0] = cmux_fold(fold_g, sels, cts, [&](size_t lvl, const RlweCt &ct) {
      stair += " ->L" + std::to_string(lvl + 1) + ":" + std::to_string(block_budget(ct));
    });
    RlwePt pt;
    decrypt_and_budget(cts[0], sk, n, q, p, pt);
    match = 0;
    for (size_t k = 0; k < n; k++)
      if (pt.data[k] == msgs[target][k]) match++;
  };

  // The conversion key encrypts the negated secret key; build -s in
  // coefficient form as its message. This mirrors what
  // gen_conv_key does internally; that API fixes the gadget
  // to the config's (ell_conv, B_conv), while this test sweeps the gadget, so the
  // message is built here and passed to encrypt_rlev per grid point.
  std::vector<uint64_t> neg_s(sk.data.begin(), sk.data.begin() + n);
  poly::ntt_inv(neg_s.data(), n, q);
  for (size_t i = 0; i < n; i++) neg_s[i] = neg_s[i] ? q - neg_s[i] : 0;

  // Expansion generator set: the two generators the packing step already
  // ships (5 and 2n-1), plus the deepest expansion level's automorphism
  // index.
  const size_t height = pir_params.get_expan_height();
  std::vector<uint32_t> gens = {5, static_cast<uint32_t>(2 * n - 1)};
  gens.push_back(bvks::expansion_generator(n, height));
  const std::vector<RlweCt> sel_roots =
      compress_selectors(pir_params, sk, bits, rng);

  // Which fold level has bit 0? Its slots encrypt 0, so an expanded slot there
  // is a PURE-NOISE ciphertext: its budget reads the expansion noise directly.
  size_t zero_lvl = SIZE_MAX;
  for (size_t i = 0; i < levels; i++)
    if (bits[i] == 0) { zero_lvl = i; break; }

  // Gadget grid: (lk, bk) for the expansion keys, (lr, br) for the
  // conversion key; b = 0 exact, b > 0 approximate. Key-size rows assume the
  // 3-generator expansion set unless one_gen_only is set.
  struct Pt { size_t lk, bk, lr, br; bool one_gen_only; };
  const std::vector<Pt> grid = {
      {4, 0, 4, 0, false},    // the config default (exact; base = ceil(q_bits/ell))
      {7, 8, 8, 0, false},    // a wider key-switch gadget (ell = 8, B = 2^8)
      {5, 10, 5, 10, false},  // approx, mid
      {4, 12, 4, 12, false},  // approx, small
      {3, 16, 3, 16, false},  // approx, minimal keys
      {3, 14, 3, 14, false},  // approx, minimal keys, lower base
      // ONE expansion generator alone reaches every tree target; the chain
      // for the level-r target takes 2^(height-1-r) steps, so deep levels
      // trade key size for chain length.
      {4, 12, 4, 12, true},
      {3, 14, 3, 14, true},
  };
  BENCH_PRINT("derived-selector gadget sweep (3 expansion gens; slot budget = "
              "pre-conversion expansion noise at a zero bit):");
  // One freshly encrypted block gives the starting budget of the staircase.
  RlweCt start_probe;
  encrypt_message(msgs[0], sk, n, q, p, sigma, rng, start_probe);
  BENCH_PRINT("  lKS bKS lconv bconv gens | exp+conv+query KB | slot-b | fold staircase (start "
              << block_budget(start_probe) << ")");
  for (const auto &g : grid) {
    const std::vector<uint32_t> use_gens =
        g.one_gen_only ? std::vector<uint32_t>{gens.back()} : gens;
    bvks::KeySwitchKeySet exp_keys =
        bvks::gen_ksk_with_chain(pir_params, sk, use_gens,
                      [&] {  // the automorphism index of each tree level
                        std::vector<uint32_t> t(height);
                        for (size_t r = 0; r < height; r++)
                          t[r] = static_cast<uint32_t>((n >> r) + 1);
                        return t;
                      }(),
                      seeds::expansion_key_mask, rng, g.lk, g.bk);
    const bool r_approx = params::is_approx(g.lr, g.br);
    Gadget conv_eval(pir_params, g.lr, params::resolve_base(g.lr, g.br),
                     r_approx);
    // slot=1 puts the message on the a-half gadget position, the form
    // rlwe_to_rgsw expects (RLev(s^2) via -s; see gen_conv_key). The two
    // rng arguments are the mask stream and the noise stream; the test uses
    // one generator for both.
    RlevCt conv_key = encrypt_rlev(conv_eval, neg_s, sk, /*slot=*/1, rng, rng);

    std::vector<RlweCt> roots = sel_roots;  // fresh copy per gadget variant
    std::vector<RlweCt> slots = expand_query_tree(roots, exp_keys, pir_params, height, levels * ell_fold);
    int slot_b = -1;
    if (zero_lvl != SIZE_MAX) slot_b = block_budget(slots[zero_lvl * ell_fold]);
    std::vector<RgswCt> sels(levels);
    for (size_t i = 0; i < levels; i++) {
      std::vector<RlweCt> rws(std::make_move_iterator(slots.begin() + i * ell_fold),
                              std::make_move_iterator(slots.begin() + (i + 1) * ell_fold));
      rlwe_to_rgsw(conv_eval, std::move(rws), conv_key, sels[i]);
    }
    // Request size: expansion keys + conversion key + the compressed query,
    // counting only the data halves (the mask halves are seed-derived).
    const size_t kb =
        (use_gens.size() * g.lk * n * 8 + g.lr * n * 8 +
         sel_roots.size() * n * 8) / 1024;
    std::string staircase;
    size_t match = 0;
    run_fold(make_cts(), sels, staircase, match);
    char line[280];
    std::snprintf(line, sizeof(line),
                  "  %3zu %3zu %4zu %4zu %zug | %11zu KB | %6d |%s  %s",
                  g.lk, g.bk, g.lr, g.br, use_gens.size(), kb, slot_b,
                  staircase.c_str(), match == n ? "ok" : "MISMATCH");
    BENCH_PRINT(line);
    // Every grid point here is a known-working operating point, so a
    // mismatch is a bug.
    CHECK(match == n, "derived-selector fold mismatch at (lk,bk,lr,br)=(" +
                          std::to_string(g.lk) + "," + std::to_string(g.bk) + "," +
                          std::to_string(g.lr) + "," + std::to_string(g.br) + ")");
  }

  // A shared key set (the CDKS pack pair at the pack gadget ell=2/B=2^19 also
  // driving the expansion) was measured and is NOT viable: expansion noise per
  // chain step scales with the base, and B=2^19 leaves 12-bit slots where the
  // conversion and fold need about 16; the expansion's base need (<= 2^14)
  // would in turn destroy the pack budget through the approximate-
  // decomposition drop term. The two gadget optima are ~4 bits apart, so the
  // pack pair and the expansion key stay separate key material.

  // ---- fresh reference: one client-encrypted RGSW selector per level ----
  std::vector<RgswCt> sels_fresh(levels);
  for (size_t i = 0; i < levels; i++) {
    std::vector<uint64_t> sel(n, 0);
    sel[0] = bits[i];
    sels_fresh[i] = encrypt_rgsw(fold_g, sel, sk, rng);
  }
  // Size counts data halves only; the mask halves are seed-derived. Each of
  // the `levels` RGSW ciphertexts has 2 * ell_fold rows (ell_fold rows per gadget
  // column), each row one degree-n data polynomial of 8-byte words.
  const size_t fresh_kb = levels * 2 * ell_fold * n * 8 / 1024;

  std::string staircase_fresh;
  size_t match_f = 0;
  run_fold(make_cts(), sels_fresh, staircase_fresh, match_f);
  BENCH_PRINT("  fresh reference (" << levels << " RGSWs, " << fresh_kb
              << " KB):" << staircase_fresh << "  match " << match_f << "/" << n);
  CHECK(match_f == n, "fresh selector fold failed");
}
