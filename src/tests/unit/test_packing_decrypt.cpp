#include "lwe.h"
#include "packing_pivotpack.h"
#include "packing_inspiring.h"
#include "rlwe.h"
#include "tests.h"
#include <cmath>
#include <string>
#include <vector>

// ============================================================================
// Packing correctness by decryption.
//
// For every packing the paper's packing table compares, pack gamma fresh LWE
// encryptions of random messages into one RLWE ciphertext, decrypt it, and
// check that every slot holds its message. The seed is random on every run and
// printed, so a failure can be rerun with --seed.
//
//   PivotPack {5, 1647}, ell = 1, B = 2^29, halving   (the PivotPIR default)
//   PivotPack {5, 1647}, ell = 2, B = 2^19, halving
//   CDKS, one key per tree level, ell = 2, B = 2^19, no halving
//   InspiRING, ell = 2, B = 2^19
//
// PivotPack and CDKS run the flat form (offline tables, per-query preparation,
// online pass), which is the code path the PIR server uses.
// ============================================================================
void PirTest::test_packing_decrypt() {
  print_func_name(__FUNCTION__);

  PirParams pir_params;
  const size_t n = params::degree;
  const uint64_t q = pir_params.get_q();
  const uint64_t p = pir_params.get_plain_mod();
  const double sigma = pir_params.get_noise_std_dev();
  rng::Csprng rng(pick_seed(0));
  const RlweSk sk = gen_secret_key(n, q, rng);
  const LweSk s = lwe_key_from_sk(sk, n, q);

  struct Config {
    std::string name;
    bool inspiring;              // InspiRING; otherwise the CDKS tree (PivotPack or CDKS)
    std::vector<uint32_t> gens;  // tree generators; empty = one key per level
    size_t ell, log_B;
    bool halving;
  };
  const std::vector<Config> configs = {
      {"PivotPack {5,1647} ell=1 +halving", false, {5u, 1647u}, 1, 29, true},
      {"PivotPack {5,1647} ell=2 +halving", false, {5u, 1647u}, 2, 19, true},
      {"CDKS per-level keys ell=2", false, {}, 2, 19, false},
      {"InspiRING ell=2", true, {}, 2, 19, false},
  };

  for (size_t gamma : {n, n / 2}) {
    // Fresh LWE encryptions of random messages, split into the mask part (the
    // trivial RLWE embedding's a) and the body b, as the server holds them.
    std::vector<uint64_t> msg(gamma), b(gamma);
    std::vector<std::vector<uint64_t>> a(gamma);
    for (size_t j = 0; j < gamma; ++j) {
      msg[j] = rng() % p;
      LweCt lwe;
      lwe_encrypt(msg[j], s, n, q, p, sigma, rng, lwe);
      a[j] = std::move(lwe_to_trivial_rlwe(lwe, n, q).a);
      b[j] = lwe.b % q;
    }

    for (const Config &c : configs) {
      run_case(c.name + ", gamma=" + std::to_string(gamma), [&] {
        RlweCt packed;
        size_t stride = 1;  // packed slot j sits at coefficient j * stride
        if (c.inspiring) {
          const InspiringKeys keys = gen_inspiring_keys(pir_params, sk, gamma, c.ell, c.log_B);
          const InspiringTables off = inspiring_offline(a, keys, pir_params);
          packed = inspiring_online(b, off, keys, pir_params);
        } else {
          const bvks::KeySwitchKeySet keys =
              c.gens.empty() ? gen_pivotpack_keys(pir_params, sk, rng, c.ell, c.log_B)
                             : gen_pivotpack_keys(pir_params, sk, c.gens, rng, c.ell, c.log_B);
          const PivotPackTables off = pivotpack_offline(a, keys, gamma, pir_params, c.halving);
          PivotPackQueryBuffer buf;
          packed = pivotpack_online(b, off, keys, buf, pir_params);
          stride = n / gamma;
        }
        RlwePt pt;
        uint64_t norm = 0;
        decrypt_and_budget(packed, sk, n, q, p, pt, &norm, gamma, stride);
        size_t wrong = 0;
        for (size_t j = 0; j < gamma; ++j) wrong += (pt.data[j * stride] != msg[j]);
        BENCH_PRINT("    noise norm 2^" << std::log2(static_cast<double>(norm))
                    << ", " << gamma - wrong << "/" << gamma << " slots correct");
        CHECK(wrong == 0, std::to_string(wrong) + " slots decrypt wrong");
      });
    }
  }

  // The online pass never builds the rotated key rows tau_w(k_b): row r reads
  // 8 residues of the query's key table at off.yoff[c][r] + t. Those reads,
  // laid out as planes, must equal the 64-bit rotated rows reduced mod q1 and
  // mod q2 and stored in log order, word for word.
  run_case("PivotPack key-table reads == reduced 64-bit rotated key rows", [&] {
    const size_t gamma = n;
    std::vector<std::vector<uint64_t>> a(gamma, std::vector<uint64_t>(n));
    for (auto &row : a)
      for (auto &x : row) x = rng() % q;
    for (const size_t ell : {size_t{1}, size_t{2}}) {
      const bvks::KeySwitchKeySet keys = gen_pivotpack_keys(
          pir_params, sk, std::vector<uint32_t>{5u, 1647u}, rng, ell, ell == 1 ? 29 : 19);
      const PivotPackTables off = pivotpack_offline(a, keys, gamma, pir_params, true);
      PivotPackQueryBuffer table;
      pivotpack_prepare_query(off, keys, table, pir_params);
      // Reference: rotate every tag's key rows in 64 bits, then reduce.
      const auto &crt = pir_params.get_composite_rns();
      const size_t R = off.tags.size() * ell;
      std::vector<uint64_t> wide(R * n);
      for (size_t tg = 0; tg < off.tags.size(); ++tg) {
        const bvks::KeySwitchKey &key = keys.get(off.tags[tg].key_alpha);
        for (size_t i = 0; i < ell; ++i)
          poly::automorphism_ntt(key.b_part(i), n, off.tags[tg].w,
                                  wide.data() + (tg * ell + i) * n);
      }
      std::vector<uint32_t> ref[2];
      scatter_limbs(ref, wide.data(), R, 0, R, crt, poly::ntt_log_order(n).slot_at.data());
      size_t wrong = 0;
      for (size_t k = 0; k < 2; ++k)
        for (size_t j8 = 0; j8 < n / 8; ++j8)
          for (size_t r = 0; r < R; ++r)
            for (size_t u = 0; u < 8; ++u)
              wrong += table.kbx[k][off.yoff[j8 / (n / 16)][r] + (j8 % (n / 16)) * 8 + u] !=
                       ref[k][j8 * R * 8 + r * 8 + u];
      CHECK(wrong == 0, std::to_string(wrong) + " key-table reads differ at ell = " +
                            std::to_string(ell));
    }
  });
}
