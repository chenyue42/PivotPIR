// The first dimension: the client's query vector, the server's hint D*A over
// the ring-structured matrix A, the squished database and the online scan.
// See first_dim.h.
#include "first_dim.h"
#include "arith.h"
#include "poly.h"
#include "hexl/hexl.hpp"
#include <algorithm>
#include <cstring>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

// out1[r]/out2[r] = <d_r, blo>, <d_r, bhi> (raw u64 sums, no reduction).
// Squished-row dot, 12-bit lanes (Basis=12/Squishing=5), FOUR ROWS PER CALL:
// dw[r] has W u64 words, word k = e[k] | e[W+k]<<12 | ... | e[4W+k]<<48 (each
// e < 2^12). The b operands are u32 arrays of length 5W (RNS limb residues),
// loaded once per tile and REUSED across the 4 rows: without the tiling, the
// per-row b re-reads dominate the memory traffic (the b bytes far exceed the
// 12-bit DB stream itself) and the scan cannot reach memory bandwidth.
// Plain u64 accumulation, zero reductions: a row adds M products below 2^42
// (a 12-bit entry times a 30-bit residue), so the total stays below 2^64 for
// M <= 2^22, which PivotPirShape::check enforces. The caller composes.
// W % 8 == 0, rows % 4 == 0.
void dot_squished_x4(const uint64_t *const dw[4], size_t W,
                       const uint32_t *blo, const uint32_t *bhi,
                       uint64_t out1[4], uint64_t out2[4]) {
#ifdef __AVX512F__
    // One accumulator pair per row (parts collapsed into it -- the final value
    // is a scalar sum, so per-part chains are unnecessary once 4 rows provide
    // the instruction-level parallelism). b tiles are widened u32->u64 once
    // and reused by all 4 rows.
    const __m512i mask12 = _mm512_set1_epi64(0xFFF);
    __m512i acc1[4], acc2[4];
    for (int r = 0; r < 4; r++) {
        acc1[r] = _mm512_setzero_si512();
        acc2[r] = _mm512_setzero_si512();
    }
    for (size_t k = 0; k < W; k += 8) {
        __m512i w[4];
        for (int r = 0; r < 4; r++) {
            _mm_prefetch(reinterpret_cast<const char *>(dw[r] + k + 64), _MM_HINT_T0);
            w[r] = _mm512_loadu_si512(dw[r] + k);
        }
        for (int part = 0; part < 5; part++) {
            const size_t off = part * W + k;
            const __m512i bl = _mm512_cvtepu32_epi64(_mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(blo + off)));
            const __m512i bh = _mm512_cvtepu32_epi64(_mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(bhi + off)));
            for (int r = 0; r < 4; r++) {
                // extraction: part 0 needs no shift; part 4 no mask (top 4 word
                // bits are zero by construction of squish_db)
                const __m512i d =
                    part == 0 ? _mm512_and_epi64(w[r], mask12)
                    : part == 4
                        ? _mm512_srli_epi64(w[r], 48)
                        : _mm512_and_epi64(_mm512_srli_epi64(w[r], 12 * part),
                                           mask12);
#ifdef __AVX512IFMA__
                // fused 52-bit multiply-add: product d*b < 2^44 < 2^52, exact
                acc1[r] = _mm512_madd52lo_epu64(acc1[r], d, bl);
                acc2[r] = _mm512_madd52lo_epu64(acc2[r], d, bh);
#else
                acc1[r] = _mm512_add_epi64(acc1[r], _mm512_mul_epu32(d, bl));
                acc2[r] = _mm512_add_epi64(acc2[r], _mm512_mul_epu32(d, bh));
#endif
            }
        }
    }
    for (int r = 0; r < 4; r++) {
        out1[r] = _mm512_reduce_add_epi64(acc1[r]);
        out2[r] = _mm512_reduce_add_epi64(acc2[r]);
    }
#elif defined(__AVX2__)
    // AVX2 port of the kernel above: 4 lanes, 32x32->64 products (d < 2^12,
    // limbs < 2^30). The scalar loop below is 2.5x slower on an AVX2 core.
    const __m256i mask12 = _mm256_set1_epi64x(0xFFF);
    __m256i acc1[4], acc2[4];
    for (int r = 0; r < 4; r++) {
        acc1[r] = _mm256_setzero_si256();
        acc2[r] = _mm256_setzero_si256();
    }
    size_t k = 0;
    for (; k + 4 <= W; k += 4) {
        __m256i w[4];
        for (int r = 0; r < 4; r++)
            w[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dw[r] + k));
        for (int part = 0; part < 5; part++) {
            const size_t off = part * W + k;
            const __m256i bl = _mm256_cvtepu32_epi64(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(blo + off)));
            const __m256i bh = _mm256_cvtepu32_epi64(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(bhi + off)));
            for (int r = 0; r < 4; r++) {
                const __m256i d =
                    part == 0 ? _mm256_and_si256(w[r], mask12)
                    : part == 4
                        ? _mm256_srli_epi64(w[r], 48)
                        : _mm256_and_si256(_mm256_srli_epi64(w[r], 12 * part),
                                           mask12);
                acc1[r] = _mm256_add_epi64(acc1[r], _mm256_mul_epu32(d, bl));
                acc2[r] = _mm256_add_epi64(acc2[r], _mm256_mul_epu32(d, bh));
            }
        }
    }
    for (int r = 0; r < 4; r++) {
        alignas(32) uint64_t t1[4], t2[4];
        _mm256_store_si256(reinterpret_cast<__m256i *>(t1), acc1[r]);
        _mm256_store_si256(reinterpret_cast<__m256i *>(t2), acc2[r]);
        uint64_t s1 = t1[0] + t1[1] + t1[2] + t1[3];
        uint64_t s2 = t2[0] + t2[1] + t2[2] + t2[3];
        for (size_t kk = k; kk < W; kk++) {
            const uint64_t w = dw[r][kk];
            for (int part = 0; part < 5; part++) {
                const uint64_t e = (w >> (12 * part)) & 0xFFF;
                s1 += e * blo[part * W + kk];
                s2 += e * bhi[part * W + kk];
            }
        }
        out1[r] = s1;
        out2[r] = s2;
    }
#else
    for (int r = 0; r < 4; r++) {
        uint64_t s1 = 0, s2 = 0;
        for (size_t k = 0; k < W; k++) {
            const uint64_t w = dw[r][k];
            for (int part = 0; part < 5; part++) {
                const uint64_t e = (w >> (12 * part)) & 0xFFF;
                s1 += e * blo[part * W + k];
                s2 += e * bhi[part * W + k];
            }
        }
        out1[r] = s1;
        out2[r] = s2;
    }
#endif
}

}  // namespace

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

std::vector<uint64_t> fst_dim_query(const PirParams &pir_params, size_t M, const LweSk &s,
                                    size_t idx, rng::Csprng &rng) {
    constexpr size_t n = params::degree;
    const uint64_t q = pir_params.get_q();
    const auto &crt = pir_params.get_composite_rns();
    const uint64_t q1 = crt.q1, q2 = crt.q2, q1_inv_mod_q2 = crt.q1_inv_mod_q2;
    const double sigma = pir_params.get_noise_std_dev();
    const uint64_t delta = q / pir_params.get_plain_mod();
    rng::Csprng a_rng(seeds::first_dim_matrix);
    const size_t blocks = (M + n - 1) / n;

    // s in NTT form per prime, once.
    std::vector<uint64_t> s_q1(n), s_q2(n);
    for (size_t i = 0; i < n; i++) {
        s_q1[i] = s[i] % q1;
        s_q2[i] = s[i] % q2;
    }
    poly::ntt_fwd(s_q1.data(), n, q1);
    poly::ntt_fwd(s_q2.data(), n, q2);

    std::vector<uint64_t> b_vec(M);
    std::vector<uint64_t> a_b(n), rev_q1(n), rev_q2(n), tmp(n);
    for (size_t b = 0; b < blocks; b++) {
        sample_uniform_poly(a_b.data(), n, q, a_rng);
        // rev(a)(X) = a(X^{-1}): rev[0] = a[0], rev[k] = -a[n-k]. Then
        // coefficient r of rev(a) * s equals <X^r a, s> for every r at once.
        rev_q1[0] = a_b[0] % q1;
        rev_q2[0] = a_b[0] % q2;
        for (size_t k = 1; k < n; k++) {
            const uint64_t neg = a_b[n - k] ? q - a_b[n - k] : 0;
            rev_q1[k] = neg % q1;
            rev_q2[k] = neg % q2;
        }
        poly::ntt_fwd(rev_q1.data(), n, q1);
        poly::ntt_fwd(rev_q2.data(), n, q2);
        intel::hexl::EltwiseMultMod(rev_q1.data(), rev_q1.data(), s_q1.data(), n, q1, 1);
        intel::hexl::EltwiseMultMod(rev_q2.data(), rev_q2.data(), s_q2.data(), n, q2, 1);
        poly::ntt_inv(rev_q1.data(), n, q1);
        poly::ntt_inv(rev_q2.data(), n, q2);
        const size_t len = std::min(n, M - b * n);
        for (size_t r = 0; r < len; r++)
            tmp[r] = arith::crt_compose(rev_q1[r], rev_q2[r], q1, q2, q1_inv_mod_q2);
        for (size_t r = 0; r < len; r++) {
            uint64_t e = 0;
            sample_gaussian(&e, 1, q, sigma, rng);
            uint64_t v = (b * n + r == idx) ? (delta % q) : 0;
            v = (v + tmp[r]) % q;
            b_vec[b * n + r] = (v + (e % q)) % q;
        }
    }
    return b_vec;
}

// ---------------------------------------------------------------------------
// Server, offline: the hint and its one-entry update
// ---------------------------------------------------------------------------

std::vector<std::vector<uint64_t>> fst_dim_hint(const PirParams &pir_params, const uint16_t *D,
                                                 size_t rows, size_t M) {
    constexpr size_t n = params::degree;
    const uint64_t q = pir_params.get_q();
    const auto &crt = pir_params.get_composite_rns();
    const uint64_t q1 = crt.q1, q2 = crt.q2, q1_inv_mod_q2 = crt.q1_inv_mod_q2;
    const uint64_t plain_offset = pir_params.get_plain_offset();
    rng::Csprng rng(seeds::first_dim_matrix);
    const size_t blocks = (M + n - 1) / n;  // last block may be partial

    // Block ring elements, per-limb NTT (done once).
    std::vector<std::vector<uint64_t>> a_ntt_lo(blocks, std::vector<uint64_t>(n));
    std::vector<std::vector<uint64_t>> a_ntt_hi(blocks, std::vector<uint64_t>(n));
    std::vector<uint64_t> a_b(n);
    for (size_t b = 0; b < blocks; b++) {
        sample_uniform_poly(a_b.data(), n, q, rng);
        for (size_t i = 0; i < n; i++) {
            a_ntt_lo[b][i] = a_b[i] % q1;
            a_ntt_hi[b][i] = a_b[i] % q2;
        }
        poly::ntt_fwd(a_ntt_lo[b].data(), n, q1);
        poly::ntt_fwd(a_ntt_hi[b].data(), n, q2);
    }

    std::vector<std::vector<uint64_t>> hint(rows, std::vector<uint64_t>(n));
    std::vector<uint64_t> d_lo(n), d_hi(n), acc_lo(n), acc_hi(n), tmp(n);
    for (size_t j = 0; j < rows; j++) {
        std::fill(acc_lo.begin(), acc_lo.end(), 0);
        std::fill(acc_hi.begin(), acc_hi.end(), 0);
        for (size_t b = 0; b < blocks; b++) {
            const uint16_t *seg = D + j * M + b * n;
            const size_t len = std::min(n, M - b * n);  // zero-pad partial block
            // Centered entries differ per limb (a negative value is q1 - |v|
            // in one limb and q2 - |v| in the other), so the two are filled
            // separately. With plain_offset = 0 both hold d < p << q1, q2.
            const uint64_t c = plain_offset;
            for (size_t i = 0; i < len; i++) {
                const uint64_t v = seg[i];
                d_lo[i] = (v >= c) ? (v - c) : (q1 - (c - v));
                d_hi[i] = (v >= c) ? (v - c) : (q2 - (c - v));
            }
            std::fill(d_lo.begin() + len, d_lo.end(), 0);
            std::fill(d_hi.begin() + len, d_hi.end(), 0);
            poly::ntt_fwd(d_lo.data(), n, q1);
            poly::ntt_fwd(d_hi.data(), n, q2);
            intel::hexl::EltwiseMultMod(tmp.data(), d_lo.data(), a_ntt_lo[b].data(), n, q1, 1);
            intel::hexl::EltwiseAddMod(acc_lo.data(), acc_lo.data(), tmp.data(), n, q1);
            intel::hexl::EltwiseMultMod(tmp.data(), d_hi.data(), a_ntt_hi[b].data(), n, q2, 1);
            intel::hexl::EltwiseAddMod(acc_hi.data(), acc_hi.data(), tmp.data(), n, q2);
        }
        poly::ntt_inv(acc_lo.data(), n, q1);
        poly::ntt_inv(acc_hi.data(), n, q2);
        for (size_t i = 0; i < n; i++)
            hint[j][i] = arith::crt_compose(acc_lo[i], acc_hi[i], q1, q2, q1_inv_mod_q2);
    }
    return hint;
}


void fst_dim_hint_update_entry(const PirParams &pir_params, uint64_t *hint_row, size_t k,
                               uint64_t delta) {
    constexpr size_t n = params::degree;
    const uint64_t q = pir_params.get_q();
    // H_j += delta * (X^r * a_b): resample the block element from the seed,
    // apply the negacyclic rotation with sign flips, scale by delta. O(n).
    const size_t b = k / n, r = k % n;
    rng::Csprng rng(seeds::first_dim_matrix);
    std::vector<uint64_t> a_b(n);
    for (size_t blk = 0; blk <= b; blk++)
        sample_uniform_poly(a_b.data(), n, q, rng);
    for (size_t i = r; i < n; i++) {
        const uint64_t v = arith::mulmod(delta, a_b[i - r], q);
        hint_row[i] = (hint_row[i] + v) % q;
    }
    for (size_t i = 0; i < r; i++) {  // wrapped part enters negated
        const uint64_t v = arith::mulmod(delta, a_b[n + i - r], q);
        hint_row[i] = (hint_row[i] + q - v) % q;
    }
}

// ---------------------------------------------------------------------------
// Server, online: the squished database and the scan
// ---------------------------------------------------------------------------

std::vector<uint64_t> squish_db(const uint16_t *D, size_t rows, size_t M) {
    const size_t W = squished_width(M);
    std::vector<uint64_t> out(rows * W, 0);
    for (size_t j = 0; j < rows; j++)
        for (size_t k = 0; k < W; k++) {
            uint64_t w = 0;
            for (int part = 0; part < 5; part++) {
                const size_t idx = part * W + k;  // padded indices
                if (idx < M)
                    w |= static_cast<uint64_t>(D[j * M + idx]) << (12 * part);
            }
            out[j * W + k] = w;
        }
    return out;
}

std::vector<uint64_t> fst_dim_scan(const PirParams &pir_params, const uint64_t *Dsq, size_t rows,
                                   size_t M, const std::vector<uint64_t> &b_vec) {
    const auto &crt = pir_params.get_composite_rns();
    const uint64_t q1 = crt.q1, q2 = crt.q2, q1_inv_mod_q2 = crt.q1_inv_mod_q2;
    const uint64_t plain_offset = pir_params.get_plain_offset();
    const size_t W = squished_width(M);
    std::vector<uint32_t> b_lo(5 * W, 0), b_hi(5 * W, 0);
    for (size_t k = 0; k < M; k++) {
        b_lo[k] = static_cast<uint32_t>(b_vec[k] % q1);
        b_hi[k] = static_cast<uint32_t>(b_vec[k] % q2);
    }
    // Centering correction. sum_k (D_k - c) b_k = sum_k D_k b_k - c * sum_k b_k,
    // and the right-hand subtraction is one scalar shared by every row, so the
    // packed unsigned scan below stays exactly as it is.
    uint64_t corr1 = 0, corr2 = 0;
    if (plain_offset != 0) {
        uint64_t s1 = 0, s2 = 0;  // M residues below 2^30: no reduction needed
        for (size_t k = 0; k < M; k++) {
            s1 += b_lo[k];
            s2 += b_hi[k];
        }
        corr1 = static_cast<uint64_t>((static_cast<uint128_t>(plain_offset) * (s1 % q1)) % q1);
        corr2 = static_cast<uint64_t>((static_cast<uint128_t>(plain_offset) * (s2 % q2)) % q2);
    }

    // 4-row tiles: the b arrays are loaded once per tile and reused, so the
    // auxiliary traffic no longer dominates the DB stream. PivotPirServer
    // requires rows % 4 == 0.
    std::vector<uint64_t> b_out(rows);
    for (size_t j = 0; j < rows; j += 4) {
        const uint64_t *dws[4] = {Dsq + j * W, Dsq + (j + 1) * W,
                                  Dsq + (j + 2) * W, Dsq + (j + 3) * W};
        uint64_t s1[4], s2[4];
        dot_squished_x4(dws, W, b_lo.data(), b_hi.data(), s1, s2);
        for (int r = 0; r < 4; r++)
            b_out[j + r] = arith::crt_compose((s1[r] % q1 + q1 - corr1) % q1,
                                              (s2[r] % q2 + q2 - corr2) % q2,
                                              q1, q2, q1_inv_mod_q2);
    }
    return b_out;
}
