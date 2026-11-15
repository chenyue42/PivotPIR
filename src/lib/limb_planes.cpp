// The residue-plane kernels shared by PivotPack and InspiRING. See limb_planes.h.
#include "limb_planes.h"
#include "arith.h"
#include <cassert>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {
constexpr size_t n = params::degree;

// One tile of both residue planes: out_k[u] = sum_r t_k[r*8 + u] * y_k(r)[u]
// mod q_k for the 8 slots u of the tile and k = 0, 1. t_k is the tile's R rows
// of table plane k, and y_k(r) points at row r's 8 second operands.
//
// The two planes run in one pass on purpose. The tables are far larger than
// the caches, so the pass is bound by how fast memory delivers them, and two
// sequential streams are delivered faster than one.
//
// Residues are below 2^30, so a product is below 2^60 and a 64-bit lane takes
// several before it must be brought down. The vector kernels do that without
// a division: every 8 rows they fold a lane v to lo32(v) + hi32(v) * (2^32
// mod q_k), which is congruent to v and below 2^62 + 2^32, so 8 more products
// still fit.
template <class YRow0, class YRow1>
inline void macc_tile(uint64_t *out0, uint64_t *out1, const uint32_t *t0, const uint32_t *t1,
                      size_t R, uint64_t q0, uint64_t q1, YRow0 y0, YRow1 y1) {
#ifdef __AVX512F__
  const __m512i c0 = _mm512_set1_epi64(static_cast<long long>((uint64_t{1} << 32) % q0));
  const __m512i c1 = _mm512_set1_epi64(static_cast<long long>((uint64_t{1} << 32) % q1));
  const __m512i lo_mask = _mm512_set1_epi64(0xFFFFFFFFLL);
  auto load = [](const uint32_t *p) {
    return _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
  };
  auto fold = [&](__m512i v, __m512i c) {
    return _mm512_add_epi64(_mm512_and_si512(v, lo_mask),
                            _mm512_mul_epu32(_mm512_srli_epi64(v, 32), c));
  };
  __m512i a = _mm512_setzero_si512(), b = _mm512_setzero_si512();
  for (size_t r = 0; r < R; ++r) {
    a = _mm512_add_epi64(a, _mm512_mul_epu32(load(t0 + r * 8), load(y0(r))));
    b = _mm512_add_epi64(b, _mm512_mul_epu32(load(t1 + r * 8), load(y1(r))));
    if ((r & 7) == 7) {
      a = fold(a, c0);
      b = fold(b, c1);
    }
  }
  alignas(64) uint64_t lanes[8];
  _mm512_store_si512(lanes, a);
  for (int u = 0; u < 8; ++u) out0[u] = lanes[u] % q0;
  _mm512_store_si512(lanes, b);
  for (int u = 0; u < 8; ++u) out1[u] = lanes[u] % q1;
#elif defined(__AVX2__)
  // Per plane, two 4-lane accumulators: the even slots multiply directly, and
  // a shift by 32 brings the odd slots down.
  const __m256i c0 = _mm256_set1_epi64x(static_cast<long long>((uint64_t{1} << 32) % q0));
  const __m256i c1 = _mm256_set1_epi64x(static_cast<long long>((uint64_t{1} << 32) % q1));
  const __m256i lo_mask = _mm256_set1_epi64x(0xFFFFFFFFLL);
  auto load = [](const uint32_t *p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
  };
  auto mul_odd = [](__m256i x, __m256i y) {
    return _mm256_mul_epu32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(y, 32));
  };
  auto fold = [&](__m256i v, __m256i c) {
    return _mm256_add_epi64(_mm256_and_si256(v, lo_mask),
                            _mm256_mul_epu32(_mm256_srli_epi64(v, 32), c));
  };
  __m256i a_ev = _mm256_setzero_si256(), a_od = a_ev, b_ev = a_ev, b_od = a_ev;
  for (size_t r = 0; r < R; ++r) {
    const __m256i tv0 = load(t0 + r * 8), yv0 = load(y0(r));
    const __m256i tv1 = load(t1 + r * 8), yv1 = load(y1(r));
    a_ev = _mm256_add_epi64(a_ev, _mm256_mul_epu32(tv0, yv0));
    a_od = _mm256_add_epi64(a_od, mul_odd(tv0, yv0));
    b_ev = _mm256_add_epi64(b_ev, _mm256_mul_epu32(tv1, yv1));
    b_od = _mm256_add_epi64(b_od, mul_odd(tv1, yv1));
    if ((r & 7) == 7) {
      a_ev = fold(a_ev, c0);
      a_od = fold(a_od, c0);
      b_ev = fold(b_ev, c1);
      b_od = fold(b_od, c1);
    }
  }
  alignas(32) uint64_t ev[4], od[4];
  _mm256_store_si256(reinterpret_cast<__m256i *>(ev), a_ev);
  _mm256_store_si256(reinterpret_cast<__m256i *>(od), a_od);
  for (int u = 0; u < 4; ++u) {
    out0[2 * u] = ev[u] % q0;
    out0[2 * u + 1] = od[u] % q0;
  }
  _mm256_store_si256(reinterpret_cast<__m256i *>(ev), b_ev);
  _mm256_store_si256(reinterpret_cast<__m256i *>(od), b_od);
  for (int u = 0; u < 4; ++u) {
    out1[2 * u] = ev[u] % q1;
    out1[2 * u + 1] = od[u] % q1;
  }
#else
  uint64_t a[8] = {0}, b[8] = {0};
  for (size_t r = 0; r < R; ++r) {
    const uint32_t *yr0 = y0(r), *yr1 = y1(r);
    for (size_t u = 0; u < 8; ++u) {
      a[u] += static_cast<uint64_t>(t0[r * 8 + u]) * yr0[u];
      b[u] += static_cast<uint64_t>(t1[r * 8 + u]) * yr1[u];
    }
    if ((r & 15) == 15)  // 16 products below 2^60 on top of a reduced lane fit
      for (size_t u = 0; u < 8; ++u) {
        a[u] %= q0;
        b[u] %= q1;
      }
  }
  for (size_t u = 0; u < 8; ++u) {
    out0[u] = a[u] % q0;
    out1[u] = b[u] % q1;
  }
#endif
}
}  // namespace

void scatter_limbs(std::vector<uint32_t> out[2], const uint64_t *v, size_t rows_here, size_t r0,
                   size_t R, const CompositeRnsTables &crt, const uint32_t *slot_at) {
  const uint64_t q1 = crt.q1, q2 = crt.q2;
  for (size_t k = 0; k < 2; ++k)
    if (out[k].size() < R * n) out[k].assign(R * n, 0);
  // Barrett reducers instead of two hardware divisions per element; the limb
  // moduli are runtime values, so the compiler cannot strength-reduce the
  // divisions itself.
  const arith::BarrettU64 b1 = arith::barrett_u64_setup(q1);
  const arith::BarrettU64 b2 = arith::barrett_u64_setup(q2);
  for (size_t rr = 0; rr < rows_here; ++rr) {
    const uint64_t *row = v + rr * n;
    const size_t r = r0 + rr;
    for (size_t p = 0; p < n; ++p) {
      const uint64_t v_p = row[slot_at ? slot_at[p] : p];
      const size_t idx = (p / 8) * R * 8 + r * 8 + (p % 8);
      out[0][idx] = static_cast<uint32_t>(arith::barrett_reduce_u64(v_p, b1));
      out[1][idx] = static_cast<uint32_t>(arith::barrett_reduce_u64(v_p, b2));
    }
  }
}

void macc_limb_planes(std::vector<uint64_t> &sum, const std::vector<uint32_t> tabs[2],
                      const std::vector<uint32_t> yb[2], size_t R, const CompositeRnsTables &crt) {
  std::vector<uint64_t> lim(2 * n);
  for (size_t j8 = 0; j8 < n / 8; ++j8) {
    const uint32_t *y0 = yb[0].data() + j8 * R * 8, *y1 = yb[1].data() + j8 * R * 8;
    macc_tile(lim.data() + j8 * 8, lim.data() + n + j8 * 8, tabs[0].data() + j8 * R * 8,
              tabs[1].data() + j8 * R * 8, R, crt.q1, crt.q2,
              [y0](size_t r) { return y0 + r * 8; }, [y1](size_t r) { return y1 + r * 8; });
  }
  for (size_t j = 0; j < n; ++j)
    sum[j] = arith::crt_compose(lim[j], lim[n + j], crt.q1, crt.q2, crt.q1_inv_mod_q2);
}

void macc_limb_planes_rotated(std::vector<uint64_t> &sum, const std::vector<uint32_t> tabs[2],
                              const std::vector<uint32_t> kbx[2],
                              const std::vector<uint32_t> yoff[2], size_t R,
                              const CompositeRnsTables &crt, const uint32_t *slot_at) {
  constexpr size_t tiles_per_coset = n / 16;
  std::vector<uint64_t> lim(2 * n);
  for (size_t j8 = 0; j8 < n / 8; ++j8) {
    // Row r reads the key table at off[r] + (the tile's position in its coset).
    const uint32_t *off = yoff[j8 / tiles_per_coset].data();
    const size_t t = (j8 % tiles_per_coset) * 8;
    const uint32_t *kb0 = kbx[0].data() + t, *kb1 = kbx[1].data() + t;
    macc_tile(lim.data() + j8 * 8, lim.data() + n + j8 * 8, tabs[0].data() + j8 * R * 8,
              tabs[1].data() + j8 * R * 8, R, crt.q1, crt.q2,
              [off, kb0](size_t r) { return kb0 + off[r]; },
              [off, kb1](size_t r) { return kb1 + off[r]; });
  }
  for (size_t p = 0; p < n; ++p)
    sum[slot_at[p]] = arith::crt_compose(lim[p], lim[n + p], crt.q1, crt.q2, crt.q1_inv_mod_q2);
}
