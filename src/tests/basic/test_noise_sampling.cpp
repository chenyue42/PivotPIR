#include "tests.h"
#include <algorithm>
#include <cmath>
#include <sstream>

// ============================================================================
// Statistical checks for the three samplers behind every encryption:
// sample_gaussian (the noise term e), sample_uniform_poly (the random mask
// polynomial), and sample_ternary (the secret key coefficients).
//
// For the Gaussian sampler, the measured mean and standard deviation over
// 10000 draws must match the requested sigma (mean near 0, standard
// deviation within 5%). The file also documents the conversion between
// "sigma" (a plain standard deviation, which our sampler takes) and the
// "width" parameter some papers use; confusing the two silently changes the
// noise by a factor of sqrt(2*pi) ~ 2.5. The uniform sampler must stay in
// [0, q) and pass a chi-squared bucket test; the ternary sampler must output
// only {0, 1, q-1} (q-1 represents -1) in roughly equal counts.
//
// A failure means encryption noise or key material does not have the
// distribution that the security and correctness analysis assumes.
// ============================================================================
void PirTest::test_noise_sampling() {
  print_func_name(__FUNCTION__);

  // 10000 draws: the relative sampling error of the measured standard
  // deviation is about 1/sqrt(2N) = 0.7%, well inside the 5% gate below.
  constexpr size_t N = 10000;
  PirParams pir_params;
  const uint64_t q = pir_params.get_q();
  rng::Csprng rng(12345);

  // ---------------------------------------------------------------------------
  // Background: sigma_std vs. the width parameter (used in Spiral / Respire /
  // InsPIRe).
  //
  // Spiral/Respire define the discrete Gaussian weight as:
  //   p(x) proportional to exp(-pi * x^2 / width^2)
  //
  // The standard Gaussian density is:
  //   f(x) proportional to exp(-x^2 / (2 * sigma_std^2))
  //
  // Matching exponents:  -pi / width^2 = -1 / (2 * sigma_std^2)
  //   => sigma_std = width / sqrt(2*pi)
  //
  // Spiral's published parameters use width 6.4 with std dev 2.55323059, which
  // matches this conversion. Our sampler takes sigma_std directly (the
  // standard deviation).
  // ---------------------------------------------------------------------------

  const double SQRT_2PI = std::sqrt(2.0 * M_PI);
  BENCH_PRINT("Sigma/width conversion: sigma_std = width / sqrt(2*pi)");
  BENCH_PRINT("  sqrt(2*pi) = " << SQRT_2PI);
  BENCH_PRINT("  reference: width=6.4  std_dev=2.55323059  check=" << 6.4 / SQRT_2PI);

  auto centred = [&](uint64_t v) -> double {
    // Deliberately differs from arith::center: this lambda returns a double,
    // and the int64 subtraction below must happen before that conversion
    // because q > 2^53 loses precision in double.
    // Map from [0, q) to signed (-q/2, q/2].
    // Subtraction must be done in int64_t before converting to double: q is a
    // 60-bit prime (> 2^53), so double(q-1) - double(q) rounds to 0 instead of -1.
    if (v > q / 2)
      return static_cast<double>(static_cast<int64_t>(v) - static_cast<int64_t>(q));
    return static_cast<double>(v);
  };

  // ---------------------------------------------------------------------------
  // sample_gaussian -- mean near 0, standard deviation near sigma
  // ---------------------------------------------------------------------------
  for (double sigma_std : {1.0, 3.2, 6.0}) {
    std::ostringstream case_name;
    case_name << "sample_gaussian mean/stddev (sigma_std=" << sigma_std << ")";
    run_case(case_name.str(), [&] {
      std::vector<uint64_t> buf(N);
      sample_gaussian(buf.data(), N, q, sigma_std, rng);

      double mean = 0.0;
      for (size_t i = 0; i < N; i++) mean += centred(buf[i]);
      mean /= static_cast<double>(N);

      double var = 0.0;
      for (size_t i = 0; i < N; i++) {
        double d = centred(buf[i]) - mean;
        var += d * d;
      }
      var /= static_cast<double>(N);
      double stddev = std::sqrt(var);

      BENCH_PRINT("    sigma_std=" << sigma_std
                  << "  (equiv. width=" << sigma_std * SQRT_2PI << ")"
                  << "  measured: mean=" << mean << "  stddev=" << stddev);
      // The standard error of the mean is sigma/sqrt(N), about 0.01*sigma at
      // N = 10000; the 0.15*sigma window is 15 standard errors wide, so a
      // correct sampler fails it only with negligible probability.
      CHECK(std::abs(mean) < 0.15 * sigma_std, "sample mean is too far from 0");
      CHECK(std::abs(stddev - sigma_std) / sigma_std < 0.05,
            "sample stddev deviates from sigma_std by more than 5%");
    });
  }

  // ---------------------------------------------------------------------------
  // sample_uniform_poly -- values in [0, q), uniform distribution
  // ---------------------------------------------------------------------------
  run_case("sample_uniform_poly range + chi-squared uniformity", [&] {
    std::vector<uint64_t> buf(N);
    sample_uniform_poly(buf.data(), N, q, rng);

    bool range_ok = std::all_of(buf.begin(), buf.end(), [&](uint64_t v){ return v < q; });

    // Split [0, q) into 8 equal buckets; a uniform sample puts roughly N/8
    // values in each. v * 8 cannot overflow: v < q < 2^61, so v * 8 < 2^64.
    std::vector<size_t> buckets(8, 0);
    for (uint64_t v : buf) buckets[v * 8 / q]++;
    double chi2 = 0.0;
    double expected = static_cast<double>(N) / 8.0;
    for (size_t cnt : buckets) {
      double d = static_cast<double>(cnt) - expected;
      chi2 += d * d / expected;
    }
    // Chi-squared with 7 degrees of freedom: the critical value at
    // significance 0.001 is about 24.3, so a fair sampler exceeds 25 with
    // probability well under one in a thousand.
    BENCH_PRINT("    chi-squared statistic: " << chi2 << " (pass < 25.0)");
    CHECK(range_ok, "sample_uniform_poly produced a value >= q");
    CHECK(chi2 < 25.0, "sample_uniform_poly failed the chi-squared uniformity check");
  });

  // ---------------------------------------------------------------------------
  // sample_ternary -- values in {0, 1, q-1}, dense
  // ---------------------------------------------------------------------------
  run_case("sample_ternary support + balance", [&] {
    std::vector<uint64_t> buf(N);
    sample_ternary(buf.data(), N, q, rng);

    size_t cnt0 = 0, cnt1 = 0, cnt_neg1 = 0, cnt_other = 0;
    for (uint64_t v : buf) {
      if (v == 0)          cnt0++;
      else if (v == 1)     cnt1++;
      else if (v == q - 1) cnt_neg1++;
      else                 cnt_other++;
    }
    // Dense ternary: every value about a third of the time, within 5%.
    double expected = static_cast<double>(N) / 3.0;
    bool balance_ok = (std::abs(static_cast<double>(cnt0)     - expected) < 0.05 * expected &&
                       std::abs(static_cast<double>(cnt1)     - expected) < 0.05 * expected &&
                       std::abs(static_cast<double>(cnt_neg1) - expected) < 0.05 * expected);
    BENCH_PRINT("    cnt(0)=" << cnt0 << "  cnt(1)=" << cnt1
                << "  cnt(q-1)=" << cnt_neg1 << "  cnt(other)=" << cnt_other);
    CHECK(cnt_other == 0, "sample_ternary produced a value outside {0, 1, q-1}");
    CHECK(balance_ok, "sample_ternary is not roughly balanced (within 5%)");
  });
}
