//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Correctly rounded double-precision implementation of acos(x).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ACOS_DOUBLE_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ACOS_DOUBLE_EVAL_H

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/fp_bitwise.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/sqrt.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "src/__support/math/asin_accurate_128.h"
#include "src/__support/math/asin_double_utils.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {

namespace asin_double_internal {

// Largest |x| where PI_OVER_2.hi < acos(x) < PI_OVER_2.hi + ulp(PI_OVER_2.hi)/2
// for both signs of x:
// - For x < 0, acos(x) = pi/2 + |x| + ... crosses PI_OVER_2.hi + 2^-53 at:
//     |x| = 2^-53 - (pi/2 - PI_OVER_2.hi) = 0x1.cb3b399d747f23...p-55.
// - For x > 0, acos(x) = pi/2 - x - ... crosses PI_OVER_2.hi at:
//     x = pi/2 - PI_OVER_2.hi = 0x1.1a62633145c06e...p-54 >
//     0x1.cb3b399d747f2p-55.
// Rounded down to double: 0x1.cb3b399d747f2p-55.
LIBC_INLINE_VAR constexpr uint64_t ACOS_SMALL_BOUND = 0x3c8c'b3b3'99d7'47f2ULL;

// Lower bound of the hot range: 2^-26.
// For ACOS_SMALL_BOUND < |x| < 2^-26, |acos(x) - (pi/2 - x)| < |x|^3 / 6 <
// 2^-80.5, avoiding subnormal x^2 while resolving directly in DoubleDouble.
LIBC_INLINE_VAR constexpr uint64_t ACOS_HOT_MIN = 0x3e50'0000'0000'0000ULL;

// Handle inputs outside [ACOS_HOT_MIN, 1.0):
// - |x| <= ACOS_SMALL_BOUND (+-0, subnormals, and small normals)
// - ACOS_SMALL_BOUND < |x| < ACOS_HOT_MIN (linear pi/2 - x + Ziv)
// - |x| == 1.0 (0.0 for x == 1, pi for x == -1)
// - NaN (signaling and quiet)
// - |x| > 1.0 (domain error, EDOM + FE_INVALID)
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double acos_exceptional(double x) {
  FPBits x_bits(x);
  uint64_t x_abs = x_bits.abs().uintval();

  // |x| <= ACOS_SMALL_BOUND (including +-0 and subnormals):
  if (x_abs <= ACOS_SMALL_BOUND)
    return fputil::round_result_slightly_away_from_zero(PI_OVER_2.hi);

  // ACOS_SMALL_BOUND < |x| < 2^-26:
  //   acos(x) = pi/2 - x + O(|x|^3 / 6),  |x|^3 / 6 < 2^-80.5.
  if (x_abs < ACOS_HOT_MIN) {
    DoubleDouble r = fputil::exact_add</*FAST2SUM=*/true>(PI_OVER_2.hi, -x);
    double lo_base = PI_OVER_2.lo + r.lo;
    constexpr double ERR = 0x1.0p-79;
    double lower = r.hi + (lo_base - ERR);
    double upper = r.hi + (lo_base + ERR);
    if (LIBC_LIKELY(lower == upper))
      return upper;
    return asin_acos_accurate_128(x_abs, x_bits.sign(), /*is_acos=*/true);
  }

  // |x| == 1.0: acos(1) = +0.0 (exact), acos(-1) = pi.
  if (x_abs == 0x3ff0'0000'0000'0000ULL) {
    if (!x_bits.is_neg())
      return 0.0;
    return fputil::round_result_slightly_away_from_zero(PI.hi);
  }

  // NaN (check raw x_bits for NVPTX sNaN safety):
  if (x_bits.is_nan()) {
    if (x_bits.is_signaling_nan()) {
      fputil::raise_except_if_required(FE_INVALID);
      return FPBits::quiet_nan().get_val();
    }
    return x + x;
  }

  // |x| > 1.0 (finite or +-Inf): domain error.
  fputil::set_errno_if_required(EDOM);
  fputil::raise_except_if_required(FE_INVALID);
  return FPBits::quiet_nan().get_val();
}

} // namespace asin_double_internal

namespace double_eval {

// Correctly rounded double-precision acos(x).
//
// We divide the domain into the following ranges:
// * |x| <= ACOS_SMALL_BOUND:
//     PI_OVER_2.hi < acos(x) < PI_OVER_2.hi + ulp(PI_OVER_2.hi) / 2, so return
//     PI_OVER_2.hi rounded slightly away from zero.
// * ACOS_SMALL_BOUND < |x| < ACOS_HOT_MIN (2^-26):
//     Evaluate pi/2 - x in DoubleDouble with Ziv bound 2^-79 and 128-bit
//     fallback.
// * ACOS_HOT_MIN <= |x| <= 0.5:
//     Use acos(x) = pi/2 - asin(x) with range reduction on u = x^2 mod 2^-6:
//       k = idx * 2^-6,  idx in [0, 16]
//       t = x^2 - k,     |t| < 2^-7 + 2^-52
//       acos(x) ~ pi/2 - x * (c[0] + c[1] + t * P(t))
// * 0.5 < |x| < 1.0:
//     Apply the double-angle identity with u = (1 - |x|) / 2 (exact):
//       acos(x) = 2 * sqrt(u) * F_idx(t)         if x > 0
//       acos(x) = pi - 2 * sqrt(u) * F_idx(t)    if x < 0
//     where t = u - k is exact, 2 * sqrt(u) ~ 2 * v + h * r_inv via parallel
//     2-NR rsqrt, and base = {0, pi}[x < 0] keeps the branchless hot path.
// * |x| >= 1.0 (or NaN):
//     Handled in acos_exceptional.
//
// Ziv rounding test error bounds for all rounding modes:
//   total_err <= ZIV_C1 * |z * t| + 2^-64 * |z|
// where ZIV_C1 = 2^-52 on FMA (< 0.87 * 2^-52) and 1.5 * 2^-52 on non-FMA
// (< 1.31 * 2^-52), and the t-independent floor is < 0.73 * 2^-64 * |z| (note
// |z| >= 2^-26 keeps 2^-64 * |z| >= 2^-90 >> 2^-101 for base/FastTwoSum terms).
// On Ziv failure, fall back to asin_acos_accurate_128 (shared Frac128 engine).
LIBC_ALWAYS_INLINE double acos(double x) {
  using namespace asin_double_internal;

  FPBits x_bits(x);
  uint64_t x_u = x_bits.uintval();
  uint64_t x_abs = x_u & ~FPBits::SIGN_MASK;
  constexpr uint64_t ONE_BITS = 0x3ff0'0000'0000'0000ULL;

  // Handle |x| < ACOS_HOT_MIN, |x| >= 1.0, +-0, subnormals, +-Inf, NaN.
  if (LIBC_UNLIKELY((x_abs - ACOS_HOT_MIN) >= (ONE_BITS - ACOS_HOT_MIN)))
    return acos_exceptional(x);

  constexpr double ZIV_C1 =
      TargetCpuHasFma<double>::VALUE ? 0x1.0p-52 : 0x1.8p-52;

  // Main range 1: ACOS_HOT_MIN <= |x| <= 0.5.
  if (x_abs <= 0x3fe0'0000'0000'0000ULL) {
    double x2 = x * x;
    // s = x^2 + 0.5 + 2^-7 in [0.5 + 2^-7, 0.75 + 2^-7] (exp = 0x3fe).
    double s = x2 + 0x1.04p-1;
    double k;
    unsigned idx = extract_idx_and_k(s, k);

    // t ~ x^2 - k (|t| < 2^-7 + 2^-52).
#ifdef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
    double t = fputil::multiply_sub(x, x, k);
#else
    DoubleDouble x_s = fputil::bit_split(x);
    double x_hi_sq = x_s.hi * x_s.hi;
    double t_hi = x_hi_sq - k; // exact (bit-span <= 52 across all bins)
    double x_sum = x_s.hi + x;
    double t_lo = x_s.lo * x_sum;
    double t = t_hi + t_lo;
#endif // LIBC_TARGET_CPU_HAS_FMA_DOUBLE

    double neg_x = -x;
    const double *c = ASIN_CR_COEFFS[idx];
    // fl ~ c[1] + t * (c[2] + t * P_tail(t))
    double fl = eval_asin_cr_tail(t, c);
    // prod.hi + prod.lo ~ -x * c[0]
    DoubleDouble prod = fputil::mul_dd</*ACCURATE=*/false>(neg_x, c[0]);
    // r.hi + r.lo = PI_OVER_2.hi + prod.hi (PI_OVER_2.hi > 1.57 > |prod.hi|)
    DoubleDouble r =
        fputil::exact_add</*FAST2SUM=*/true>(PI_OVER_2.hi, prod.hi);
    double lo_base = (PI_OVER_2.lo + r.lo) + prod.lo;

    double x_abs_d = FPBits(x_abs).get_val();
    double t_abs = FPBits(t).abs().get_val();
    double xt_abs = x_abs_d * t_abs;
    double err_base = x_abs_d * 0x1.0p-64;
    double err = fputil::multiply_add(xt_abs, ZIV_C1, err_base);

    double lo_l = lo_base - err;
    double lo_u = lo_base + err;
    double poly_l = fputil::multiply_add(neg_x, fl, lo_l);
    double poly_u = fputil::multiply_add(neg_x, fl, lo_u);
    double lower = r.hi + poly_l;
    double upper = r.hi + poly_u;
    if (LIBC_UNLIKELY(lower != upper))
      return asin_acos_accurate_128(x_abs, x_bits.sign(), /*is_acos=*/true);
    return upper;
  }

  // Main range 2: 0.5 < |x| < 1.0.
  uint64_t sign_bit = x_u >> 63;
  double sign_d = FPBits(x_u & FPBits::SIGN_MASK).get_val();
  double ax = FPBits(x_abs).get_val();

  // u = (1 - |x|) / 2 (exact), s = u + 0.5 + 2^-7 = (1 + 2^-7) - 0.5 * |x|.
  double half_ax = 0.5 * ax;
  double u = 0.5 - half_ax;
  double s = 0x1.02p0 - half_ax;
  double k;
  unsigned idx = extract_idx_and_k(s, k);
  // t = u - k (exact for all rounding modes).
  double t = u - k;

  // Compute v = sqrt(u) and r_inv ~ 1 / sqrt(u) in parallel.
  double v = fputil::sqrt<double>(u);
  double r_inv = rsqrt_approx</*STEPS=*/2>(u);
  double h = sqrt_residual(u, v);

  // z + zl ~ sign(x) * 2 * sqrt(u) (positive for x > 0, negative for x < 0).
  double vh_mag = 2.0 * v;
  double vl_mag = h * r_inv;
  double z = fputil::fp_xor(vh_mag, sign_d);
  double zl = fputil::fp_xor(vl_mag, sign_d);
  DoubleDouble base = ACOS_LARGE_BASE[sign_bit];

  const double *c = ASIN_CR_COEFFS[idx];
  // fl ~ c[1] + t * (c[2] + t * P_tail(t))
  double fl = eval_asin_cr_tail(t, c);
  // prod.hi + prod.lo ~ z * c[0]
  DoubleDouble prod = fputil::mul_dd</*ACCURATE=*/false>(z, c[0]);
  // r.hi + r.lo = base.hi + prod.hi (exact when base.hi == 0 or base.hi == pi)
  DoubleDouble r = fputil::exact_add</*FAST2SUM=*/true>(base.hi, prod.hi);

  // Include zl * fl via fh_approx = c[0] + fl so the dropped cross term is
  // bounded by 2^-104 * |z|.
  double fh_approx = c[0] + fl;
  double lo_term = fputil::multiply_add(zl, fh_approx, prod.lo);
  double lo_base = (base.lo + r.lo) + lo_term;

  double t_abs = FPBits(t).abs().get_val();
  double zt_abs = vh_mag * t_abs;
  double err_base = vh_mag * 0x1.0p-64;
  double err = fputil::multiply_add(zt_abs, ZIV_C1, err_base);

  double lo_l = lo_base - err;
  double lo_u = lo_base + err;
  double poly_l = fputil::multiply_add(z, fl, lo_l);
  double poly_u = fputil::multiply_add(z, fl, lo_u);
  double lower = r.hi + poly_l;
  double upper = r.hi + poly_u;
  if (LIBC_UNLIKELY(lower != upper))
    return asin_acos_accurate_128(x_abs, x_bits.sign(), /*is_acos=*/true);
  return upper;
}

} // namespace double_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ACOS_DOUBLE_EVAL_H
