// Native C++/OpenMP fused DABSN core scan for CPU framework execution.
//
// This implements the same recurrence as the Triton and PyTorch reference core
// scans, with the time loop, recurrent state, and pointwise math in C++. The
// per-step recurrent matrix-vector product uses a cache-friendly row loop.
// OpenMP parallelizes over the batch dimension.
//
// Built JIT by cpu.py via torch.utils.cpp_extension. Math must match the
// reference exactly.

#include <torch/extension.h>
#include <ATen/OpMathType.h>
#include <ATen/Parallel.h>
#include <vector>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <limits>
#include <string>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplusf(float x) {
  // numerically stable log1p(exp(x)) == max(x,0)+log1p(exp(-|x|))
  return std::max(x, 0.0f) + std::log1p(std::exp(-std::fabs(x)));
}
inline float hardsigmoidf(float x) {
  // torch F.hardsigmoid == relu6(x+3)/6 == clamp(x+3,0,6)/6
  return std::min(std::max(x + 3.0f, 0.0f), 6.0f) * (1.0f / 6.0f);
}

struct OnlineDual {
  float value = 0.0f;
  std::array<float, 23> derivative{};
};

inline OnlineDual online_constant(float value) {
  OnlineDual result;
  result.value = value;
  return result;
}

inline OnlineDual online_basis(float value, int index) {
  OnlineDual result = online_constant(value);
  result.derivative[index] = 1.0f;
  return result;
}

inline OnlineDual online_add(const OnlineDual& lhs, const OnlineDual& rhs) {
  OnlineDual result;
  result.value = lhs.value + rhs.value;
  for (int i = 0; i < 23; ++i) result.derivative[i] = lhs.derivative[i] + rhs.derivative[i];
  return result;
}

inline OnlineDual online_sub(const OnlineDual& lhs, const OnlineDual& rhs) {
  OnlineDual result;
  result.value = lhs.value - rhs.value;
  for (int i = 0; i < 23; ++i) result.derivative[i] = lhs.derivative[i] - rhs.derivative[i];
  return result;
}

inline OnlineDual online_mul(const OnlineDual& lhs, const OnlineDual& rhs) {
  OnlineDual result;
  result.value = lhs.value * rhs.value;
  for (int i = 0; i < 23; ++i) {
    result.derivative[i] = lhs.derivative[i] * rhs.value + lhs.value * rhs.derivative[i];
  }
  return result;
}

inline OnlineDual online_tanh(const OnlineDual& input) {
  OnlineDual result;
  result.value = std::tanh(input.value);
  const float scale = 1.0f - result.value * result.value;
  for (int i = 0; i < 23; ++i) result.derivative[i] = input.derivative[i] * scale;
  return result;
}

inline OnlineDual online_abs(const OnlineDual& input) {
  OnlineDual result;
  result.value = std::fabs(input.value);
  const float scale = input.value > 0.0f ? 1.0f : (input.value < 0.0f ? -1.0f : 0.0f);
  for (int i = 0; i < 23; ++i) result.derivative[i] = input.derivative[i] * scale;
  return result;
}

inline OnlineDual online_exp(const OnlineDual& input) {
  OnlineDual result;
  result.value = std::exp(input.value);
  for (int i = 0; i < 23; ++i) result.derivative[i] = input.derivative[i] * result.value;
  return result;
}

inline OnlineDual online_sigmoid(const OnlineDual& input) {
  OnlineDual result;
  result.value = sigmoidf(input.value);
  const float scale = result.value * (1.0f - result.value);
  for (int i = 0; i < 23; ++i) result.derivative[i] = input.derivative[i] * scale;
  return result;
}

inline OnlineDual online_softplus(const OnlineDual& input) {
  OnlineDual result;
  result.value = softplusf(input.value);
  const float scale = sigmoidf(input.value);
  for (int i = 0; i < 23; ++i) result.derivative[i] = input.derivative[i] * scale;
  return result;
}

inline OnlineDual online_hardsigmoid(const OnlineDual& input) {
  OnlineDual result;
  result.value = hardsigmoidf(input.value);
  const float scale = input.value > -3.0f && input.value < 3.0f ? 1.0f / 6.0f : 0.0f;
  for (int i = 0; i < 23; ++i) result.derivative[i] = input.derivative[i] * scale;
  return result;
}

inline OnlineDual online_clamp01(const OnlineDual& input) {
  OnlineDual result;
  result.value = std::min(std::max(input.value, 0.0f), 1.0f);
  const float scale = input.value > 0.0f && input.value < 1.0f ? 1.0f : 0.0f;
  for (int i = 0; i < 23; ++i) result.derivative[i] = input.derivative[i] * scale;
  return result;
}

inline float norm_clamp(const std::vector<float>& x) {
  double ss = 0.0;
  for (float v : x) ss += (double)v * (double)v;
  return std::max((float)std::sqrt(ss), 1.0e-12f);
}

inline float dot_ptr_vec(const float* a, const std::vector<float>& b, int64_t n) {
  float s = 0.0f;
  for (int64_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

inline double portable_exp64(double x) {
  constexpr double INV_LN2 = 1.4426950408889634;
  constexpr double LN2_HI = 0.6931471803691238;
  constexpr double LN2_LO = 1.9082149292705877e-10;
  constexpr double C[] = {
      1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0,
      1.0 / 720.0, 1.0 / 5040.0, 1.0 / 40320.0, 1.0 / 362880.0,
      1.0 / 3628800.0, 1.0 / 39916800.0, 1.0 / 479001600.0,
      1.0 / 6227020800.0};
  const double k = std::nearbyint(x * INV_LN2);
  const double r = (x - k * LN2_HI) - k * LN2_LO;
  double acc = C[13];
  for (int i = 12; i >= 0; --i) acc = acc * r + C[i];
  return std::ldexp(acc, static_cast<int>(k));
}

inline double portable_tanh64(double x) {
  const double a = std::min(std::fabs(x), 40.0);
  const double mag = 1.0 - 2.0 / (portable_exp64(2.0 * a) + 1.0);
  return x > 0.0 ? mag : (x < 0.0 ? -mag : 0.0);
}

inline double portable_log64(double x) {
  int exponent = 0;
  double mantissa = std::frexp(std::max(x, std::numeric_limits<double>::min()), &exponent);
  if (mantissa < 2.0 / 3.0) {
    mantissa *= 2.0;
    --exponent;
  }
  const double t = (mantissa - 1.0) / (mantissa + 1.0);
  const double t2 = t * t;
  double acc = 1.0 / 19.0;
  for (int d = 17; d >= 1; d -= 2) acc = acc * t2 + 1.0 / static_cast<double>(d);
  return static_cast<double>(exponent) * 0.6931471805599453 + 2.0 * t * acc;
}

inline double portable_log1p64(double x) {
  const double u = 1.0 + x;
  if (u == 1.0) return x;
  return portable_log64(u) * (x / std::max(u - 1.0, std::numeric_limits<double>::min()));
}

inline bool use_local_field_blas_shape(int64_t B, int64_t T) {
  return B >= 256 && T <= 16;
}

inline int64_t recurrent_lane_tile(int64_t batch) {
  constexpr int64_t max_lanes = 8;
#ifdef _OPENMP
  const int64_t workers = omp_get_max_threads();
  return std::clamp((batch + workers - 1) / workers, int64_t{1}, max_lanes);
#else
  return max_lanes;
#endif
}

inline float round_bf16_f32(float value) {
  uint32_t u;
  std::memcpy(&u, &value, sizeof(uint32_t));
  uint32_t out_u;
  if ((u & 0x7fffffffU) > 0x7f800000U) {
    out_u = (u | 0x00400000U) & 0xffff0000U;
  } else {
    const uint32_t bias = 0x00007fffU + ((u >> 16) & 1U);
    out_u = (u + bias) & 0xffff0000U;
  }
  float out;
  std::memcpy(&out, &out_u, sizeof(float));
  return out;
}

inline float round_core_operand(float value, at::ScalarType dtype) {
  if (dtype == at::kBFloat16) return round_bf16_f32(value);
  if (dtype == at::kHalf) return static_cast<float>(at::Half(value));
  return value;
}

// Cephes IEEE-754 single-precision exp (<1 ULP across [-88.376, 88.722], exact
// 0 / +inf / NaN handling). Split-exponent reconstruction (n1 + n2 = n) keeps
// both 2^n1 and 2^n2 normal across subnormals and near FLT_MAX.
inline float fast_expf(float x) {
  if (x < -88.3762626647949f) return 0.0f;
  if (x > 88.72283905206835f) return std::numeric_limits<float>::infinity();
  if (std::isnan(x)) return x;
  const float n = std::rint(x * 1.4426950408889634f);
  const float r = (x - n * 0.693145751953125f) - n * 1.428606765330187045e-6f;
  float p = 1.9875691500e-4f;
  p = p * r + 1.3981999507e-3f;
  p = p * r + 8.3334519073e-3f;
  p = p * r + 4.1665795894e-2f;
  p = p * r + 1.6666665459e-1f;
  p = p * r + 5.0000001201e-1f;
  p = p * (r * r) + (r + 1.0f);
  const int32_t ni = static_cast<int32_t>(n);
  const int32_t n1 = ni >> 1;
  const int32_t n2 = ni - n1;
  const uint32_t b1 = static_cast<uint32_t>(n1 + 127) << 23;
  const uint32_t b2 = static_cast<uint32_t>(n2 + 127) << 23;
  float s1, s2;
  std::memcpy(&s1, &b1, sizeof(float));
  std::memcpy(&s2, &b2, sizeof(float));
  return (p * s1) * s2;
}

// Cephes-hybrid single-precision tanh (<1.5 ULP across all float32): odd
// polynomial on |x| <= 0.625 (zero cancellation near 0), 1 - 2/(exp(2|x|)+1)
// on (0.625, 9.010913], exact +-1 above 9.010913, NaN preserved.
inline float fast_tanhf(float x) {
  if (std::isnan(x)) return x;
  uint32_t ux;
  std::memcpy(&ux, &x, sizeof(uint32_t));
  const uint32_t sign = ux & 0x80000000U;
  const uint32_t uax = ux & 0x7fffffffU;
  float ax;
  std::memcpy(&ax, &uax, sizeof(float));
  float mag;
  if (ax <= 0.625f) {
    const float z = ax * ax;
    float p = -5.70498872745e-3f;
    p = p * z + 2.06390887954e-2f;
    p = p * z - 5.37397155531e-2f;
    p = p * z + 1.33314422036e-1f;
    p = p * z - 3.33332819422e-1f;
    mag = ax + ax * (z * p);
  } else if (ax > 9.010913f) {
    mag = 1.0f;
  } else {
    const float e2x = fast_expf(2.0f * ax);
    mag = 1.0f - 2.0f / (e2x + 1.0f);
  }
  uint32_t umag;
  std::memcpy(&umag, &mag, sizeof(uint32_t));
  umag |= sign;
  float out;
  std::memcpy(&out, &umag, sizeof(float));
  return out;
}

template <typename T>
inline T fast_exp_t(T x) { return std::exp(x); }
template <>
inline float fast_exp_t<float>(float x) { return fast_expf(x); }

// ---------------------------------------------------------------------------
// Cross-architecture FP32 SIMD layer:
//   - x86-64 AVX-512 (16-wide, Intel Xeon / AMD Zen 4+)
//   - x86-64 AVX2 + F16C (8-wide, Intel Haswell+ / AMD Zen 1+)
//   - ARM64 / ARM NEON (4-wide, Graviton / Ampere / Apple Silicon / Jetson)
//   - Portable 8-wide auto-vectorized fallback (SSE2 / RISC-V / PowerPC / etc.)
// ---------------------------------------------------------------------------
#if defined(__AVX512F__)

struct SimdF32 {
  static constexpr int64_t kWidth = 16;
  __m512 v;

  static inline SimdF32 splat(float x) { return {_mm512_set1_ps(x)}; }
  static inline SimdF32 load(const float* p) { return {_mm512_loadu_ps(p)}; }
  static inline void store(float* p, SimdF32 a) { _mm512_storeu_ps(p, a.v); }
  static inline SimdF32 add(SimdF32 a, SimdF32 b) { return {_mm512_add_ps(a.v, b.v)}; }
  static inline SimdF32 sub(SimdF32 a, SimdF32 b) { return {_mm512_sub_ps(a.v, b.v)}; }
  static inline SimdF32 mul(SimdF32 a, SimdF32 b) { return {_mm512_mul_ps(a.v, b.v)}; }
  static inline SimdF32 div(SimdF32 a, SimdF32 b) { return {_mm512_div_ps(a.v, b.v)}; }
  static inline SimdF32 min(SimdF32 a, SimdF32 b) { return {_mm512_min_ps(a.v, b.v)}; }
  static inline SimdF32 max(SimdF32 a, SimdF32 b) { return {_mm512_max_ps(a.v, b.v)}; }
  static inline SimdF32 abs(SimdF32 a) {
    return {_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a.v), _mm512_set1_epi32(0x7fffffff)))};
  }

  template <typename scalar_t>
  static inline SimdF32 load_as_f32(const scalar_t* ptr) {
    if constexpr (std::is_same_v<scalar_t, float>) {
      return {_mm512_loadu_ps(ptr)};
    } else if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
#if defined(__AVX512BW__)
      const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
      const __m512i wide = _mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16);
      return {_mm512_castsi512_ps(wide)};
#else
      const auto* u16 = reinterpret_cast<const uint16_t*>(ptr);
      const __m256i lo = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u16))), 16);
      const __m256i hi = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u16 + 8))), 16);
      const __m512i wide = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
      return {_mm512_castsi512_ps(wide)};
#endif
    } else if constexpr (std::is_same_v<scalar_t, at::Half>) {
      const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
      return {_mm512_cvtph_ps(raw)};
    } else {
      alignas(64) float tmp[16];
      for (int k = 0; k < 16; ++k) tmp[k] = static_cast<float>(ptr[k]);
      return {_mm512_load_ps(tmp)};
    }
  }

  static inline SimdF32 round_bf16(SimdF32 a) {
    const __m512i u = _mm512_castps_si512(a.v);
    const __m512i abs_u = _mm512_and_si512(u, _mm512_set1_epi32(0x7fffffff));
    const __mmask16 is_nan = _mm512_cmpgt_epi32_mask(abs_u, _mm512_set1_epi32(0x7f800000));
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x00007fff), lsb);
    const __m512i mask_hi = _mm512_set1_epi32(static_cast<int>(0xffff0000U));
    const __m512i rounded = _mm512_and_si512(_mm512_add_epi32(u, bias), mask_hi);
    const __m512i nan_val = _mm512_and_si512(_mm512_or_si512(u, _mm512_set1_epi32(0x00400000)), mask_hi);
    return {_mm512_castsi512_ps(_mm512_mask_blend_epi32(is_nan, rounded, nan_val))};
  }

  static inline SimdF32 round_fp16(SimdF32 a) {
    return {_mm512_cvtph_ps(_mm512_cvtps_ph(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))};
  }

  static inline SimdF32 round_operand(SimdF32 a, at::ScalarType dtype) {
    if (dtype == at::kBFloat16) return round_bf16(a);
    if (dtype == at::kHalf) return round_fp16(a);
    return a;
  }

  static inline SimdF32 fast_exp(SimdF32 x) {
    const __m512 min_x = _mm512_set1_ps(-88.3762626647949f);
    const __m512 max_x = _mm512_set1_ps(88.72283905206835f);
    const __mmask16 is_nan = _mm512_cmp_ps_mask(x.v, x.v, _CMP_UNORD_Q);
    const __mmask16 under = _mm512_cmp_ps_mask(x.v, min_x, _CMP_LT_OQ);
    const __mmask16 over = _mm512_cmp_ps_mask(x.v, max_x, _CMP_GT_OQ);
    __m512 xc = _mm512_max_ps(_mm512_min_ps(x.v, max_x), min_x);
    xc = _mm512_mask_blend_ps(is_nan, xc, _mm512_setzero_ps());
    const __m512 n = _mm512_roundscale_ps(
        _mm512_mul_ps(xc, _mm512_set1_ps(1.4426950408889634f)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r1 = _mm512_sub_ps(xc, _mm512_mul_ps(n, _mm512_set1_ps(0.693145751953125f)));
    const __m512 r = _mm512_sub_ps(r1, _mm512_mul_ps(n, _mm512_set1_ps(1.428606765330187045e-6f)));
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_add_ps(_mm512_mul_ps(p, r), _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_add_ps(_mm512_mul_ps(p, r), _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_add_ps(_mm512_mul_ps(p, r), _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_add_ps(_mm512_mul_ps(p, r), _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_add_ps(_mm512_mul_ps(p, r), _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_add_ps(_mm512_mul_ps(p, _mm512_mul_ps(r, r)), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    const __m512i ni = _mm512_cvttps_epi32(n);
    const __m512i n1 = _mm512_srai_epi32(ni, 1);
    const __m512i n2 = _mm512_sub_epi32(ni, n1);
    const __m512i c127 = _mm512_set1_epi32(127);
    const __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(n1, c127), 23));
    const __m512 s2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(n2, c127), 23));
    __m512 res = _mm512_mul_ps(_mm512_mul_ps(p, s1), s2);
    res = _mm512_mask_blend_ps(under, res, _mm512_setzero_ps());
    res = _mm512_mask_blend_ps(over, res, _mm512_set1_ps(std::numeric_limits<float>::infinity()));
    return {_mm512_mask_blend_ps(is_nan, res, x.v)};
  }

  static inline SimdF32 fast_tanh(SimdF32 x) {
    const __mmask16 is_nan = _mm512_cmp_ps_mask(x.v, x.v, _CMP_UNORD_Q);
    const __m512i sign = _mm512_and_si512(_mm512_castps_si512(x.v), _mm512_set1_epi32(static_cast<int>(0x80000000U)));
    const __m512 ax = abs(x).v;
    const __m512 z = _mm512_mul_ps(ax, ax);
    __m512 p = _mm512_set1_ps(-5.70498872745e-3f);
    p = _mm512_add_ps(_mm512_mul_ps(p, z), _mm512_set1_ps(2.06390887954e-2f));
    p = _mm512_sub_ps(_mm512_mul_ps(p, z), _mm512_set1_ps(5.37397155531e-2f));
    p = _mm512_add_ps(_mm512_mul_ps(p, z), _mm512_set1_ps(1.33314422036e-1f));
    p = _mm512_sub_ps(_mm512_mul_ps(p, z), _mm512_set1_ps(3.33332819422e-1f));
    const __m512 small_val = _mm512_add_ps(ax, _mm512_mul_ps(ax, _mm512_mul_ps(z, p)));

    const __m512 ax_safe = _mm512_min_ps(_mm512_mask_blend_ps(is_nan, ax, _mm512_set1_ps(1.0f)), _mm512_set1_ps(9.010913f));
    const __m512 e2x = fast_exp({_mm512_mul_ps(_mm512_set1_ps(2.0f), ax_safe)}).v;
    const __m512 med_val = _mm512_sub_ps(
        _mm512_set1_ps(1.0f),
        _mm512_div_ps(_mm512_set1_ps(2.0f), _mm512_add_ps(e2x, _mm512_set1_ps(1.0f))));

    const __mmask16 use_small = _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0.625f), _CMP_LE_OQ);
    const __mmask16 use_sat = _mm512_cmp_ps_mask(ax, _mm512_set1_ps(9.010913f), _CMP_GT_OQ);
    __m512 mag = _mm512_mask_blend_ps(use_small, med_val, small_val);
    mag = _mm512_mask_blend_ps(use_sat, mag, _mm512_set1_ps(1.0f));
    const __m512 signed_res = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(mag), sign));
    return {_mm512_mask_blend_ps(is_nan, signed_res, x.v)};
  }

  static inline float reduce_sum(SimdF32 a) {
    const __m256 lo256 = _mm512_castps512_ps256(a.v);
    const __m256 hi256 = _mm256_castsi256_ps(_mm512_extracti64x4_epi64(_mm512_castps_si512(a.v), 1));
    const __m256 s256 = _mm256_add_ps(lo256, hi256);
    const __m128 lo128 = _mm256_castps256_ps128(s256);
    const __m128 hi128 = _mm256_extractf128_ps(s256, 1);
    const __m128 s128 = _mm_add_ps(lo128, hi128);
    const __m128 shuf = _mm_movehdup_ps(s128);
    const __m128 sums = _mm_add_ps(s128, shuf);
    return _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
  }
};

#elif defined(__AVX2__)

struct SimdF32 {
  static constexpr int64_t kWidth = 8;
  __m256 v;

  static inline SimdF32 splat(float x) { return {_mm256_set1_ps(x)}; }
  static inline SimdF32 load(const float* p) { return {_mm256_loadu_ps(p)}; }
  static inline void store(float* p, SimdF32 a) { _mm256_storeu_ps(p, a.v); }
  static inline SimdF32 add(SimdF32 a, SimdF32 b) { return {_mm256_add_ps(a.v, b.v)}; }
  static inline SimdF32 sub(SimdF32 a, SimdF32 b) { return {_mm256_sub_ps(a.v, b.v)}; }
  static inline SimdF32 mul(SimdF32 a, SimdF32 b) { return {_mm256_mul_ps(a.v, b.v)}; }
  static inline SimdF32 div(SimdF32 a, SimdF32 b) { return {_mm256_div_ps(a.v, b.v)}; }
  static inline SimdF32 min(SimdF32 a, SimdF32 b) { return {_mm256_min_ps(a.v, b.v)}; }
  static inline SimdF32 max(SimdF32 a, SimdF32 b) { return {_mm256_max_ps(a.v, b.v)}; }
  static inline SimdF32 abs(SimdF32 a) {
    return {_mm256_andnot_ps(_mm256_set1_ps(-0.0f), a.v)};
  }

  template <typename scalar_t>
  static inline SimdF32 load_as_f32(const scalar_t* ptr) {
    if constexpr (std::is_same_v<scalar_t, float>) {
      return {_mm256_loadu_ps(ptr)};
    } else if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
      const __m256i wide = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16);
      return {_mm256_castsi256_ps(wide)};
    } else if constexpr (std::is_same_v<scalar_t, at::Half>) {
#if defined(__F16C__)
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
      return {_mm256_cvtph_ps(raw)};
#else
      alignas(32) float tmp[8];
      for (int k = 0; k < 8; ++k) tmp[k] = static_cast<float>(ptr[k]);
      return {_mm256_load_ps(tmp)};
#endif
    } else {
      alignas(32) float tmp[8];
      for (int k = 0; k < 8; ++k) tmp[k] = static_cast<float>(ptr[k]);
      return {_mm256_load_ps(tmp)};
    }
  }

  static inline SimdF32 round_bf16(SimdF32 a) {
    const __m256i u = _mm256_castps_si256(a.v);
    const __m256i abs_u = _mm256_and_si256(u, _mm256_set1_epi32(0x7fffffff));
    const __m256i is_nan = _mm256_cmpgt_epi32(abs_u, _mm256_set1_epi32(0x7f800000));
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x00007fff), lsb);
    const __m256i mask_hi = _mm256_set1_epi32(static_cast<int>(0xffff0000U));
    const __m256i rounded = _mm256_and_si256(_mm256_add_epi32(u, bias), mask_hi);
    const __m256i nan_val = _mm256_and_si256(_mm256_or_si256(u, _mm256_set1_epi32(0x00400000)), mask_hi);
    return {_mm256_castsi256_ps(_mm256_blendv_epi8(rounded, nan_val, is_nan))};
  }

  static inline SimdF32 round_fp16(SimdF32 a) {
#if defined(__F16C__)
    return {_mm256_cvtph_ps(_mm256_cvtps_ph(a.v, _MM_FROUND_TO_NEAREST_INT))};
#else
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, a.v);
    for (int k = 0; k < 8; ++k) tmp[k] = static_cast<float>(at::Half(tmp[k]));
    return {_mm256_load_ps(tmp)};
#endif
  }

  static inline SimdF32 round_operand(SimdF32 a, at::ScalarType dtype) {
    if (dtype == at::kBFloat16) return round_bf16(a);
    if (dtype == at::kHalf) return round_fp16(a);
    return a;
  }

  static inline SimdF32 fast_exp(SimdF32 x) {
    const __m256 min_x = _mm256_set1_ps(-88.3762626647949f);
    const __m256 max_x = _mm256_set1_ps(88.72283905206835f);
    const __m256 is_nan = _mm256_cmp_ps(x.v, x.v, _CMP_UNORD_Q);
    const __m256 under = _mm256_cmp_ps(x.v, min_x, _CMP_LT_OQ);
    const __m256 over = _mm256_cmp_ps(x.v, max_x, _CMP_GT_OQ);
    __m256 xc = _mm256_blendv_ps(x.v, _mm256_setzero_ps(), is_nan);
    xc = _mm256_max_ps(_mm256_min_ps(xc, max_x), min_x);
    const __m256 n = _mm256_round_ps(
        _mm256_mul_ps(xc, _mm256_set1_ps(1.4426950408889634f)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r1 = _mm256_sub_ps(xc, _mm256_mul_ps(n, _mm256_set1_ps(0.693145751953125f)));
    const __m256 r = _mm256_sub_ps(r1, _mm256_mul_ps(n, _mm256_set1_ps(1.428606765330187045e-6f)));
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_add_ps(_mm256_mul_ps(p, _mm256_mul_ps(r, r)), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i ni = _mm256_cvttps_epi32(n);
    const __m256i n1 = _mm256_srai_epi32(ni, 1);
    const __m256i n2 = _mm256_sub_epi32(ni, n1);
    const __m256i c127 = _mm256_set1_epi32(127);
    const __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n1, c127), 23));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n2, c127), 23));
    __m256 res = _mm256_mul_ps(_mm256_mul_ps(p, s1), s2);
    res = _mm256_blendv_ps(res, _mm256_setzero_ps(), under);
    res = _mm256_blendv_ps(res, _mm256_set1_ps(std::numeric_limits<float>::infinity()), over);
    return {_mm256_blendv_ps(res, x.v, is_nan)};
  }

  static inline SimdF32 fast_tanh(SimdF32 x) {
    const __m256 is_nan = _mm256_cmp_ps(x.v, x.v, _CMP_UNORD_Q);
    const __m256 sign = _mm256_and_ps(x.v, _mm256_set1_ps(-0.0f));
    const __m256 ax = abs(x).v;
    const __m256 z = _mm256_mul_ps(ax, ax);
    __m256 p = _mm256_set1_ps(-5.70498872745e-3f);
    p = _mm256_add_ps(_mm256_mul_ps(p, z), _mm256_set1_ps(2.06390887954e-2f));
    p = _mm256_sub_ps(_mm256_mul_ps(p, z), _mm256_set1_ps(5.37397155531e-2f));
    p = _mm256_add_ps(_mm256_mul_ps(p, z), _mm256_set1_ps(1.33314422036e-1f));
    p = _mm256_sub_ps(_mm256_mul_ps(p, z), _mm256_set1_ps(3.33332819422e-1f));
    const __m256 small_val = _mm256_add_ps(ax, _mm256_mul_ps(ax, _mm256_mul_ps(z, p)));

    const __m256 ax_safe = _mm256_min_ps(_mm256_blendv_ps(ax, _mm256_set1_ps(1.0f), is_nan), _mm256_set1_ps(9.010913f));
    const __m256 e2x = fast_exp({_mm256_mul_ps(_mm256_set1_ps(2.0f), ax_safe)}).v;
    const __m256 med_val = _mm256_sub_ps(
        _mm256_set1_ps(1.0f),
        _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e2x, _mm256_set1_ps(1.0f))));

    const __m256 use_small = _mm256_cmp_ps(ax, _mm256_set1_ps(0.625f), _CMP_LE_OQ);
    const __m256 use_sat = _mm256_cmp_ps(ax, _mm256_set1_ps(9.010913f), _CMP_GT_OQ);
    __m256 mag = _mm256_blendv_ps(med_val, small_val, use_small);
    mag = _mm256_blendv_ps(mag, _mm256_set1_ps(1.0f), use_sat);
    const __m256 signed_res = _mm256_or_ps(mag, sign);
    return {_mm256_blendv_ps(signed_res, x.v, is_nan)};
  }

  static inline float reduce_sum(SimdF32 a) {
    const __m128 lo = _mm256_castps256_ps128(a.v);
    const __m128 hi = _mm256_extractf128_ps(a.v, 1);
    const __m128 s = _mm_add_ps(lo, hi);
    const __m128 shuf = _mm_movehdup_ps(s);
    const __m128 sums = _mm_add_ps(s, shuf);
    return _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
  }
};

#elif defined(__aarch64__) || defined(_M_ARM64)

struct SimdF32 {
  static constexpr int64_t kWidth = 4;
  float32x4_t v;

  static inline SimdF32 splat(float x) { return {vdupq_n_f32(x)}; }
  static inline SimdF32 load(const float* p) { return {vld1q_f32(p)}; }
  static inline void store(float* p, SimdF32 a) { vst1q_f32(p, a.v); }
  static inline SimdF32 add(SimdF32 a, SimdF32 b) { return {vaddq_f32(a.v, b.v)}; }
  static inline SimdF32 sub(SimdF32 a, SimdF32 b) { return {vsubq_f32(a.v, b.v)}; }
  static inline SimdF32 mul(SimdF32 a, SimdF32 b) { return {vmulq_f32(a.v, b.v)}; }
  static inline SimdF32 div(SimdF32 a, SimdF32 b) { return {vdivq_f32(a.v, b.v)}; }
  static inline SimdF32 min(SimdF32 a, SimdF32 b) { return {vminq_f32(a.v, b.v)}; }
  static inline SimdF32 max(SimdF32 a, SimdF32 b) { return {vmaxq_f32(a.v, b.v)}; }
  static inline SimdF32 abs(SimdF32 a) { return {vabsq_f32(a.v)}; }

  template <typename scalar_t>
  static inline SimdF32 load_as_f32(const scalar_t* ptr) {
    if constexpr (std::is_same_v<scalar_t, float>) {
      return {vld1q_f32(ptr)};
    } else if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
      const uint16x4_t raw = vld1_u16(reinterpret_cast<const uint16_t*>(ptr));
      return {vreinterpretq_f32_u32(vshll_n_u16(raw, 16))};
    } else if constexpr (std::is_same_v<scalar_t, at::Half>) {
      const uint16x4_t raw = vld1_u16(reinterpret_cast<const uint16_t*>(ptr));
      return {vcvt_f32_f16(vreinterpret_f16_u16(raw))};
    } else {
      alignas(16) float tmp[4];
      for (int k = 0; k < 4; ++k) tmp[k] = static_cast<float>(ptr[k]);
      return {vld1q_f32(tmp)};
    }
  }

  static inline SimdF32 round_bf16(SimdF32 a) {
    const uint32x4_t u = vreinterpretq_u32_f32(a.v);
    const uint32x4_t abs_u = vandq_u32(u, vdupq_n_u32(0x7fffffffU));
    const uint32x4_t is_nan = vcgtq_u32(abs_u, vdupq_n_u32(0x7f800000U));
    const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1U));
    const uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x00007fffU), lsb);
    const uint32x4_t rounded = vandq_u32(vaddq_u32(u, bias), vdupq_n_u32(0xffff0000U));
    const uint32x4_t nan_val = vandq_u32(vorrq_u32(u, vdupq_n_u32(0x00400000U)), vdupq_n_u32(0xffff0000U));
    return {vreinterpretq_f32_u32(vbslq_u32(is_nan, nan_val, rounded))};
  }

  static inline SimdF32 round_fp16(SimdF32 a) {
    return {vcvt_f32_f16(vcvt_f16_f32(a.v))};
  }

  static inline SimdF32 round_operand(SimdF32 a, at::ScalarType dtype) {
    if (dtype == at::kBFloat16) return round_bf16(a);
    if (dtype == at::kHalf) return round_fp16(a);
    return a;
  }

  static inline SimdF32 fast_exp(SimdF32 x) {
    const float32x4_t min_x = vdupq_n_f32(-88.3762626647949f);
    const float32x4_t max_x = vdupq_n_f32(88.72283905206835f);
    const uint32x4_t under = vcltq_f32(x.v, min_x);
    const uint32x4_t over = vcgtq_f32(x.v, max_x);
    const uint32x4_t is_nan = vmvnq_u32(vceqq_f32(x.v, x.v));
    float32x4_t xc = vmaxq_f32(vminq_f32(x.v, max_x), min_x);
    xc = vbslq_f32(is_nan, vdupq_n_f32(0.0f), xc);
    const float32x4_t n = vrndnq_f32(vmulq_f32(xc, vdupq_n_f32(1.4426950408889634f)));
    const float32x4_t r1 = vsubq_f32(xc, vmulq_f32(n, vdupq_n_f32(0.693145751953125f)));
    const float32x4_t r = vsubq_f32(r1, vmulq_f32(n, vdupq_n_f32(1.428606765330187045e-6f)));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(1.3981999507e-3f));
    p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(8.3334519073e-3f));
    p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(4.1665795894e-2f));
    p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(1.6666665459e-1f));
    p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(5.0000001201e-1f));
    p = vaddq_f32(vmulq_f32(p, vmulq_f32(r, r)), vaddq_f32(r, vdupq_n_f32(1.0f)));
    const int32x4_t ni = vcvtq_s32_f32(n);
    const int32x4_t n1 = vshrq_n_s32(ni, 1);
    const int32x4_t n2 = vsubq_s32(ni, n1);
    const int32x4_t c127 = vdupq_n_s32(127);
    const float32x4_t s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n1, c127), 23));
    const float32x4_t s2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n2, c127), 23));
    float32x4_t res = vmulq_f32(vmulq_f32(p, s1), s2);
    res = vbslq_f32(under, vdupq_n_f32(0.0f), res);
    res = vbslq_f32(over, vdupq_n_f32(std::numeric_limits<float>::infinity()), res);
    return {vbslq_f32(is_nan, x.v, res)};
  }

  static inline SimdF32 fast_tanh(SimdF32 x) {
    const uint32x4_t is_nan = vmvnq_u32(vceqq_f32(x.v, x.v));
    const uint32x4_t sign = vandq_u32(vreinterpretq_u32_f32(x.v), vdupq_n_u32(0x80000000U));
    const float32x4_t ax = vabsq_f32(x.v);
    const float32x4_t z = vmulq_f32(ax, ax);
    float32x4_t p = vdupq_n_f32(-5.70498872745e-3f);
    p = vaddq_f32(vmulq_f32(p, z), vdupq_n_f32(2.06390887954e-2f));
    p = vsubq_f32(vmulq_f32(p, z), vdupq_n_f32(5.37397155531e-2f));
    p = vaddq_f32(vmulq_f32(p, z), vdupq_n_f32(1.33314422036e-1f));
    p = vsubq_f32(vmulq_f32(p, z), vdupq_n_f32(3.33332819422e-1f));
    const float32x4_t small_val = vaddq_f32(ax, vmulq_f32(ax, vmulq_f32(z, p)));

    const float32x4_t ax_clamped = vminq_f32(vbslq_f32(is_nan, vdupq_n_f32(1.0f), ax), vdupq_n_f32(9.010913f));
    const float32x4_t e2x = fast_exp({vmulq_f32(vdupq_n_f32(2.0f), ax_clamped)}).v;
    const float32x4_t med_val = vsubq_f32(
        vdupq_n_f32(1.0f),
        vdivq_f32(vdupq_n_f32(2.0f), vaddq_f32(e2x, vdupq_n_f32(1.0f))));

    const uint32x4_t use_small = vcleq_f32(ax, vdupq_n_f32(0.625f));
    const uint32x4_t use_sat = vcgtq_f32(ax, vdupq_n_f32(9.010913f));
    float32x4_t mag = vbslq_f32(use_small, small_val, med_val);
    mag = vbslq_f32(use_sat, vdupq_n_f32(1.0f), mag);
    const float32x4_t signed_res = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(mag), sign));
    return {vbslq_f32(is_nan, x.v, signed_res)};
  }

  static inline float reduce_sum(SimdF32 a) {
    const float32x2_t s = vpadd_f32(vget_low_f32(a.v), vget_high_f32(a.v));
    return vget_lane_f32(s, 0) + vget_lane_f32(s, 1);
  }
};

#else

struct SimdF32 {
  static constexpr int64_t kWidth = 8;
  alignas(32) float v[8];

  static inline SimdF32 splat(float x) {
    SimdF32 r;
    for (int k = 0; k < 8; ++k) r.v[k] = x;
    return r;
  }
  static inline SimdF32 load(const float* p) {
    SimdF32 r;
    for (int k = 0; k < 8; ++k) r.v[k] = p[k];
    return r;
  }
  static inline void store(float* p, const SimdF32& a) {
    for (int k = 0; k < 8; ++k) p[k] = a.v[k];
  }
  static inline SimdF32 add(const SimdF32& a, const SimdF32& b) {
    SimdF32 r;
    for (int k = 0; k < 8; ++k) r.v[k] = a.v[k] + b.v[k];
    return r;
  }
  static inline SimdF32 sub(const SimdF32& a, const SimdF32& b) {
    SimdF32 r;
    for (int k = 0; k < 8; ++k) r.v[k] = a.v[k] - b.v[k];
    return r;
  }
  static inline SimdF32 mul(const SimdF32& a, const SimdF32& b) {
    SimdF32 r;
    for (int k = 0; k < 8; ++k) r.v[k] = a.v[k] * b.v[k];
    return r;
  }
  static inline SimdF32 div(const SimdF32& a, const SimdF32& b) {
    SimdF32 r;
    for (int k = 0; k < 8; ++k) r.v[k] = a.v[k] / b.v[k];
    return r;
  }
  static inline SimdF32 min(const SimdF32& a, const SimdF32& b) {
    SimdF32 r;
    for (int k = 0; k < 8; ++k) r.v[k] = std::min(a.v[k], b.v[k]);
    return r;
  }
  static inline SimdF32 max(const SimdF32& a, const SimdF32& b) {
    SimdF32 r;
    for (int k = 0; k < 8; ++k) r.v[k] = std::max(a.v[k], b.v[k]);
    return r;
  }
  static inline SimdF32 abs(const SimdF32& a) {
    SimdF32 r;
    for (int k = 0; k < 8; ++k) r.v[k] = std::fabs(a.v[k]);
    return r;
  }

  template <typename scalar_t>
  static inline SimdF32 load_as_f32(const scalar_t* ptr) {
    SimdF32 r;
    for (int k = 0; k < 8; ++k) r.v[k] = static_cast<float>(ptr[k]);
    return r;
  }

  static inline SimdF32 round_operand(const SimdF32& a, at::ScalarType dtype) {
    SimdF32 r;
    for (int k = 0; k < 8; ++k) r.v[k] = round_core_operand(a.v[k], dtype);
    return r;
  }

  static inline SimdF32 fast_exp(const SimdF32& x) {
    SimdF32 r;
    for (int k = 0; k < 8; ++k) r.v[k] = fast_expf(x.v[k]);
    return r;
  }

  static inline SimdF32 fast_tanh(const SimdF32& x) {
    SimdF32 r;
    for (int k = 0; k < 8; ++k) r.v[k] = fast_tanhf(x.v[k]);
    return r;
  }

  static inline float reduce_sum(const SimdF32& a) {
    return ((a.v[0] + a.v[1]) + (a.v[2] + a.v[3])) + ((a.v[4] + a.v[5]) + (a.v[6] + a.v[7]));
  }
};

#endif

// Dot product with deterministic SIMD reduction across AVX-512, AVX2, NEON, and portable CPUs.
inline float dot8(const float* __restrict__ a, const float* __restrict__ b, int64_t n) {
  constexpr int64_t W = SimdF32::kWidth;
  int64_t j = 0;
  if constexpr (W == 4) {
    SimdF32 acc0 = SimdF32::splat(0.0f);
    SimdF32 acc1 = SimdF32::splat(0.0f);
    for (; j + 8 <= n; j += 8) {
      acc0 = SimdF32::add(acc0, SimdF32::mul(SimdF32::load(a + j), SimdF32::load(b + j)));
      acc1 = SimdF32::add(acc1, SimdF32::mul(SimdF32::load(a + j + 4), SimdF32::load(b + j + 4)));
    }
    float sum = SimdF32::reduce_sum(acc0) + SimdF32::reduce_sum(acc1);
    for (; j < n; ++j) sum += a[j] * b[j];
    return sum;
  } else {
    SimdF32 acc = SimdF32::splat(0.0f);
    for (; j + W <= n; j += W) {
      acc = SimdF32::add(acc, SimdF32::mul(SimdF32::load(a + j), SimdF32::load(b + j)));
    }
    float sum = SimdF32::reduce_sum(acc);
    for (; j < n; ++j) sum += a[j] * b[j];
    return sum;
  }
}

// [ug; ay] = [Ug; A] @ y, reading GAT = [Ug; A]^T stored row-major (H, 2H).
// Every output accumulates its terms in the same j order, as a product then an
// add, exactly as the row dot product it replaces (bitwise identical under
// -ffp-contract=off). The inner loops run across independent outputs instead
// of reducing across j, so the compiler vectorizes them.
inline void recurrent_matvec(const float* __restrict__ GAT, const float* __restrict__ y,
                             float* __restrict__ ug, float* __restrict__ ay, int64_t H) {
  for (int64_t i = 0; i < H; ++i) { ug[i] = 0.0f; ay[i] = 0.0f; }
  for (int64_t j = 0; j < H; ++j) {
    const float yj = y[j];
    const float* __restrict__ row = GAT + j * 2 * H;
    for (int64_t i = 0; i < H; ++i) ug[i] += row[i] * yj;
    for (int64_t i = 0; i < H; ++i) ay[i] += row[H + i] * yj;
  }
}

// Lane-blocked recurrent matvec: loads each weight row of GAT [H, 2H] ONCE from
// DRAM/L2 into L1 cache and applies it to all nb lanes (nb <= 8). Per-output
// summation order over j = 0..H-1 is unchanged -> bitwise identical under
// -ffp-contract=off, while cutting weight bandwidth by up to 8x.
template <typename scalar_t>
inline void recurrent_matvec_blocked(const scalar_t* __restrict__ GAT,
                                     const float* __restrict__ y_blk,
                                     scalar_t* __restrict__ ug_blk,
                                     scalar_t* __restrict__ ay_blk,
                                     int64_t nb, int64_t H) {
  for (int64_t k = 0; k < nb * H; ++k) {
    ug_blk[k] = 0.0f;
    ay_blk[k] = 0.0f;
  }
  for (int64_t j = 0; j < H; ++j) {
    const scalar_t* __restrict__ row_ug = GAT + j * 2 * H;
    const scalar_t* __restrict__ row_ay = row_ug + H;
    for (int64_t k = 0; k < nb; ++k) {
      const scalar_t yj = y_blk[k * H + j];
      scalar_t* __restrict__ ug = ug_blk + k * H;
      scalar_t* __restrict__ ay = ay_blk + k * H;
      for (int64_t i = 0; i < H; ++i) ug[i] += row_ug[i] * yj;
      for (int64_t i = 0; i < H; ++i) ay[i] += row_ay[i] * yj;
    }
  }
}

template <typename scalar_t>
void recurrent_matvec_adjoint(const scalar_t* weights, const float* gate, const float* expression,
                              scalar_t* output, int64_t lanes, int64_t hidden) {
  for (int64_t i = 0; i < hidden; ++i) {
    const scalar_t* gate_row = weights + i * hidden;
    const scalar_t* expression_row = weights + (hidden + i) * hidden;
    for (int64_t k = 0; k < lanes; ++k) {
      const scalar_t dg = gate[k * hidden + i];
      const scalar_t de = expression[k * hidden + i];
      scalar_t* dy = output + k * hidden;
      for (int64_t j = 0; j < hidden; ++j) dy[j] += gate_row[j] * dg + expression_row[j] * de;
    }
  }
}

template <typename scalar_t>
void linrec_forward_impl(
    const scalar_t* ap, const scalar_t* gp, const scalar_t* yp, scalar_t* op,
    int64_t B, int64_t T, int64_t H) {
  using compute_t = at::opmath_type<scalar_t>;
  if (B == 0 || T == 0 || H == 0) return;
  constexpr int64_t BH = 64;
  const int64_t nh = (H + BH - 1) / BH;
  at::parallel_for(0, B * nh, 1, [&](int64_t task0, int64_t task1) {
    compute_t carry[BH];
    for (int64_t task = task0; task < task1; ++task) {
      const int64_t bi = task / nh;
      const int64_t h0 = (task % nh) * BH;
      const int64_t h1 = std::min<int64_t>(h0 + BH, H);
      const int64_t w = h1 - h0;
      for (int64_t k = 0; k < w; ++k) carry[k] = static_cast<compute_t>(yp[bi * H + h0 + k]);
      for (int64_t t = 0; t < T; ++t) {
        const int64_t off = (bi * T + t) * H + h0;
        for (int64_t k = 0; k < w; ++k) {
          carry[k] = static_cast<compute_t>(ap[off + k]) * carry[k] + static_cast<compute_t>(gp[off + k]);
          op[off + k] = static_cast<scalar_t>(carry[k]);
        }
      }
    }
  });
}

template <typename scalar_t>
void linrec_backward_impl(
    const scalar_t* ap, const scalar_t* gp, const scalar_t* yp, const scalar_t* gyp,
    scalar_t* dap, scalar_t* dgp, scalar_t* dyp,
    int64_t B, int64_t T, int64_t H) {
  using compute_t = at::opmath_type<scalar_t>;
  if (B == 0 || T == 0 || H == 0) return;
  constexpr int64_t BH = 64;
  constexpr int64_t CL = 256;
  const int64_t nh = (H + BH - 1) / BH;
  const int64_t nc = (T + CL - 1) / CL;
  at::parallel_for(0, B * nh, 1, [&](int64_t task0, int64_t task1) {
    // Checkpoint carry every CL=256 steps instead of allocating [T * H] per lane:
    // peak scratch per worker is CL * BH * 4 = 64 KB (fits in L1/L2 cache!).
    std::vector<compute_t> ckpt(nc * BH);
    std::vector<compute_t> yprev_chunk(CL * BH);
    compute_t carry_fwd[BH];
    compute_t carry_bwd[BH];
    for (int64_t task = task0; task < task1; ++task) {
      const int64_t bi = task / nh;
      const int64_t h0 = (task % nh) * BH;
      const int64_t h1 = std::min<int64_t>(h0 + BH, H);
      const int64_t w = h1 - h0;
      for (int64_t k = 0; k < w; ++k) carry_fwd[k] = static_cast<compute_t>(yp[bi * H + h0 + k]);
      for (int64_t ch = 0; ch < nc; ++ch) {
        for (int64_t k = 0; k < w; ++k) ckpt[ch * BH + k] = carry_fwd[k];
        const int64_t t0 = ch * CL;
        const int64_t t1 = std::min<int64_t>(t0 + CL, T);
        for (int64_t t = t0; t < t1; ++t) {
          const int64_t off = (bi * T + t) * H + h0;
          for (int64_t k = 0; k < w; ++k) {
            carry_fwd[k] = static_cast<compute_t>(ap[off + k]) * carry_fwd[k] + static_cast<compute_t>(gp[off + k]);
          }
        }
      }
      for (int64_t k = 0; k < w; ++k) carry_bwd[k] = 0.0f;
      for (int64_t ch = nc - 1; ch >= 0; --ch) {
        const int64_t t0 = ch * CL;
        const int64_t t1 = std::min<int64_t>(t0 + CL, T);
        for (int64_t k = 0; k < w; ++k) carry_fwd[k] = ckpt[ch * BH + k];
        for (int64_t t = t0; t < t1; ++t) {
          const int64_t off = (bi * T + t) * H + h0;
          for (int64_t k = 0; k < w; ++k) {
            yprev_chunk[(t - t0) * BH + k] = carry_fwd[k];
            carry_fwd[k] = static_cast<compute_t>(ap[off + k]) * carry_fwd[k] + static_cast<compute_t>(gp[off + k]);
          }
        }
        for (int64_t t = t1 - 1; t >= t0; --t) {
          const int64_t off = (bi * T + t) * H + h0;
          for (int64_t k = 0; k < w; ++k) {
            const compute_t a_next = (t + 1 < T) ? static_cast<compute_t>(ap[(bi * T + t + 1) * H + h0 + k]) : 0.0f;
            const compute_t c = static_cast<compute_t>(gyp[off + k]) + a_next * carry_bwd[k];
            dgp[off + k] = static_cast<scalar_t>(c);
            dap[off + k] = static_cast<scalar_t>(c * yprev_chunk[(t - t0) * BH + k]);
            carry_bwd[k] = c;
          }
        }
      }
      for (int64_t k = 0; k < w; ++k) {
        dyp[bi * H + h0 + k] = static_cast<scalar_t>(static_cast<compute_t>(ap[bi * T * H + h0 + k]) * carry_bwd[k]);
      }
    }
  });
}

}  // namespace


std::vector<torch::Tensor> dabsn_core_scan_fwd_train_t(
    torch::Tensor Wx, torch::Tensor Wgx, torch::Tensor GA_w,
    torch::Tensor beta, torch::Tensor log_kappa, torch::Tensor logit_recover,
    torch::Tensor k_s, torch::Tensor k_y, torch::Tensor k_b, torch::Tensor k_n, torch::Tensor k_bias,
    torch::Tensor r_s, torch::Tensor r_y, torch::Tensor r_b, torch::Tensor r_n, torch::Tensor r_bias,
    torch::Tensor logit_c_decay, torch::Tensor k_c, torch::Tensor r_c,
    torch::Tensor initial_b, torch::Tensor initial_e, torch::Tensor initial_c,
    double gate_alpha_d, double lam_d, double c_suppress_d, torch::Tensor GA_t,
    bool save_training_tape);

std::vector<torch::Tensor> dabsn_core_scan_cpu(
    torch::Tensor Wx, torch::Tensor Wgx, torch::Tensor GA_w,   // GA_w=(2H,H): [Ug;A]
    torch::Tensor beta, torch::Tensor log_kappa, torch::Tensor logit_recover,
    torch::Tensor k_s, torch::Tensor k_y, torch::Tensor k_b, torch::Tensor k_n, torch::Tensor k_bias,
    torch::Tensor r_s, torch::Tensor r_y, torch::Tensor r_b, torch::Tensor r_n, torch::Tensor r_bias,
    torch::Tensor logit_c_decay, torch::Tensor k_c, torch::Tensor r_c,
    torch::Tensor initial_b, torch::Tensor initial_e, torch::Tensor initial_c,
    double gate_alpha_d, double lam_d, double c_suppress_d) {
  auto out = dabsn_core_scan_fwd_train_t(
      Wx, Wgx, GA_w.to(torch::kFloat32), beta, log_kappa, logit_recover,
      k_s, k_y, k_b, k_n, k_bias, r_s, r_y, r_b, r_n, r_bias,
      logit_c_decay, k_c, r_c, initial_b, initial_e, initial_c,
      gate_alpha_d, lam_d, c_suppress_d, torch::Tensor(), false);
  return {out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[9], out[10], out[11]};
}

// The native read also accepts an allowed-prefix length per query in place of
// each dense mask. This is exact for a time-ordered, front-packed bank.
class ReadMask {
 public:
  ReadMask(const torch::Tensor& mask, int64_t width)
      : width_(width),
        dense_(mask.scalar_type() == torch::kBool ? mask.data_ptr<bool>() : nullptr),
        prefix_(dense_ == nullptr ? mask.data_ptr<int64_t>() : nullptr) {}

  bool any(int64_t row, int64_t start, int64_t size) const {
    if (prefix_) return prefix_[row] > start;
    const bool* begin = dense_ + row * width_ + start;
    return std::find(begin, begin + size, true) != begin + size;
  }

  const bool* slice(int64_t row, int64_t start, int64_t size, bool* scratch) const {
    if (!prefix_) return dense_ + row * width_ + start;
    const int64_t allowed = std::clamp(prefix_[row] - start, int64_t{0}, size);
    std::fill(scratch, scratch + allowed, true);
    std::fill(scratch + allowed, scratch + size, false);
    return scratch;
  }

 private:
  int64_t width_;
  const bool* dense_;
  const int64_t* prefix_;
};

template <typename scalar_t>
torch::Tensor three_way_read_cpu_impl(
    torch::Tensor q, torch::Tensor kb, torch::Tensor wb, torch::Tensor wb_next,
    torch::Tensor cocktail, torch::Tensor cb,
    torch::Tensor key_bias_g, torch::Tensor adm_g,
    torch::Tensor allow, torch::Tensor induct_allow,
    torch::Tensor has_elig, torch::Tensor induct_elig,
    double scale_d, double cocktail_gain_d,
    double short_gain_d, double pad_gain_d, double induct_gain_d) {

  q = q.contiguous();
  kb = kb.contiguous();
  wb = wb.contiguous();
  wb_next = wb_next.contiguous();
  cocktail = cocktail.contiguous();
  cb = cb.contiguous();
  key_bias_g = key_bias_g.contiguous();
  adm_g = adm_g.contiguous();
  allow = allow.contiguous();
  induct_allow = induct_allow.contiguous();
  has_elig = has_elig.contiguous();
  induct_elig = induct_elig.contiguous();

  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  const int64_t N = kb.size(1);
  const int64_t C = cocktail.size(2);

  auto opts = q.options();
  torch::Tensor out = torch::zeros({B, T, H}, opts);

  const scalar_t* qp = q.data_ptr<scalar_t>();
  const scalar_t* kbp = kb.data_ptr<scalar_t>();
  const scalar_t* wbp = wb.data_ptr<scalar_t>();
  const scalar_t* wnp = wb_next.data_ptr<scalar_t>();
  const scalar_t* cp = cocktail.data_ptr<scalar_t>();
  const scalar_t* cbp = cb.data_ptr<scalar_t>();
  const scalar_t* kbg = key_bias_g.data_ptr<scalar_t>();
  const scalar_t* adm = adm_g.data_ptr<scalar_t>();
  const ReadMask allow_mask(allow, N), induct_mask(induct_allow, N);
  const bool* eligp = has_elig.data_ptr<bool>();
  const bool* ieligp = induct_elig.data_ptr<bool>();
  scalar_t* op = out.data_ptr<scalar_t>();

  const scalar_t scale = static_cast<scalar_t>(scale_d);
  const scalar_t cocktail_gain = static_cast<scalar_t>(cocktail_gain_d);
  const scalar_t short_gain = static_cast<scalar_t>(short_gain_d);
  const scalar_t pad_gain = static_cast<scalar_t>(pad_gain_d);
  const scalar_t induct_gain = static_cast<scalar_t>(induct_gain_d);
  const scalar_t neg_inf = -std::numeric_limits<scalar_t>::infinity();

  if (B == 0 || T == 0 || N == 0 || H == 0) return out;
  constexpr int64_t BM = 64;
  constexpr int64_t BN = 128;
  const int64_t nm = (T + BM - 1) / BM;

  // Score and value tiles are local to the worker. The caller supplies masks.
  at::parallel_for(0, B * nm, 1, [&](int64_t task0, int64_t task1) {
    // Intra-op workers do not inherit the caller's autograd mode.
    torch::NoGradGuard no_grad;
    auto raw_tile = torch::empty({BM, BN}, opts);
    auto cd_tile = torch::empty({BM, BN}, opts);
    auto ws_tile = torch::empty({BM, BN}, opts);
    auto wp_tile = torch::empty({BM, BN}, opts);
    auto wi_tile = torch::empty({BM, BN}, opts);
    auto acc_s = torch::empty({BM, H}, opts);
    auto acc_p = torch::empty({BM, H}, opts);
    auto acc_i = torch::empty({BM, H}, opts);
    scalar_t* rawp = raw_tile.data_ptr<scalar_t>();
    scalar_t* cdp = cd_tile.data_ptr<scalar_t>();
    scalar_t* wsp = ws_tile.data_ptr<scalar_t>();
    scalar_t* wpp = wp_tile.data_ptr<scalar_t>();
    scalar_t* wip = wi_tile.data_ptr<scalar_t>();
    scalar_t* asp = acc_s.data_ptr<scalar_t>();
    scalar_t* app = acc_p.data_ptr<scalar_t>();
    scalar_t* aip = acc_i.data_ptr<scalar_t>();
    scalar_t ms[BM], mp[BM], mi[BM], ls[BM], lp[BM], li[BM];

    for (int64_t task = task0; task < task1; ++task) {
      const int64_t bi = task / nm;
      const int64_t t0 = (task % nm) * BM;
      const int64_t t1 = std::min<int64_t>(t0 + BM, T);
      const int64_t bm = t1 - t0;

      bool tile_any = false;
      bool row_use_s[BM], row_use_p[BM], row_use_i[BM];
      for (int64_t r = 0; r < bm; ++r) {
        const int64_t ti = t0 + r;
        row_use_s[r] = eligp[bi * T + ti] && short_gain != 0.0f;
        row_use_p[r] = eligp[bi * T + ti] && pad_gain != 0.0f;
        row_use_i[r] = ieligp[bi * T + ti] && induct_gain != 0.0f;
        tile_any = tile_any || row_use_s[r] || row_use_p[r] || row_use_i[r];
        ms[r] = neg_inf; mp[r] = neg_inf; mi[r] = neg_inf;
        ls[r] = 0.0f; lp[r] = 0.0f; li[r] = 0.0f;
      }
      if (!tile_any) continue;

      acc_s.narrow(0, 0, bm).zero_();
      acc_p.narrow(0, 0, bm).zero_();
      acc_i.narrow(0, 0, bm).zero_();

      auto q_sub = q.select(0, bi).narrow(0, t0, bm);
      auto c_sub = cocktail.select(0, bi).narrow(0, t0, bm);
      auto kb_b = kb.select(0, bi);
      auto cb_b = cb.select(0, bi);
      auto wb_b = wb.select(0, bi);
      auto wn_b = wb_next.select(0, bi);

      for (int64_t n0 = 0; n0 < N; n0 += BN) {
        const int64_t bn = std::min<int64_t>(BN, N - n0);
        bool any_a = false, any_in = false;
        for (int64_t r = 0; r < bm; ++r) {
          const int64_t row = bi * T + t0 + r;
          any_a = any_a || ((row_use_s[r] || row_use_p[r]) && allow_mask.any(row, n0, bn));
          any_in = any_in || (row_use_i[r] && induct_mask.any(row, n0, bn));
          if (any_a && any_in) break;
        }
        if (!any_a && !any_in) continue;

        auto raw_sub = raw_tile.narrow(0, 0, bm).narrow(1, 0, bn);
        at::mm_out(raw_sub, q_sub, kb_b.narrow(0, n0, bn).transpose(0, 1));
        const int64_t rstride = raw_tile.stride(0);

        bool need_p = false;
        for (int64_t r = 0; r < bm; ++r) if (row_use_p[r]) { need_p = true; break; }
        if (any_a && need_p) {
          auto cd_sub = cd_tile.narrow(0, 0, bm).narrow(1, 0, bn);
          at::mm_out(cd_sub, c_sub, cb_b.narrow(0, n0, bn).transpose(0, 1));
        }

        const int64_t wstride = ws_tile.stride(0);
        bool blk_s = false, blk_p = false, blk_i = false;
        scalar_t s_buf[BN];
        const scalar_t* kbg_tile = kbg + bi * N + n0;
        const scalar_t* adm_tile = adm + bi * N + n0;
        for (int64_t r = 0; r < bm; ++r) {
          const int64_t row = bi * T + t0 + r;
          bool allow_tile[BN], induct_tile[BN];
          const bool* am = allow_mask.slice(row, n0, bn, allow_tile);
          const bool* im = induct_mask.slice(row, n0, bn, induct_tile);
          const scalar_t* rrow = rawp + r * rstride;
          const scalar_t* crow = cdp + r * cd_tile.stride(0);
          scalar_t* ws_r = wsp + r * wstride;
          scalar_t* wp_r = wpp + r * wstride;
          scalar_t* wi_r = wip + r * wstride;

          for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
            s_buf[c_idx] = rrow[c_idx] * scale + kbg_tile[c_idx] + adm_tile[c_idx];
          }

          scalar_t ms_new = ms[r], mp_new = mp[r], mi_new = mi[r];
          for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
            const bool a = am[c_idx], in = im[c_idx];
            if (!a && !in) continue;
            const scalar_t s_val = s_buf[c_idx];
            if (a) {
              if (row_use_s[r]) ms_new = std::max(ms_new, s_val);
              if (row_use_p[r]) mp_new = std::max(mp_new, s_val + crow[c_idx] * cocktail_gain);
            }
            if (in && row_use_i[r]) mi_new = std::max(mi_new, s_val);
          }

          if (row_use_s[r] && ms_new != neg_inf) {
            const scalar_t alpha_s = (ms[r] == neg_inf) ? 0.0f : fast_exp_t<scalar_t>(ms[r] - ms_new);
            if (alpha_s != 1.0f) {
              scalar_t* as_r = asp + r * H;
              for (int64_t h = 0; h < H; ++h) as_r[h] *= alpha_s;
            }
            scalar_t sum_s = 0.0f;
            for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
              if (am[c_idx]) {
                const scalar_t pr = fast_exp_t<scalar_t>(s_buf[c_idx] - ms_new);
                ws_r[c_idx] = pr;
                sum_s += pr;
                blk_s = true;
              } else {
                ws_r[c_idx] = 0.0f;
              }
            }
            ls[r] = ls[r] * alpha_s + sum_s;
            ms[r] = ms_new;
          } else {
            std::fill(ws_r, ws_r + bn, 0.0f);
          }

          if (row_use_p[r] && mp_new != neg_inf) {
            const scalar_t alpha_p = (mp[r] == neg_inf) ? 0.0f : fast_exp_t<scalar_t>(mp[r] - mp_new);
            if (alpha_p != 1.0f) {
              scalar_t* ap_r = app + r * H;
              for (int64_t h = 0; h < H; ++h) ap_r[h] *= alpha_p;
            }
            scalar_t sum_p = 0.0f;
            for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
              if (am[c_idx]) {
                const scalar_t p_val = s_buf[c_idx] + crow[c_idx] * cocktail_gain;
                const scalar_t pr = fast_exp_t<scalar_t>(p_val - mp_new);
                wp_r[c_idx] = pr;
                sum_p += pr;
                blk_p = true;
              } else {
                wp_r[c_idx] = 0.0f;
              }
            }
            lp[r] = lp[r] * alpha_p + sum_p;
            mp[r] = mp_new;
          } else {
            std::fill(wp_r, wp_r + bn, 0.0f);
          }

          if (row_use_i[r] && mi_new != neg_inf) {
            const scalar_t alpha_i = (mi[r] == neg_inf) ? 0.0f : fast_exp_t<scalar_t>(mi[r] - mi_new);
            if (alpha_i != 1.0f) {
              scalar_t* ai_r = aip + r * H;
              for (int64_t h = 0; h < H; ++h) ai_r[h] *= alpha_i;
            }
            scalar_t sum_i = 0.0f;
            for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
              if (im[c_idx]) {
                const scalar_t pr = fast_exp_t<scalar_t>(s_buf[c_idx] - mi_new);
                wi_r[c_idx] = pr;
                sum_i += pr;
                blk_i = true;
              } else {
                wi_r[c_idx] = 0.0f;
              }
            }
            li[r] = li[r] * alpha_i + sum_i;
            mi[r] = mi_new;
          } else {
            std::fill(wi_r, wi_r + bn, 0.0f);
          }
        }

        if (blk_s) {
          auto as_sub = acc_s.narrow(0, 0, bm);
          at::addmm_out(as_sub, as_sub, ws_tile.narrow(0, 0, bm).narrow(1, 0, bn),
                        wb_b.narrow(0, n0, bn), 1.0f, 1.0f);
        }
        if (blk_p) {
          auto ap_sub = acc_p.narrow(0, 0, bm);
          at::addmm_out(ap_sub, ap_sub, wp_tile.narrow(0, 0, bm).narrow(1, 0, bn),
                        wb_b.narrow(0, n0, bn), 1.0f, 1.0f);
        }
        if (blk_i) {
          auto ai_sub = acc_i.narrow(0, 0, bm);
          at::addmm_out(ai_sub, ai_sub, wi_tile.narrow(0, 0, bm).narrow(1, 0, bn),
                        wn_b.narrow(0, n0, bn), 1.0f, 1.0f);
        }
      }

      for (int64_t r = 0; r < bm; ++r) {
        scalar_t* obt = op + (bi * T + t0 + r) * H;
        const scalar_t inv_s = (row_use_s[r] && ls[r] > 0.0f) ? (short_gain / ls[r]) : 0.0f;
        const scalar_t inv_p = (row_use_p[r] && lp[r] > 0.0f) ? (pad_gain / lp[r]) : 0.0f;
        const scalar_t inv_i = (row_use_i[r] && li[r] > 0.0f) ? (induct_gain / li[r]) : 0.0f;
        const scalar_t* as_r = asp + r * H;
        const scalar_t* ap_r = app + r * H;
        const scalar_t* ai_r = aip + r * H;
        for (int64_t h = 0; h < H; ++h) {
          obt[h] = inv_s * as_r[h] + inv_p * ap_r[h] + inv_i * ai_r[h];
        }
      }
    }
  });
  return out;
}

torch::Tensor three_way_read_cpu(
    torch::Tensor q, torch::Tensor kb, torch::Tensor wb, torch::Tensor wb_next,
    torch::Tensor cocktail, torch::Tensor cb,
    torch::Tensor key_bias_g, torch::Tensor adm_g,
    torch::Tensor allow, torch::Tensor induct_allow,
    torch::Tensor has_elig, torch::Tensor induct_elig,
    double scale_d, double cocktail_gain_d,
    double short_gain_d, double pad_gain_d, double induct_gain_d) {
  return AT_DISPATCH_FLOATING_TYPES(q.scalar_type(), "three_way_read_cpu", [&] {
    return three_way_read_cpu_impl<scalar_t>(
        q, kb, wb, wb_next, cocktail, cb, key_bias_g, adm_g,
        allow, induct_allow, has_elig, induct_elig,
        scale_d, cocktail_gain_d, short_gain_d, pad_gain_d, induct_gain_d);
  });
}

torch::Tensor linrec_forward_cpu(
    torch::Tensor a, torch::Tensor g, torch::Tensor y_init) {
  a = a.contiguous();
  g = g.contiguous();
  y_init = y_init.contiguous();
  TORCH_CHECK(a.scalar_type() == g.scalar_type() && a.scalar_type() == y_init.scalar_type(),
              "linrec_forward_cpu expects a/g/y_init to have the same dtype");
  const int64_t B = a.size(0), T = a.size(1), H = a.size(2);
  auto out = torch::empty_like(a);
  AT_DISPATCH_FLOATING_TYPES_AND2(torch::kHalf, torch::kBFloat16, a.scalar_type(), "linrec_forward_cpu", [&] {
    linrec_forward_impl<scalar_t>(
        a.data_ptr<scalar_t>(), g.data_ptr<scalar_t>(), y_init.data_ptr<scalar_t>(),
        out.data_ptr<scalar_t>(), B, T, H);
  });
  return out;
}

std::vector<torch::Tensor> linrec_backward_cpu(
    torch::Tensor a, torch::Tensor g, torch::Tensor y_init, torch::Tensor gy) {
  a = a.contiguous();
  g = g.contiguous();
  y_init = y_init.contiguous();
  gy = gy.contiguous();
  TORCH_CHECK(a.scalar_type() == g.scalar_type() && a.scalar_type() == y_init.scalar_type() &&
              a.scalar_type() == gy.scalar_type(),
              "linrec_backward_cpu expects a/g/y_init/gy to have the same dtype");
  const int64_t B = a.size(0), T = a.size(1), H = a.size(2);
  auto da = torch::zeros_like(a);
  auto dg = torch::zeros_like(g);
  auto dy = torch::zeros_like(y_init);
  AT_DISPATCH_FLOATING_TYPES_AND2(torch::kHalf, torch::kBFloat16, a.scalar_type(), "linrec_backward_cpu", [&] {
    linrec_backward_impl<scalar_t>(
        a.data_ptr<scalar_t>(), g.data_ptr<scalar_t>(), y_init.data_ptr<scalar_t>(), gy.data_ptr<scalar_t>(),
        da.data_ptr<scalar_t>(), dg.data_ptr<scalar_t>(), dy.data_ptr<scalar_t>(),
        B, T, H);
  });
  return {da, dg, dy};
}

template <typename scalar_t>
std::vector<torch::Tensor> three_way_read_bwd_impl(
    torch::Tensor grad_out, torch::Tensor q, torch::Tensor kb,
    torch::Tensor wb, torch::Tensor wb_next, torch::Tensor cocktail, torch::Tensor cb,
    torch::Tensor key_bias_g, torch::Tensor adm_g,
    torch::Tensor allow, torch::Tensor induct_allow,
    torch::Tensor has_elig, torch::Tensor induct_elig,
    double scale_d, double cocktail_gain_d,
    double short_gain_d, double pad_gain_d, double induct_gain_d) {

  grad_out = grad_out.contiguous();
  q = q.contiguous();
  kb = kb.contiguous();
  wb = wb.contiguous();
  wb_next = wb_next.contiguous();
  cocktail = cocktail.contiguous();
  cb = cb.contiguous();
  key_bias_g = key_bias_g.contiguous();
  adm_g = adm_g.contiguous();
  allow = allow.contiguous();
  induct_allow = induct_allow.contiguous();
  has_elig = has_elig.contiguous();
  induct_elig = induct_elig.contiguous();

  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  const int64_t N = kb.size(1);
  const int64_t C = cocktail.size(2);

  auto opts = q.options();
  torch::Tensor gq = torch::zeros({B, T, H}, opts);
  torch::Tensor gkb = torch::zeros({B, N, H}, opts);
  torch::Tensor gwb = torch::zeros({B, N, H}, opts);
  torch::Tensor gwb_next = torch::zeros({B, N, H}, opts);
  torch::Tensor gcocktail = torch::zeros({B, T, C}, opts);
  torch::Tensor gcb = torch::zeros({B, N, C}, opts);
  torch::Tensor gkbg = torch::zeros({B, N}, opts);
  torch::Tensor gadm = torch::zeros({B, N}, opts);
  torch::Tensor gscale_b = torch::zeros({B}, opts);
  torch::Tensor gcocktail_gain_b = torch::zeros({B}, opts);
  torch::Tensor gshort_b = torch::zeros({B}, opts);
  torch::Tensor gpad_b = torch::zeros({B}, opts);
  torch::Tensor ginduct_b = torch::zeros({B}, opts);

  const scalar_t* gop = grad_out.data_ptr<scalar_t>();
  const scalar_t* qp = q.data_ptr<scalar_t>();
  const scalar_t* kbp = kb.data_ptr<scalar_t>();
  const scalar_t* wbp = wb.data_ptr<scalar_t>();
  const scalar_t* wnp = wb_next.data_ptr<scalar_t>();
  const scalar_t* cp = cocktail.data_ptr<scalar_t>();
  const scalar_t* cbp = cb.data_ptr<scalar_t>();
  const scalar_t* kbg = key_bias_g.data_ptr<scalar_t>();
  const scalar_t* adm = adm_g.data_ptr<scalar_t>();
  const ReadMask allow_mask(allow, N), induct_mask(induct_allow, N);
  const bool* eligp = has_elig.data_ptr<bool>();
  const bool* ieligp = induct_elig.data_ptr<bool>();

  scalar_t* gqp = gq.data_ptr<scalar_t>();
  scalar_t* gkbp = gkb.data_ptr<scalar_t>();
  scalar_t* gwbp = gwb.data_ptr<scalar_t>();
  scalar_t* gwnp = gwb_next.data_ptr<scalar_t>();
  scalar_t* gcp = gcocktail.data_ptr<scalar_t>();
  scalar_t* gcbp = gcb.data_ptr<scalar_t>();
  scalar_t* gkbgp = gkbg.data_ptr<scalar_t>();
  scalar_t* gadmp = gadm.data_ptr<scalar_t>();
  scalar_t* gscalep = gscale_b.data_ptr<scalar_t>();
  scalar_t* gcocktail_gainp = gcocktail_gain_b.data_ptr<scalar_t>();
  scalar_t* gshortp = gshort_b.data_ptr<scalar_t>();
  scalar_t* gpadp = gpad_b.data_ptr<scalar_t>();
  scalar_t* ginductp = ginduct_b.data_ptr<scalar_t>();

  const scalar_t scale = static_cast<scalar_t>(scale_d);
  const scalar_t cocktail_gain = static_cast<scalar_t>(cocktail_gain_d);
  const scalar_t short_gain = static_cast<scalar_t>(short_gain_d);
  const scalar_t pad_gain = static_cast<scalar_t>(pad_gain_d);
  const scalar_t induct_gain = static_cast<scalar_t>(induct_gain_d);
  const scalar_t neg_inf = -std::numeric_limits<scalar_t>::infinity();

  if (B == 0 || T == 0 || N == 0 || H == 0) {
    return {
        gq, gkb, gwb, gwb_next, gcocktail, gcb, gkbg, gadm,
        gscale_b.sum().reshape({}), gcocktail_gain_b.sum().reshape({}),
        gshort_b.sum().reshape({}), gpad_b.sum().reshape({}), ginduct_b.sum().reshape({})
    };
  }
  const scalar_t pos_inf = std::numeric_limits<scalar_t>::infinity();
  constexpr int64_t BM = 64;
  constexpr int64_t BN = 128;
  const int64_t nm = (T + BM - 1) / BM;
  const int64_t nn = (N + BN - 1) / BN;

  // Compact O(B*T) per-row LSE and E = rowsum(go * read) statistics (24 B/token),
  // enabling deterministic atomic-free parallel BLAS passes over (bi, q_tile) and
  // (bi, n_tile) even at B=1, with zero [B, T, N] score tensor materialization!
  const torch::Tensor lse_buf = torch::full({B, 3, T}, pos_inf, opts);
  auto e_buf = torch::zeros({B, 3, T}, opts);
  auto gshort_m = torch::zeros({B * nm}, opts);
  auto gpad_m = torch::zeros({B * nm}, opts);
  auto ginduct_m = torch::zeros({B * nm}, opts);
  auto gscale_m = torch::zeros({B * nm}, opts);
  auto gcg_m = torch::zeros({B * nm}, opts);
  scalar_t* lsep = lse_buf.data_ptr<scalar_t>();
  scalar_t* ebufp = e_buf.data_ptr<scalar_t>();

  // Query tiles compute softmax statistics, gain gradients and query gradients.
  at::parallel_for(0, B * nm, 1, [&](int64_t task0, int64_t task1) {
    torch::NoGradGuard no_grad;
    auto raw_tile = torch::empty({BM, BN}, opts);
    auto cd_tile = torch::empty({BM, BN}, opts);
    auto dv_tile = torch::empty({BM, BN}, opts);
    auto dn_tile = torch::empty({BM, BN}, opts);
    auto dz_tile = torch::empty({BM, BN}, opts);
    auto dzc_tile = torch::empty({BM, BN}, opts);
    scalar_t* rawp = raw_tile.data_ptr<scalar_t>();
    scalar_t* cdp = cd_tile.data_ptr<scalar_t>();
    scalar_t* dvp = dv_tile.data_ptr<scalar_t>();
    scalar_t* dnp = dn_tile.data_ptr<scalar_t>();
    scalar_t* dzp = dz_tile.data_ptr<scalar_t>();
    scalar_t* dzcp = dzc_tile.data_ptr<scalar_t>();
    scalar_t ms[BM], mp[BM], mi[BM], ls[BM], lp[BM], li[BM];
    scalar_t es[BM], ep[BM], ei[BM];

    for (int64_t task = task0; task < task1; ++task) {
      const int64_t bi = task / nm;
      const int64_t t0 = (task % nm) * BM;
      const int64_t bm = std::min<int64_t>(BM, T - t0);

      bool tile_any = false;
      bool row_use_s[BM], row_use_p[BM], row_use_i[BM];
      for (int64_t r = 0; r < bm; ++r) {
        const int64_t ti = t0 + r;
        // Each eligible branch contributes a gain gradient even at zero gain.
        row_use_s[r] = eligp[bi * T + ti];
        row_use_p[r] = row_use_s[r];
        row_use_i[r] = ieligp[bi * T + ti];
        tile_any = tile_any || row_use_s[r] || row_use_p[r] || row_use_i[r];
        ms[r] = neg_inf; mp[r] = neg_inf; mi[r] = neg_inf;
        ls[r] = 0.0f; lp[r] = 0.0f; li[r] = 0.0f;
        es[r] = 0.0f; ep[r] = 0.0f; ei[r] = 0.0f;
      }
      if (!tile_any) continue;

      auto q_sub = q.select(0, bi).narrow(0, t0, bm);
      auto go_sub = grad_out.select(0, bi).narrow(0, t0, bm);
      auto c_sub = cocktail.select(0, bi).narrow(0, t0, bm);
      auto kb_b = kb.select(0, bi);
      auto cb_b = cb.select(0, bi);
      auto wb_b = wb.select(0, bi);
      auto wn_b = wb_next.select(0, bi);

      // Sub-pass 1a: compute exact LSE and E = sum_n w_n * (go . v_n) without [BM, H] accumulators!
      for (int64_t n0 = 0; n0 < N; n0 += BN) {
        const int64_t bn = std::min<int64_t>(BN, N - n0);
        bool any_a = false, any_in = false;
        for (int64_t r = 0; r < bm; ++r) {
          const int64_t row = bi * T + t0 + r;
          any_a = any_a || ((row_use_s[r] || row_use_p[r]) && allow_mask.any(row, n0, bn));
          any_in = any_in || (row_use_i[r] && induct_mask.any(row, n0, bn));
          if (any_a && any_in) break;
        }
        if (!any_a && !any_in) continue;

        auto raw_sub = raw_tile.narrow(0, 0, bm).narrow(1, 0, bn);
        at::mm_out(raw_sub, q_sub, kb_b.narrow(0, n0, bn).transpose(0, 1));
        if (any_a) {
          auto dv_sub = dv_tile.narrow(0, 0, bm).narrow(1, 0, bn);
          at::mm_out(dv_sub, go_sub, wb_b.narrow(0, n0, bn).transpose(0, 1));
          auto cd_sub = cd_tile.narrow(0, 0, bm).narrow(1, 0, bn);
          at::mm_out(cd_sub, c_sub, cb_b.narrow(0, n0, bn).transpose(0, 1));
        }
        if (any_in) {
          auto dn_sub = dn_tile.narrow(0, 0, bm).narrow(1, 0, bn);
          at::mm_out(dn_sub, go_sub, wn_b.narrow(0, n0, bn).transpose(0, 1));
        }

        const int64_t rstride = raw_tile.stride(0);
        const int64_t dvstride = dv_tile.stride(0);
        const int64_t dnstride = dn_tile.stride(0);
        const int64_t cdstride = cd_tile.stride(0);
        for (int64_t r = 0; r < bm; ++r) {
          const int64_t row = bi * T + t0 + r;
          bool allow_tile[BN], induct_tile[BN];
          const bool* am = allow_mask.slice(row, n0, bn, allow_tile);
          const bool* im = induct_mask.slice(row, n0, bn, induct_tile);
          const scalar_t* rrow = rawp + r * rstride;
          const scalar_t* crow = cdp + r * cdstride;
          const scalar_t* dvrow = dvp + r * dvstride;
          const scalar_t* dnrow = dnp + r * dnstride;

          scalar_t ms_new = ms[r], mp_new = mp[r], mi_new = mi[r];
          for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
            const bool a = am[c_idx], in = im[c_idx];
            if (!a && !in) continue;
            const scalar_t s_val = rrow[c_idx] * scale + kbg[bi * N + n0 + c_idx] + adm[bi * N + n0 + c_idx];
            if (a) {
              if (row_use_s[r]) ms_new = std::max(ms_new, s_val);
              if (row_use_p[r]) mp_new = std::max(mp_new, s_val + crow[c_idx] * cocktail_gain);
            }
            if (in && row_use_i[r]) mi_new = std::max(mi_new, s_val);
          }

          if (row_use_s[r] && ms_new != neg_inf) {
            const scalar_t alpha_s = (ms[r] == neg_inf) ? 0.0f : std::exp(ms[r] - ms_new);
            scalar_t sum_s = 0.0f, sum_es = 0.0f;
            for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
              if (am[c_idx]) {
                const scalar_t s_val = rrow[c_idx] * scale + kbg[bi * N + n0 + c_idx] + adm[bi * N + n0 + c_idx];
                const scalar_t pr = std::exp(s_val - ms_new);
                sum_s += pr;
                sum_es += pr * dvrow[c_idx];
              }
            }
            ls[r] = ls[r] * alpha_s + sum_s;
            es[r] = es[r] * alpha_s + sum_es;
            ms[r] = ms_new;
          }
          if (row_use_p[r] && mp_new != neg_inf) {
            const scalar_t alpha_p = (mp[r] == neg_inf) ? 0.0f : std::exp(mp[r] - mp_new);
            scalar_t sum_p = 0.0f, sum_ep = 0.0f;
            for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
              if (am[c_idx]) {
                const scalar_t s_val = rrow[c_idx] * scale + kbg[bi * N + n0 + c_idx] + adm[bi * N + n0 + c_idx];
                const scalar_t p_val = s_val + crow[c_idx] * cocktail_gain;
                const scalar_t pr = std::exp(p_val - mp_new);
                sum_p += pr;
                sum_ep += pr * dvrow[c_idx];
              }
            }
            lp[r] = lp[r] * alpha_p + sum_p;
            ep[r] = ep[r] * alpha_p + sum_ep;
            mp[r] = mp_new;
          }
          if (row_use_i[r] && mi_new != neg_inf) {
            const scalar_t alpha_i = (mi[r] == neg_inf) ? 0.0f : std::exp(mi[r] - mi_new);
            scalar_t sum_i = 0.0f, sum_ei = 0.0f;
            for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
              if (im[c_idx]) {
                const scalar_t s_val = rrow[c_idx] * scale + kbg[bi * N + n0 + c_idx] + adm[bi * N + n0 + c_idx];
                const scalar_t pr = std::exp(s_val - mi_new);
                sum_i += pr;
                sum_ei += pr * dnrow[c_idx];
              }
            }
            li[r] = li[r] * alpha_i + sum_i;
            ei[r] = ei[r] * alpha_i + sum_ei;
            mi[r] = mi_new;
          }
        }
      }

      scalar_t gshort_loc = 0.0f, gpad_loc = 0.0f, ginduct_loc = 0.0f;
      for (int64_t r = 0; r < bm; ++r) {
        const int64_t ti = t0 + r;
        const int64_t base = bi * 3 * T;
        if (row_use_s[r] && ls[r] > 0.0f) {
          lsep[base + ti] = ms[r] + std::log(ls[r]);
          const scalar_t rs = es[r] / ls[r];
          ebufp[base + ti] = rs;
          gshort_loc += rs;
        }
        if (row_use_p[r] && lp[r] > 0.0f) {
          lsep[base + T + ti] = mp[r] + std::log(lp[r]);
          const scalar_t rp = ep[r] / lp[r];
          ebufp[base + T + ti] = rp;
          gpad_loc += rp;
        }
        if (row_use_i[r] && li[r] > 0.0f) {
          lsep[base + 2 * T + ti] = mi[r] + std::log(li[r]);
          const scalar_t ri = ei[r] / li[r];
          ebufp[base + 2 * T + ti] = ri;
          ginduct_loc += ri;
        }
      }
      gshort_m.data_ptr<scalar_t>()[task] = gshort_loc;
      gpad_m.data_ptr<scalar_t>()[task] = gpad_loc;
      ginduct_m.data_ptr<scalar_t>()[task] = ginduct_loc;

      // Sub-pass 1b: form gq, gcocktail, gscale, gcocktail_gain via BLAS!
      auto gq_sub = gq.select(0, bi).narrow(0, t0, bm);
      auto gc_sub = gcocktail.select(0, bi).narrow(0, t0, bm);
      scalar_t gscale_loc = 0.0f, gcg_loc = 0.0f;

      for (int64_t n0 = 0; n0 < N; n0 += BN) {
        const int64_t bn = std::min<int64_t>(BN, N - n0);
        bool any_a = false, any_in = false;
        for (int64_t r = 0; r < bm; ++r) {
          const int64_t row = bi * T + t0 + r;
          any_a = any_a || ((row_use_s[r] || row_use_p[r]) && allow_mask.any(row, n0, bn));
          any_in = any_in || (row_use_i[r] && induct_mask.any(row, n0, bn));
          if (any_a && any_in) break;
        }
        if (!any_a && !any_in) continue;

        auto raw_sub = raw_tile.narrow(0, 0, bm).narrow(1, 0, bn);
        at::mm_out(raw_sub, q_sub, kb_b.narrow(0, n0, bn).transpose(0, 1));
        if (any_a) {
          auto dv_sub = dv_tile.narrow(0, 0, bm).narrow(1, 0, bn);
          auto cd_sub = cd_tile.narrow(0, 0, bm).narrow(1, 0, bn);
          at::mm_out(dv_sub, go_sub, wb_b.narrow(0, n0, bn).transpose(0, 1));
          at::mm_out(cd_sub, c_sub, cb_b.narrow(0, n0, bn).transpose(0, 1));
        }
        if (any_in) {
          auto dn_sub = dn_tile.narrow(0, 0, bm).narrow(1, 0, bn);
          at::mm_out(dn_sub, go_sub, wn_b.narrow(0, n0, bn).transpose(0, 1));
        }

        const int64_t rstride = raw_tile.stride(0);
        const int64_t dzstride = dz_tile.stride(0);
        bool has_dz = false, has_dzp = false;
        for (int64_t r = 0; r < bm; ++r) {
          const int64_t ti = t0 + r;
          const int64_t base = bi * 3 * T;
          const scalar_t lse_s = lsep[base + ti], lse_p = lsep[base + T + ti], lse_i = lsep[base + 2 * T + ti];
          const scalar_t rs = ebufp[base + ti], rp = ebufp[base + T + ti], ri = ebufp[base + 2 * T + ti];
          const int64_t row = bi * T + ti;
          bool allow_tile[BN], induct_tile[BN];
          const bool* am = allow_mask.slice(row, n0, bn, allow_tile);
          const bool* im = induct_mask.slice(row, n0, bn, induct_tile);
          const scalar_t* rrow = rawp + r * rstride;
          const scalar_t* crow = cdp + r * cd_tile.stride(0);
          const scalar_t* dvrow = dvp + r * dv_tile.stride(0);
          const scalar_t* dnrow = dnp + r * dn_tile.stride(0);
          scalar_t* dz_r = dzp + r * dzstride;
          scalar_t* dzc_r = dzcp + r * dzc_tile.stride(0);

          for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
            const bool a = am[c_idx], in = im[c_idx];
            scalar_t dz = 0.0f, dzp_v = 0.0f;
            if (a || in) {
              const scalar_t k_val = rrow[c_idx];
              const scalar_t s0 = k_val * scale + kbg[bi * N + n0 + c_idx] + adm[bi * N + n0 + c_idx];
              if (a && lse_s != pos_inf) {
                const scalar_t ws_v = std::exp(s0 - lse_s);
                dz += short_gain * ws_v * (dvrow[c_idx] - rs);
              }
              if (a && lse_p != pos_inf) {
                const scalar_t c_val = crow[c_idx];
                const scalar_t wp_v = std::exp(s0 + c_val * cocktail_gain - lse_p);
                dzp_v = pad_gain * wp_v * (dvrow[c_idx] - rp);
                dz += dzp_v;
                gcg_loc += dzp_v * c_val;
                has_dzp = true;
              }
              if (in && lse_i != pos_inf) {
                const scalar_t wi_v = std::exp(s0 - lse_i);
                dz += induct_gain * wi_v * (dnrow[c_idx] - ri);
              }
              if (dz != 0.0f) {
                gscale_loc += dz * k_val;
                has_dz = true;
              }
            }
            dz_r[c_idx] = dz * scale;
            dzc_r[c_idx] = dzp_v * cocktail_gain;
          }
        }
        if (has_dz) {
          at::addmm_out(gq_sub, gq_sub, dz_tile.narrow(0, 0, bm).narrow(1, 0, bn),
                        kb_b.narrow(0, n0, bn), 1.0f, 1.0f);
        }
        if (has_dzp) {
          at::addmm_out(gc_sub, gc_sub, dzc_tile.narrow(0, 0, bm).narrow(1, 0, bn),
                        cb_b.narrow(0, n0, bn), 1.0f, 1.0f);
        }
      }
      gscale_m.data_ptr<scalar_t>()[task] = gscale_loc;
      gcg_m.data_ptr<scalar_t>()[task] = gcg_loc;
    }
  });

  // Each bank tile owns its output gradients and needs no atomic updates.
  at::parallel_for(0, B * nn, 1, [&](int64_t ntask0, int64_t ntask1) {
    torch::NoGradGuard no_grad;
    auto raw_tile = torch::empty({BM, BN}, opts);
    auto cd_tile = torch::empty({BM, BN}, opts);
    auto dv_tile = torch::empty({BM, BN}, opts);
    auto dn_tile = torch::empty({BM, BN}, opts);
    auto dz_tile = torch::empty({BM, BN}, opts);
    auto dzc_tile = torch::empty({BM, BN}, opts);
    auto cv_tile = torch::empty({BM, BN}, opts);
    auto cn_tile = torch::empty({BM, BN}, opts);
    scalar_t* rawp = raw_tile.data_ptr<scalar_t>();
    scalar_t* cdp = cd_tile.data_ptr<scalar_t>();
    scalar_t* dvp = dv_tile.data_ptr<scalar_t>();
    scalar_t* dnp = dn_tile.data_ptr<scalar_t>();
    scalar_t* dzp = dz_tile.data_ptr<scalar_t>();
    scalar_t* dzcp = dzc_tile.data_ptr<scalar_t>();
    scalar_t* cvp = cv_tile.data_ptr<scalar_t>();
    scalar_t* cnp = cn_tile.data_ptr<scalar_t>();

    for (int64_t ntask = ntask0; ntask < ntask1; ++ntask) {
      const int64_t bi = ntask / nn;
      const int64_t n0 = (ntask % nn) * BN;
      const int64_t bn = std::min<int64_t>(BN, N - n0);

      auto kb_sub = kb.select(0, bi).narrow(0, n0, bn);
      auto cb_sub = cb.select(0, bi).narrow(0, n0, bn);
      auto wb_sub = wb.select(0, bi).narrow(0, n0, bn);
      auto wn_sub = wb_next.select(0, bi).narrow(0, n0, bn);
      auto gkb_sub = gkb.select(0, bi).narrow(0, n0, bn);
      auto gcb_sub = gcb.select(0, bi).narrow(0, n0, bn);
      auto gwb_sub = gwb.select(0, bi).narrow(0, n0, bn);
      auto gwn_sub = gwb_next.select(0, bi).narrow(0, n0, bn);
      scalar_t* gkbg_sub = gkbgp + bi * N + n0;
      scalar_t* gadm_sub = gadmp + bi * N + n0;

      for (int64_t t0 = 0; t0 < T; t0 += BM) {
        const int64_t bm = std::min<int64_t>(BM, T - t0);
        bool any_a = false, any_in = false;
        for (int64_t r = 0; r < bm; ++r) {
          const int64_t ti = t0 + r;
          const int64_t base = bi * 3 * T;
          const bool act_sp = (lsep[base + ti] != pos_inf) || (lsep[base + T + ti] != pos_inf);
          const bool act_i = (lsep[base + 2 * T + ti] != pos_inf);
          const int64_t row = bi * T + ti;
          any_a = any_a || (act_sp && allow_mask.any(row, n0, bn));
          any_in = any_in || (act_i && induct_mask.any(row, n0, bn));
          if (any_a && any_in) break;
        }
        if (!any_a && !any_in) continue;

        auto q_sub = q.select(0, bi).narrow(0, t0, bm);
        auto go_sub = grad_out.select(0, bi).narrow(0, t0, bm);
        auto c_sub = cocktail.select(0, bi).narrow(0, t0, bm);

        auto raw_sub = raw_tile.narrow(0, 0, bm).narrow(1, 0, bn);
        at::mm_out(raw_sub, q_sub, kb_sub.transpose(0, 1));
        if (any_a) {
          auto dv_sub = dv_tile.narrow(0, 0, bm).narrow(1, 0, bn);
          auto cd_sub = cd_tile.narrow(0, 0, bm).narrow(1, 0, bn);
          at::mm_out(dv_sub, go_sub, wb_sub.transpose(0, 1));
          at::mm_out(cd_sub, c_sub, cb_sub.transpose(0, 1));
        }
        if (any_in) {
          auto dn_sub = dn_tile.narrow(0, 0, bm).narrow(1, 0, bn);
          at::mm_out(dn_sub, go_sub, wn_sub.transpose(0, 1));
        }

        bool has_dz = false, has_dzp = false, has_cv = false, has_cn = false;
        for (int64_t r = 0; r < bm; ++r) {
          const int64_t ti = t0 + r;
          const int64_t base = bi * 3 * T;
          const scalar_t lse_s = lsep[base + ti], lse_p = lsep[base + T + ti], lse_i = lsep[base + 2 * T + ti];
          const scalar_t rs = ebufp[base + ti], rp = ebufp[base + T + ti], ri = ebufp[base + 2 * T + ti];
          const int64_t row = bi * T + ti;
          bool allow_tile[BN], induct_tile[BN];
          const bool* am = allow_mask.slice(row, n0, bn, allow_tile);
          const bool* im = induct_mask.slice(row, n0, bn, induct_tile);
          const scalar_t* rrow = rawp + r * raw_tile.stride(0);
          const scalar_t* crow = cdp + r * cd_tile.stride(0);
          const scalar_t* dvrow = dvp + r * dv_tile.stride(0);
          const scalar_t* dnrow = dnp + r * dn_tile.stride(0);
          scalar_t* dz_r = dzp + r * dz_tile.stride(0);
          scalar_t* dzc_r = dzcp + r * dzc_tile.stride(0);
          scalar_t* cv_r = cvp + r * cv_tile.stride(0);
          scalar_t* cn_r = cnp + r * cn_tile.stride(0);

          for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
            const bool a = am[c_idx], in = im[c_idx];
            scalar_t dz = 0.0f, dzp_v = 0.0f, cv = 0.0f, cn = 0.0f;
            if (a || in) {
              const scalar_t s0 = rrow[c_idx] * scale + kbg[bi * N + n0 + c_idx] + adm[bi * N + n0 + c_idx];
              if (a && lse_s != pos_inf) {
                const scalar_t ws_v = std::exp(s0 - lse_s);
                cv += short_gain * ws_v;
                dz += short_gain * ws_v * (dvrow[c_idx] - rs);
                has_cv = true;
              }
              if (a && lse_p != pos_inf) {
                const scalar_t wp_v = std::exp(s0 + crow[c_idx] * cocktail_gain - lse_p);
                cv += pad_gain * wp_v;
                dzp_v = pad_gain * wp_v * (dvrow[c_idx] - rp);
                dz += dzp_v;
                has_cv = true;
                has_dzp = true;
              }
              if (in && lse_i != pos_inf) {
                const scalar_t wi_v = std::exp(s0 - lse_i);
                cn = induct_gain * wi_v;
                dz += cn * (dnrow[c_idx] - ri);
                has_cn = true;
              }
              if (dz != 0.0f) {
                gkbg_sub[c_idx] += dz;
                gadm_sub[c_idx] += dz;
                has_dz = true;
              }
            }
            dz_r[c_idx] = dz * scale;
            dzc_r[c_idx] = dzp_v * cocktail_gain;
            cv_r[c_idx] = cv;
            cn_r[c_idx] = cn;
          }
        }
        if (has_dz) {
          at::addmm_out(gkb_sub, gkb_sub, dz_tile.narrow(0, 0, bm).narrow(1, 0, bn).transpose(0, 1),
                        q_sub, 1.0f, 1.0f);
        }
        if (has_dzp) {
          at::addmm_out(gcb_sub, gcb_sub, dzc_tile.narrow(0, 0, bm).narrow(1, 0, bn).transpose(0, 1),
                        c_sub, 1.0f, 1.0f);
        }
        if (has_cv) {
          at::addmm_out(gwb_sub, gwb_sub, cv_tile.narrow(0, 0, bm).narrow(1, 0, bn).transpose(0, 1),
                        go_sub, 1.0f, 1.0f);
        }
        if (has_cn) {
          at::addmm_out(gwn_sub, gwn_sub, cn_tile.narrow(0, 0, bm).narrow(1, 0, bn).transpose(0, 1),
                        go_sub, 1.0f, 1.0f);
        }
      }
    }
  });

  return {
      gq, gkb, gwb, gwb_next, gcocktail, gcb, gkbg, gadm,
      gscale_m.sum().reshape({}), gcg_m.sum().reshape({}),
      gshort_m.sum().reshape({}), gpad_m.sum().reshape({}), ginduct_m.sum().reshape({})
  };
}

std::vector<torch::Tensor> three_way_read_bwd(
    torch::Tensor grad_out, torch::Tensor q, torch::Tensor kb,
    torch::Tensor wb, torch::Tensor wb_next, torch::Tensor cocktail, torch::Tensor cb,
    torch::Tensor key_bias_g, torch::Tensor adm_g,
    torch::Tensor allow, torch::Tensor induct_allow,
    torch::Tensor has_elig, torch::Tensor induct_elig,
    double scale_d, double cocktail_gain_d,
    double short_gain_d, double pad_gain_d, double induct_gain_d) {
  return AT_DISPATCH_FLOATING_TYPES(q.scalar_type(), "three_way_read_bwd", [&] {
    return three_way_read_bwd_impl<scalar_t>(
        grad_out, q, kb, wb, wb_next, cocktail, cb, key_bias_g, adm_g,
        allow, induct_allow, has_elig, induct_elig,
        scale_d, cocktail_gain_d, short_gain_d, pad_gain_d, induct_gain_d);
  });
}

// Native CPU training path. Forward saves the carried state entering each step;
// backward uses a reverse-time scan through the coupled recurrence. Its math
// mirrors dabsn_core_scan_cpu exactly.

// Forward-train: same recurrence as dabsn_core_scan_cpu, additionally returning the
// PRE-update carried states (bpre, epre, cpre) needed to recompute each step in
// backward. Returns {U, novel, p, ay, write, energy(=epre), saturation(=cpost),
//                     bpre, cpre}.
// ``GA_t``: the caller's (H, 2H) transpose of ``GA_w`` (reused across calls
// by inference), or an empty tensor to transpose here.
namespace {

inline void core_pre_step_lane(
    const float* __restrict__ wx, const float* __restrict__ bk,
    float* __restrict__ yk, float* __restrict__ yop_f32, double* __restrict__ yop_f64,
    int64_t H, bool round_operand, bool double_operand, at::ScalarType operand_dtype) {
  constexpr int64_t W = SimdF32::kWidth;
  int64_t i = 0;
  if (!double_operand) {
    for (; i + W <= H; i += W) {
      const SimdF32 yv = SimdF32::fast_tanh(SimdF32::add(SimdF32::load(wx + i), SimdF32::load(bk + i)));
      SimdF32::store(yk + i, yv);
      if (round_operand) {
        SimdF32::store(yop_f32 + i, SimdF32::round_operand(yv, operand_dtype));
      }
    }
  }
  if (double_operand) {
    for (; i < H; ++i) {
      const float yv = std::tanh(wx[i] + bk[i]);
      yk[i] = yv;
      yop_f64[i] = static_cast<double>(yv);
    }
  } else {
    for (; i < H; ++i) {
      const float yv = fast_tanhf(wx[i] + bk[i]);
      yk[i] = yv;
      if (round_operand) yop_f32[i] = round_core_operand(yv, operand_dtype);
    }
  }
}

inline void core_post_step_lane(
    int64_t off, int64_t H,
    const float* __restrict__ wgx, const float* __restrict__ yk,
    const float* __restrict__ ug_f32, const float* __restrict__ ay_f32,
    const double* __restrict__ ug_f64, const double* __restrict__ ay_f64,
    const float* __restrict__ c_decay_v, const float* __restrict__ kappa_v,
    const float* __restrict__ recover_v, const float* __restrict__ betap,
    const float* __restrict__ ks, const float* __restrict__ ky,
    const float* __restrict__ kb, const float* __restrict__ kn,
    const float* __restrict__ kbias, const float* __restrict__ kcp,
    const float* __restrict__ rs, const float* __restrict__ ry,
    const float* __restrict__ rb, const float* __restrict__ rn,
    const float* __restrict__ rbias, const float* __restrict__ rcp,
    float gate_alpha, float lam, float c_suppress,
    bool round_operand, bool double_operand, at::ScalarType operand_dtype,
    bool save_training_tape,
    float* __restrict__ bk, float* __restrict__ ek_s, float* __restrict__ ck,
    float* __restrict__ up, float* __restrict__ Np, float* __restrict__ Pp,
    float* __restrict__ Ap, float* __restrict__ Wp, float* __restrict__ Ep,
    float* __restrict__ Cp, float* __restrict__ Bpre, float* __restrict__ Cpre,
    float* __restrict__ Gatepre, float* __restrict__ TBp, float* __restrict__ TKp,
    float* __restrict__ EKp, float* __restrict__ TRp, float* __restrict__ ERp) {
  constexpr int64_t W = SimdF32::kWidth;
  const float one_minus_alpha = 1.0f - gate_alpha;
  int64_t i = 0;
  if (!double_operand) {
    const SimdF32 v_zero = SimdF32::splat(0.0f);
    const SimdF32 v_half = SimdF32::splat(0.5f);
    const SimdF32 v_one = SimdF32::splat(1.0f);
    const SimdF32 v_three = SimdF32::splat(3.0f);
    const SimdF32 v_six = SimdF32::splat(6.0f);
    const SimdF32 v_inv_six = SimdF32::splat(1.0f / 6.0f);
    const SimdF32 v_one_m_alpha = SimdF32::splat(one_minus_alpha);
    const SimdF32 v_lam = SimdF32::splat(lam);
    const SimdF32 v_csup = SimdF32::splat(c_suppress);
    for (; i + W <= H; i += W) {
      const SimdF32 b0 = SimdF32::load(bk + i);
      const SimdF32 e0 = SimdF32::load(ek_s + i);
      const SimdF32 c0 = SimdF32::load(ck + i);
      SimdF32::store(Ep + off + i, e0);
      SimdF32 ugv = SimdF32::load(ug_f32 + i);
      SimdF32 ayv = SimdF32::load(ay_f32 + i);
      if (round_operand) {
        ugv = SimdF32::round_operand(ugv, operand_dtype);
        ayv = SimdF32::round_operand(ayv, operand_dtype);
      }
      const SimdF32 gate_pre = SimdF32::add(SimdF32::load(wgx + i), ugv);
      const SimdF32 s = SimdF32::mul(
          SimdF32::min(SimdF32::max(SimdF32::add(gate_pre, v_three), v_zero), v_six), v_inv_six);
      const SimdF32 novelty = SimdF32::fast_tanh(SimdF32::abs(SimdF32::sub(ayv, b0)));
      const SimdF32 c_dec = SimdF32::load(c_decay_v + i);
      const SimdF32 one_m_e0 = SimdF32::sub(v_one, e0);
      const SimdF32 stress = SimdF32::mul(novelty, one_m_e0);
      const SimdF32 cpost = SimdF32::add(SimdF32::mul(c_dec, c0),
                                         SimdF32::mul(SimdF32::sub(v_one, c_dec), stress));
      const SimdF32 nov_eff = SimdF32::mul(novelty, SimdF32::sub(v_one, SimdF32::mul(v_csup, cpost)));
      const SimdF32 tb = SimdF32::fast_tanh(b0);
      const SimdF32 yv = SimdF32::load(yk + i);

      SimdF32 k_sig = SimdF32::add(SimdF32::mul(SimdF32::load(ks + i), s),
                                   SimdF32::mul(SimdF32::load(ky + i), yv));
      k_sig = SimdF32::add(k_sig, SimdF32::mul(SimdF32::load(kb + i), tb));
      k_sig = SimdF32::add(k_sig, SimdF32::mul(SimdF32::load(kn + i), nov_eff));
      k_sig = SimdF32::add(k_sig, SimdF32::load(kbias + i));
      k_sig = SimdF32::add(k_sig, SimdF32::mul(SimdF32::load(kcp + i), cpost));

      SimdF32 r_sig = SimdF32::add(SimdF32::mul(SimdF32::load(rs + i), s),
                                   SimdF32::mul(SimdF32::load(ry + i), yv));
      r_sig = SimdF32::add(r_sig, SimdF32::mul(SimdF32::load(rb + i), tb));
      r_sig = SimdF32::add(r_sig, SimdF32::mul(SimdF32::load(rn + i), nov_eff));
      r_sig = SimdF32::add(r_sig, SimdF32::load(rbias + i));
      r_sig = SimdF32::add(r_sig, SimdF32::mul(SimdF32::load(rcp + i), cpost));

      const SimdF32 tk = SimdF32::fast_tanh(k_sig);
      const SimdF32 ek = SimdF32::fast_exp(SimdF32::mul(v_half, tk));
      const SimdF32 tr = SimdF32::fast_tanh(r_sig);
      const SimdF32 er = SimdF32::fast_exp(SimdF32::mul(v_half, tr));
      const SimdF32 k_t = SimdF32::mul(SimdF32::load(kappa_v + i), ek);
      const SimdF32 r_t = SimdF32::min(SimdF32::max(SimdF32::mul(SimdF32::load(recover_v + i), er), v_zero), v_one);

      if (save_training_tape) {
        SimdF32::store(Bpre + off + i, b0);
        SimdF32::store(Cpre + off + i, c0);
        SimdF32::store(Gatepre + off + i, gate_pre);
        SimdF32::store(TBp + off + i, tb);
        SimdF32::store(TKp + off + i, tk);
        SimdF32::store(EKp + off + i, ek);
        SimdF32::store(TRp + off + i, tr);
        SimdF32::store(ERp + off + i, er);
      }

      const SimdF32 p = SimdF32::mul(s, e0);
      const SimdF32 write = SimdF32::mul(p, ayv);
      const SimdF32 bn = SimdF32::add(
          SimdF32::add(SimdF32::mul(v_one_m_alpha, b0), SimdF32::load(betap + i)),
          SimdF32::mul(v_lam, write));
      const SimdF32 en = SimdF32::min(
          SimdF32::max(SimdF32::sub(SimdF32::add(e0, SimdF32::mul(r_t, one_m_e0)), SimdF32::mul(k_t, p)), v_zero),
          v_one);

      SimdF32::store(up + i, yv);
      SimdF32::store(up + H + i, bn);
      SimdF32::store(Np + off + i, novelty);
      SimdF32::store(Pp + off + i, p);
      SimdF32::store(Ap + off + i, ayv);
      SimdF32::store(Wp + off + i, write);
      SimdF32::store(Cp + off + i, cpost);
      SimdF32::store(bk + i, bn);
      SimdF32::store(ek_s + i, en);
      SimdF32::store(ck + i, cpost);
    }
  }
  for (; i < H; ++i) {
    const float b0 = bk[i], e0 = ek_s[i], c0 = ck[i];
    Ep[off + i] = e0;
    float ugv = double_operand ? static_cast<float>(ug_f64[i]) : ug_f32[i];
    float ayv = double_operand ? static_cast<float>(ay_f64[i]) : ay_f32[i];
    if (round_operand) {
      ugv = round_core_operand(ugv, operand_dtype);
      ayv = round_core_operand(ayv, operand_dtype);
    }
    const float gate_pre = wgx[i] + ugv;
    const float s = hardsigmoidf(gate_pre);
    const float novelty = double_operand ? std::tanh(std::fabs(ayv - b0))
                                         : fast_tanhf(std::fabs(ayv - b0));
    const float c_decay = c_decay_v[i];
    const float stress = novelty * (1.0f - e0);
    const float cpost = c_decay * c0 + (1.0f - c_decay) * stress;
    const float novelty_eff = novelty * (1.0f - c_suppress * cpost);
    const float tb = double_operand ? std::tanh(b0) : fast_tanhf(b0);
    const float k_sig = ks[i] * s + ky[i] * yk[i] + kb[i] * tb + kn[i] * novelty_eff + kbias[i] + kcp[i] * cpost;
    const float r_sig = rs[i] * s + ry[i] * yk[i] + rb[i] * tb + rn[i] * novelty_eff + rbias[i] + rcp[i] * cpost;
    const float tk = double_operand ? std::tanh(k_sig) : fast_tanhf(k_sig);
    const float ek = double_operand ? std::exp(0.5f * tk) : fast_expf(0.5f * tk);
    const float tr = double_operand ? std::tanh(r_sig) : fast_tanhf(r_sig);
    const float er = double_operand ? std::exp(0.5f * tr) : fast_expf(0.5f * tr);
    const float k_t = kappa_v[i] * ek;
    const float r_t = std::min(std::max(recover_v[i] * er, 0.0f), 1.0f);
    if (save_training_tape) {
      Bpre[off + i] = b0; Cpre[off + i] = c0; Gatepre[off + i] = gate_pre;
      TBp[off + i] = tb; TKp[off + i] = tk; EKp[off + i] = ek; TRp[off + i] = tr; ERp[off + i] = er;
    }
    const float p = s * e0;
    const float write = p * ayv;
    const float bn = (one_minus_alpha * b0 + betap[i]) + lam * write;
    const float en = std::min(std::max((e0 + r_t * (1.0f - e0)) - k_t * p, 0.0f), 1.0f);
    up[i] = yk[i]; up[H + i] = bn;
    Np[off + i] = novelty; Pp[off + i] = p; Ap[off + i] = ayv; Wp[off + i] = write;
    Cp[off + i] = cpost;
    bk[i] = bn; ek_s[i] = en; ck[i] = cpost;
  }
}

}  // namespace

std::vector<torch::Tensor> dabsn_core_scan_fwd_train_t(
    torch::Tensor Wx, torch::Tensor Wgx, torch::Tensor GA_w,
    torch::Tensor beta, torch::Tensor log_kappa, torch::Tensor logit_recover,
    torch::Tensor k_s, torch::Tensor k_y, torch::Tensor k_b, torch::Tensor k_n, torch::Tensor k_bias,
    torch::Tensor r_s, torch::Tensor r_y, torch::Tensor r_b, torch::Tensor r_n, torch::Tensor r_bias,
    torch::Tensor logit_c_decay, torch::Tensor k_c, torch::Tensor r_c,
    torch::Tensor initial_b, torch::Tensor initial_e, torch::Tensor initial_c,
    double gate_alpha_d, double lam_d, double c_suppress_d, torch::Tensor GA_t,
    bool save_training_tape) {

  torch::NoGradGuard no_grad;
  const auto operand_dtype = GA_w.scalar_type();
  const bool round_operand = operand_dtype == at::kBFloat16 || operand_dtype == at::kHalf;
  const bool double_operand = operand_dtype == at::kDouble;
  Wx = Wx.contiguous(); Wgx = Wgx.contiguous();
  initial_b = initial_b.contiguous(); initial_e = initial_e.contiguous(); initial_c = initial_c.contiguous();
  const int64_t B = Wx.size(0), T = Wx.size(1), H = Wx.size(2);
  auto opts = Wx.options().dtype(torch::kFloat32);
  torch::Tensor U     = torch::empty({B, T, 2 * H}, opts);
  torch::Tensor novel = torch::empty({B, T, H}, opts);
  torch::Tensor pout  = torch::empty({B, T, H}, opts);
  torch::Tensor ayout = torch::empty({B, T, H}, opts);
  torch::Tensor wout  = torch::empty({B, T, H}, opts);
  torch::Tensor eout  = torch::empty({B, T, H}, opts);   // energy = pre-update e
  torch::Tensor cout  = torch::empty({B, T, H}, opts);   // saturation = post-update c
  auto training_buffer = [&] {
    return save_training_tape ? torch::empty({B, T, H}, opts) : torch::Tensor();
  };
  torch::Tensor bpre = training_buffer();     // b entering step t
  torch::Tensor cpre = training_buffer();     // c entering step t
  torch::Tensor gatepre = training_buffer();  // gate preactivation
  torch::Tensor tbt = training_buffer();   // tanh(b)
  torch::Tensor tkt = training_buffer();   // tanh(k_sig)
  torch::Tensor ekt = training_buffer();   // exp(tanh(k_sig)/2)
  torch::Tensor trt = training_buffer();   // tanh(r_sig)
  torch::Tensor ert = training_buffer();   // exp(tanh(r_sig)/2)
  torch::Tensor bfinal = torch::empty({B, H}, opts);
  torch::Tensor efinal = torch::empty({B, H}, opts);
  torch::Tensor cfinal = torch::empty({B, H}, opts);

  const float* Wxp  = Wx.data_ptr<float>();
  const float* Wgxp = Wgx.data_ptr<float>();
  torch::Tensor GAT_tensor = (GA_t.defined() && GA_t.dim() == 2 && GA_t.size(0) == GA_w.size(1)
                              && GA_t.size(1) == GA_w.size(0))
      ? GA_t.contiguous()
      : GA_w.to(double_operand ? at::kDouble : at::kFloat).transpose(0, 1).contiguous();
  if (double_operand && GAT_tensor.scalar_type() != at::kDouble) {
    GAT_tensor = GAT_tensor.to(at::kDouble).contiguous();
  } else if (!double_operand && GAT_tensor.scalar_type() != at::kFloat) {
    GAT_tensor = GAT_tensor.to(at::kFloat).contiguous();
  }
  const float* GAT = double_operand ? nullptr : GAT_tensor.data_ptr<float>();
  const double* double_weights = double_operand ? GAT_tensor.data_ptr<double>() : nullptr;
  const float* betap = beta.data_ptr<float>();
  const float* logk  = log_kappa.data_ptr<float>();
  const float* logr  = logit_recover.data_ptr<float>();
  const float* ks = k_s.data_ptr<float>(); const float* ky = k_y.data_ptr<float>();
  const float* kb = k_b.data_ptr<float>(); const float* kn = k_n.data_ptr<float>();
  const float* kbias = k_bias.data_ptr<float>();
  const float* rs = r_s.data_ptr<float>(); const float* ry = r_y.data_ptr<float>();
  const float* rb = r_b.data_ptr<float>(); const float* rn = r_n.data_ptr<float>();
  const float* rbias = r_bias.data_ptr<float>();
  const float* lcd = logit_c_decay.data_ptr<float>();
  const float* kcp = k_c.data_ptr<float>(); const float* rcp = r_c.data_ptr<float>();
  const float* Binit = initial_b.data_ptr<float>();
  const float* Einit = initial_e.data_ptr<float>();
  const float* Cinit = initial_c.data_ptr<float>();

  float* Up = U.data_ptr<float>(); float* Np = novel.data_ptr<float>();
  float* Pp = pout.data_ptr<float>(); float* Ap = ayout.data_ptr<float>();
  float* Wp = wout.data_ptr<float>(); float* Ep = eout.data_ptr<float>();
  float* Cp = cout.data_ptr<float>();
  auto training_data = [&](const torch::Tensor& tensor) {
    return save_training_tape ? tensor.data_ptr<float>() : nullptr;
  };
  float* Bpre = training_data(bpre); float* Cpre = training_data(cpre);
  float* Gatepre = training_data(gatepre);
  float* TBp = training_data(tbt); float* TKp = training_data(tkt);
  float* EKp = training_data(ekt); float* TRp = training_data(trt);
  float* ERp = training_data(ert);
  float* Bfinal = bfinal.data_ptr<float>();
  float* Efinal = efinal.data_ptr<float>();
  float* Cfinal = cfinal.data_ptr<float>();

  const float gate_alpha = (float)gate_alpha_d, lam = (float)lam_d, c_suppress = (float)c_suppress_d;

  std::copy(Binit, Binit + B * H, Bfinal);
  std::copy(Einit, Einit + B * H, Efinal);
  std::copy(Cinit, Cinit + B * H, Cfinal);
  if (B == 0 || T == 0 || H == 0) {
    return {U, novel, pout, ayout, wout, eout, cout, bpre, cpre, bfinal, efinal, cfinal, gatepre,
            tbt, tkt, ekt, trt, ert};
  }

  std::vector<float> c_decay_v(H), kappa_v(H), recover_v(H);
  for (int64_t i = 0; i < H; ++i) {
    c_decay_v[i] = sigmoidf(lcd[i]);
    kappa_v[i] = softplusf(logk[i]);
    recover_v[i] = sigmoidf(logr[i]);
  }

  // Zero-allocation BLAS + SIMD scan for model widths (H >= 128) across FP32,
  // BF16, FP16, and FP64: dispatches [B, H] @ [H, 2H] to Accelerate AMX / BLAS
  // and runs the fused recurrent unit dynamics in SIMD registers.
  if (H >= 128) {
    auto mm_dtype = double_operand ? torch::kDouble : torch::kFloat;
    torch::Tensor y_raw_t = torch::empty({B, H}, opts);
    torch::Tensor mm_in = (double_operand || round_operand)
        ? torch::empty({B, H}, Wx.options().dtype(mm_dtype))
        : y_raw_t;
    torch::Tensor ugay_t = torch::empty({B, 2 * H}, Wx.options().dtype(mm_dtype));
    float* Yraw = y_raw_t.data_ptr<float>();
    float* Yop_f32 = (!double_operand && round_operand) ? mm_in.data_ptr<float>() : Yraw;
    double* Yop_f64 = double_operand ? mm_in.data_ptr<double>() : nullptr;
    const float* UGAY_f32 = double_operand ? nullptr : ugay_t.data_ptr<float>();
    const double* UGAY_f64 = double_operand ? ugay_t.data_ptr<double>() : nullptr;
    const bool parallel_lanes = (B >= 4 && B * H >= 4096);

    for (int64_t t = 0; t < T; ++t) {
      for (int64_t bi = 0; bi < B; ++bi) {
        core_pre_step_lane(
            Wxp + (bi * T + t) * H, Bfinal + bi * H,
            Yraw + bi * H, Yop_f32 + bi * H, double_operand ? (Yop_f64 + bi * H) : nullptr,
            H, round_operand, double_operand, operand_dtype);
      }

      at::mm_out(ugay_t, mm_in, GAT_tensor);

      auto post_fn = [&](int64_t b0_i, int64_t b1_i) {
        for (int64_t bi = b0_i; bi < b1_i; ++bi) {
          const int64_t off = (bi * T + t) * H;
          core_post_step_lane(
              off, H, Wgxp + off, Yraw + bi * H,
              double_operand ? nullptr : (UGAY_f32 + bi * 2 * H),
              double_operand ? nullptr : (UGAY_f32 + bi * 2 * H + H),
              double_operand ? (UGAY_f64 + bi * 2 * H) : nullptr,
              double_operand ? (UGAY_f64 + bi * 2 * H + H) : nullptr,
              c_decay_v.data(), kappa_v.data(), recover_v.data(), betap,
              ks, ky, kb, kn, kbias, kcp, rs, ry, rb, rn, rbias, rcp,
              gate_alpha, lam, c_suppress, round_operand, double_operand, operand_dtype,
              save_training_tape,
              Bfinal + bi * H, Efinal + bi * H, Cfinal + bi * H,
              Up + (bi * T + t) * 2 * H, Np, Pp, Ap, Wp, Ep, Cp,
              Bpre, Cpre, Gatepre, TBp, TKp, EKp, TRp, ERp);
        }
      };
      if (parallel_lanes) {
        at::parallel_for(0, B, 1, post_fn);
      } else {
        post_fn(0, B);
      }
    }
    return {U, novel, pout, ayout, wout, eout, cout, bpre, cpre, bfinal, efinal, cfinal, gatepre,
            tbt, tkt, ekt, trt, ert};
  }

  // Small-width path (H < 128): stays in L1 registers without ATen dispatch overhead.
  const int64_t LB = recurrent_lane_tile(B);
  const int64_t n_blocks = (B + LB - 1) / LB;
  #pragma omp parallel for schedule(static) if (n_blocks > 1)
  for (int64_t blk = 0; blk < n_blocks; ++blk) {
    const int64_t b0_lane = blk * LB;
    const int64_t nb = std::min<int64_t>(LB, B - b0_lane);
    std::vector<float> y(nb * H), ug(nb * H), ay(nb * H);
    std::vector<float> y_operand(round_operand ? nb * H : 0);
    std::vector<double> y_double(double_operand ? nb * H : 0);
    std::vector<double> wide_gate(double_operand ? nb * H : 0), wide_expression(wide_gate.size());
    for (int64_t t = 0; t < T; ++t) {
      for (int64_t k = 0; k < nb; ++k) {
        const int64_t bi = b0_lane + k;
        core_pre_step_lane(
            Wxp + (bi * T + t) * H, Bfinal + bi * H,
            y.data() + k * H,
            round_operand ? (y_operand.data() + k * H) : (y.data() + k * H),
            double_operand ? (y_double.data() + k * H) : nullptr,
            H, round_operand, double_operand, operand_dtype);
      }
      if (round_operand) {
        recurrent_matvec_blocked(GAT, y_operand.data(), ug.data(), ay.data(), nb, H);
      } else if (double_operand) {
        recurrent_matvec_blocked(double_weights, y.data(), wide_gate.data(), wide_expression.data(), nb, H);
      } else {
        recurrent_matvec_blocked(GAT, y.data(), ug.data(), ay.data(), nb, H);
      }
      for (int64_t k = 0; k < nb; ++k) {
        const int64_t bi = b0_lane + k;
        const int64_t off = (bi * T + t) * H;
        core_post_step_lane(
            off, H, Wgxp + off, y.data() + k * H,
            double_operand ? nullptr : (ug.data() + k * H),
            double_operand ? nullptr : (ay.data() + k * H),
            double_operand ? (wide_gate.data() + k * H) : nullptr,
            double_operand ? (wide_expression.data() + k * H) : nullptr,
            c_decay_v.data(), kappa_v.data(), recover_v.data(), betap,
            ks, ky, kb, kn, kbias, kcp, rs, ry, rb, rn, rbias, rcp,
            gate_alpha, lam, c_suppress, round_operand, double_operand, operand_dtype,
            save_training_tape,
            Bfinal + bi * H, Efinal + bi * H, Cfinal + bi * H,
            Up + (bi * T + t) * 2 * H, Np, Pp, Ap, Wp, Ep, Cp,
            Bpre, Cpre, Gatepre, TBp, TKp, EKp, TRp, ERp);
      }
    }
  }
  return {U, novel, pout, ayout, wout, eout, cout, bpre, cpre, bfinal, efinal, cfinal, gatepre,
          tbt, tkt, ekt, trt, ert};
}

// Backward: reverse-time scan. Grad inputs are for the 7 forward outputs
// {U, novel, p, ay, write, energy, saturation}; saved tensors are {bpre, epre, cpre}
// plus all forward inputs. Returns grads for {Wx, Wgx, GA_w, beta, log_kappa,
// logit_recover, k_s,k_y,k_b,k_n,k_bias, r_s,r_y,r_b,r_n,r_bias, logit_c_decay,
// k_c, r_c, gate_alpha, lam, c_suppress} (the 3 scalars as 0-dim tensors).
std::vector<torch::Tensor> dabsn_core_scan_bwd(
    torch::Tensor gU, torch::Tensor gNov, torch::Tensor gP, torch::Tensor gAy,
    torch::Tensor gWrite, torch::Tensor gEnergy, torch::Tensor gCort,
    torch::Tensor gFinalB, torch::Tensor gFinalE, torch::Tensor gFinalC,
    torch::Tensor bpre, torch::Tensor epre, torch::Tensor cpre,
    torch::Tensor Utape, torch::Tensor AYtape, torch::Tensor GATEtape,
    torch::Tensor NOVtape, torch::Tensor CPOSTtape, torch::Tensor TBtape, torch::Tensor TKtape,
    torch::Tensor EKtape, torch::Tensor TRtape, torch::Tensor ERtape,
    torch::Tensor Wx, torch::Tensor Wgx, torch::Tensor GA_w,
    torch::Tensor beta, torch::Tensor log_kappa, torch::Tensor logit_recover,
    torch::Tensor k_s, torch::Tensor k_y, torch::Tensor k_b, torch::Tensor k_n, torch::Tensor k_bias,
    torch::Tensor r_s, torch::Tensor r_y, torch::Tensor r_b, torch::Tensor r_n, torch::Tensor r_bias,
    torch::Tensor logit_c_decay, torch::Tensor k_c, torch::Tensor r_c,
    double gate_alpha_d, double lam_d, double c_suppress_d) {

  gU = gU.contiguous(); gNov = gNov.contiguous(); gP = gP.contiguous();
  gAy = gAy.contiguous(); gWrite = gWrite.contiguous(); gEnergy = gEnergy.contiguous();
  gCort = gCort.contiguous();
  gFinalB = gFinalB.contiguous(); gFinalE = gFinalE.contiguous(); gFinalC = gFinalC.contiguous();
  const auto operand_dtype = GA_w.scalar_type();
  const bool round_operand = operand_dtype == at::kBFloat16 || operand_dtype == at::kHalf;
  const bool double_operand = operand_dtype == at::kDouble;
  Wx = Wx.contiguous(); Wgx = Wgx.contiguous();
  GA_w = GA_w.to(double_operand ? at::kDouble : at::kFloat).contiguous();
  bpre = bpre.contiguous(); epre = epre.contiguous(); cpre = cpre.contiguous();
  Utape = Utape.contiguous(); AYtape = AYtape.contiguous(); GATEtape = GATEtape.contiguous();
  const float* Utp = Utape.data_ptr<float>();
  const float* AYp = AYtape.data_ptr<float>();
  const float* GTp = GATEtape.data_ptr<float>();
  NOVtape = NOVtape.contiguous(); CPOSTtape = CPOSTtape.contiguous();
  TBtape = TBtape.contiguous(); TKtape = TKtape.contiguous(); EKtape = EKtape.contiguous();
  TRtape = TRtape.contiguous(); ERtape = ERtape.contiguous();
  const float* NVp = NOVtape.data_ptr<float>(); const float* CPp = CPOSTtape.data_ptr<float>();
  const float* TBp = TBtape.data_ptr<float>(); const float* TKp = TKtape.data_ptr<float>();
  const float* EKp = EKtape.data_ptr<float>(); const float* TRp = TRtape.data_ptr<float>();
  const float* ERp = ERtape.data_ptr<float>();

  const int64_t B = Wx.size(0), T = Wx.size(1), H = Wx.size(2);
  auto opts = Wx.options().dtype(torch::kFloat32);

  torch::Tensor dWx  = torch::zeros({B, T, H}, opts);
  torch::Tensor dWgx = torch::zeros({B, T, H}, opts);
  // dGA = sum_t [dug_t; day_t] (x) y_t is formed after the scan as ONE GEMM over
  // these tapes: per-step rank-1 updates of the 2H x H gradient were the
  // backward's dominant cost (a full read-modify-write of dGA every step).
  torch::Tensor GUA = torch::empty({B, T, 2 * H}, opts);
  torch::Tensor YT = torch::empty({B, T, H}, opts);
  torch::Tensor dpar_b = torch::zeros({B, 17, H}, opts);     // per-batch param-vector grads
  torch::Tensor dscal_b = torch::zeros({B, 3}, opts);        // alpha, lam, c_suppress
  torch::Tensor dInitialB = torch::empty({B, H}, opts);
  torch::Tensor dInitialE = torch::empty({B, H}, opts);
  torch::Tensor dInitialC = torch::empty({B, H}, opts);

  const float gate_alpha = (float)gate_alpha_d, lam = (float)lam_d, c_suppress = (float)c_suppress_d;

  const float* Wxp = Wx.data_ptr<float>(); const float* Wgxp = Wgx.data_ptr<float>();
  const float* GA = double_operand ? nullptr : GA_w.data_ptr<float>();
  const double* double_weights = double_operand ? GA_w.data_ptr<double>() : nullptr;
  const float* logk = log_kappa.data_ptr<float>(); const float* logr = logit_recover.data_ptr<float>();
  const float* ks = k_s.data_ptr<float>(); const float* ky = k_y.data_ptr<float>();
  const float* kb = k_b.data_ptr<float>(); const float* kn = k_n.data_ptr<float>();
  const float* kbias = k_bias.data_ptr<float>();
  const float* rs = r_s.data_ptr<float>(); const float* ry = r_y.data_ptr<float>();
  const float* rb = r_b.data_ptr<float>(); const float* rn = r_n.data_ptr<float>();
  const float* rbias = r_bias.data_ptr<float>();
  const float* lcd = logit_c_decay.data_ptr<float>();
  const float* kcp = k_c.data_ptr<float>(); const float* rcp = r_c.data_ptr<float>();
  const float* Bpre = bpre.data_ptr<float>(); const float* Epre = epre.data_ptr<float>();
  const float* Cpre = cpre.data_ptr<float>();
  const float* gUp = gU.data_ptr<float>(); const float* gNp = gNov.data_ptr<float>();
  const float* gPp = gP.data_ptr<float>(); const float* gAp = gAy.data_ptr<float>();
  const float* gWp = gWrite.data_ptr<float>(); const float* gEp = gEnergy.data_ptr<float>();
  const float* gCp = gCort.data_ptr<float>();
  const float* gFBp = gFinalB.data_ptr<float>();
  const float* gFEp = gFinalE.data_ptr<float>();
  const float* gFCp = gFinalC.data_ptr<float>();

  float* dWxp = dWx.data_ptr<float>(); float* dWgxp = dWgx.data_ptr<float>();
  float* GUAp = GUA.data_ptr<float>(); float* YTp = YT.data_ptr<float>();
  float* dparp = dpar_b.data_ptr<float>();
  float* dscp = dscal_b.data_ptr<float>();
  float* dIBp = dInitialB.data_ptr<float>();
  float* dIEp = dInitialE.data_ptr<float>();
  float* dICp = dInitialC.data_ptr<float>();
  // dpar rows: 0 beta,1 log_kappa,2 logit_recover,3 k_s,4 k_y,5 k_b,6 k_n,7 k_bias,
  //            8 r_s,9 r_y,10 r_b,11 r_n,12 r_bias,13 logit_c_decay,14 k_c,15 r_c, (16 unused)

  // Per-unit parameter transforms are time-invariant: computed once here, not
  // per (lane, step) -- the same functions of the same inputs (bitwise equal).
  std::vector<float> c_decay_v(H), kappa_v(H), kappa_p_v(H), recover_v(H);
  for (int64_t i = 0; i < H; ++i) {
    c_decay_v[i] = sigmoidf(lcd[i]);
    kappa_v[i] = softplusf(logk[i]);
    kappa_p_v[i] = sigmoidf(logk[i]);
    recover_v[i] = sigmoidf(logr[i]);
  }

  const int64_t LB = recurrent_lane_tile(B);
  const int64_t n_blocks = (B + LB - 1) / LB;
  #pragma omp parallel for schedule(static) if (n_blocks > 1)
  for (int64_t blk = 0; blk < n_blocks; ++blk) {
    const int64_t b0_lane = blk * LB;
    const int64_t nb = std::min<int64_t>(LB, B - b0_lane);
    std::vector<float> gb(nb * H), ge(nb * H), gc(nb * H);
    std::copy(gFBp + b0_lane * H, gFBp + (b0_lane + nb) * H, gb.begin());
    std::copy(gFEp + b0_lane * H, gFEp + (b0_lane + nb) * H, ge.begin());
    std::copy(gFCp + b0_lane * H, gFCp + (b0_lane + nb) * H, gc.begin());
    std::vector<float> y(nb * H), ay(nb * H), gugv(nb * H), gayv(nb * H), gyv(nb * H);
    std::vector<float> recurrent_grad(round_operand ? nb * H : 0);
    std::vector<double> wide_grad(double_operand ? nb * H : 0);
    torch::NoGradGuard bwd_no_grad;
    auto bwd_mm_dtype = double_operand ? torch::kDouble : torch::kFloat;
    torch::Tensor gua_buf = (H >= 128) ? torch::empty({nb, 2 * H}, Wx.options().dtype(bwd_mm_dtype)) : torch::Tensor();
    torch::Tensor rg_buf = (H >= 128) ? torch::empty({nb, H}, Wx.options().dtype(bwd_mm_dtype)) : torch::Tensor();
    for (int64_t t = T - 1; t >= 0; --t) {
      for (int64_t k = 0; k < nb; ++k) {
        const int64_t bi = b0_lane + k;
        const int64_t off = (bi * T + t) * H;
        float* dpar = dparp + bi * 17 * H;
        const float* ut = Utp + (bi * T + t) * 2 * H;
        const float* gt = GTp + off;
        float* yk = y.data() + k * H;
        float* ayk = ay.data() + k * H;
        float* gugk = gugv.data() + k * H;
        float* gayk = gayv.data() + k * H;
        float* gyk = gyv.data() + k * H;
        float* gbk = gb.data() + k * H;
        float* gek = ge.data() + k * H;
        float* gck = gc.data() + k * H;
        for (int64_t i = 0; i < H; ++i) {
          yk[i] = round_core_operand(ut[i], operand_dtype);
          ayk[i] = AYp[off + i];
        }
        for (int64_t i = 0; i < H; ++i) {
          float b0 = Bpre[off + i], e0 = Epre[off + i], c0 = Cpre[off + i];
          float xs = gt[i];
          float s = hardsigmoidf(xs);
          float hsp = (xs > -3.0f && xs < 3.0f) ? (1.0f / 6.0f) : 0.0f;
          float dnv = ayk[i] - b0;
          float sgn = (dnv > 0.0f) ? 1.0f : ((dnv < 0.0f) ? -1.0f : 0.0f);
          float novelty = NVp[off + i];
          float c_decay = c_decay_v[i];
          float stress = novelty * (1.0f - e0);
          float cpost = CPp[off + i];
          float novelty_eff = novelty * (1.0f - c_suppress * cpost);
          float energy_nov = novelty_eff;
          float tb = TBp[off + i];
          float kappa = kappa_v[i]; float kappa_p = kappa_p_v[i];
          float recover = recover_v[i];
          float tk = TKp[off + i], ek = EKp[off + i];
          float tr = TRp[off + i], er = ERp[off + i];
          float p = s * e0;
          float c_for_novelty = cpost;
          if (round_operand) {
            // The registered low-precision adjoint reads its public, rounded
            // tapes, while the forward advances the carry in FP32.
            p = round_core_operand(p, operand_dtype);
            if (t != 0) {
              b0 = round_core_operand(b0, operand_dtype);
              c0 = round_core_operand(c0, operand_dtype);
            }
            e0 = round_core_operand(e0, operand_dtype);
            cpost = round_core_operand(cpost, operand_dtype);
            s = round_core_operand(s, operand_dtype);
            hsp = (s > 0.0f && s < 1.0f) ? (1.0f / 6.0f) : 0.0f;
            dnv = ayk[i] - b0;
            sgn = (dnv > 0.0f) - (dnv < 0.0f);
            novelty = fast_tanhf(std::fabs(dnv));
            stress = novelty * (1.0f - e0);
            c_for_novelty = c_decay * c0 + (1.0f - c_decay) * stress;
            energy_nov = novelty * (1.0f - c_suppress * cpost);
            tb = fast_tanhf(b0);
            tk = fast_tanhf(ks[i] * s + ky[i] * yk[i] + kb[i] * tb + kn[i] * energy_nov + kbias[i] + kcp[i] * cpost);
            tr = fast_tanhf(rs[i] * s + ry[i] * yk[i] + rb[i] * tb + rn[i] * energy_nov + rbias[i] + rcp[i] * cpost);
            ek = fast_expf(0.5f * tk);
            er = fast_expf(0.5f * tr);
          }
          const float k_t = kappa * ek;
          const float r_pre = recover * er;
          float r_t = std::min(std::max(r_pre, 0.0f), 1.0f);
          float rclamp = round_operand ? (r_pre >= 0.0f && r_pre <= 1.0f)
                                       : (r_pre > 0.0f && r_pre < 1.0f);
          float en_pre = e0 + r_t * (1.0f - e0) - k_t * p;
          float eclamp = round_operand ? (en_pre >= 0.0f && en_pre <= 1.0f)
                                       : (en_pre > 0.0f && en_pre < 1.0f);

          float gbn = gUp[(bi*T+t)*2*H + H + i] + gbk[i];
          float gen = gek[i];
          float gcpost = gCp[off + i] + gck[i];
          float ge0 = gEp[off + i];
          float gy = gUp[(bi*T+t)*2*H + i];
          float gay = gAp[off + i];
          float gb0 = 0.0f, gc0 = 0.0f;
          float gtb = 0.0f, gs = 0.0f, gnov_acc = gNp[off + i];
          float genergy_nov = 0.0f;

          float den_pre = gen * eclamp;
          ge0 += den_pre * (1.0f - r_t);
          float gr_t = den_pre * (1.0f - e0);
          float gk_t = -den_pre * p;
          float gp = -den_pre * k_t;
          gb0 += gbn * (1.0f - gate_alpha);
          dpar[0*H + i] += gbn;
          dscp[bi*3 + 1] += gbn * (p * ayk[i]);
          dscp[bi*3 + 0] += gbn * (-b0);
          float gwrite = gWp[off + i] + gbn * lam;
          gp += gwrite * ayk[i];
          gay += gwrite * p;
          gp += gPp[off + i];
          gs += gp * e0;
          ge0 += gp * s;
          dpar[1*H + i] += (gk_t * ek) * kappa_p;
          float gk_sig = gk_t * kappa * ek * 0.5f * (1.0f - tk*tk);
          float gr_pre = gr_t * rclamp;
          dpar[2*H + i] += (gr_pre * er) * (recover * (1.0f - recover));
          float gr_sig = gr_pre * recover * er * 0.5f * (1.0f - tr*tr);
          dpar[3*H + i] += gk_sig * s;   gs += gk_sig * ks[i];
          dpar[4*H + i] += gk_sig * yk[i]; gy += gk_sig * ky[i];
          dpar[5*H + i] += gk_sig * tb;  gtb += gk_sig * kb[i];
          dpar[6*H + i] += gk_sig * energy_nov; genergy_nov += gk_sig * kn[i];
          dpar[7*H + i] += gk_sig;
          dpar[8*H + i] += gr_sig * s;   gs += gr_sig * rs[i];
          dpar[9*H + i] += gr_sig * yk[i]; gy += gr_sig * ry[i];
          dpar[10*H + i] += gr_sig * tb; gtb += gr_sig * rb[i];
          dpar[11*H + i] += gr_sig * energy_nov; genergy_nov += gr_sig * rn[i];
          dpar[12*H + i] += gr_sig;
          dpar[14*H + i] += gk_sig * cpost; gcpost += gk_sig * kcp[i];
          dpar[15*H + i] += gr_sig * cpost; gcpost += gr_sig * rcp[i];
          float gnovelty_eff = genergy_nov;
          gb0 += gtb * (1.0f - tb*tb);
          gnov_acc += gnovelty_eff * (1.0f - c_suppress * c_for_novelty);
          gcpost += gnovelty_eff * novelty * (-c_suppress);
          dscp[bi*3 + 2] += gnovelty_eff * novelty * (-c_for_novelty);
          gc0 += gcpost * c_decay;
          float gstress = gcpost * (1.0f - c_decay);
          float gcdec = gcpost * (c0 - stress);
          dpar[13*H + i] += gcdec * c_decay * (1.0f - c_decay);
          gnov_acc += gstress * (1.0f - e0);
          ge0 += gstress * (-novelty);
          float gd = gnov_acc * (1.0f - novelty*novelty) * sgn;
          gay += gd;
          gb0 += -gd;
          float gx_s = gs * hsp;
          dWgxp[off + i] += gx_s;
          gugk[i] = round_core_operand(gx_s, operand_dtype);
          gayk[i] = round_core_operand(gay, operand_dtype);
          gyk[i] = gy;
          gbk[i] = gb0;
          gek[i] = ge0;
          gck[i] = gc0;
        }
        float* gua = GUAp + (bi * T + t) * 2 * H;
        float* yt = YTp + off;
        for (int64_t i = 0; i < H; ++i) {
          gua[i] = gugk[i];
          gua[H + i] = gayk[i];
          yt[i] = yk[i];
        }
      }
      if (H >= 128) {
        if (double_operand) {
          double* gp_d = gua_buf.data_ptr<double>();
          for (int64_t k = 0; k < nb; ++k) {
            for (int64_t i = 0; i < H; ++i) {
              gp_d[k * 2 * H + i] = static_cast<double>(gugv[k * H + i]);
              gp_d[k * 2 * H + H + i] = static_cast<double>(gayv[k * H + i]);
            }
          }
          at::mm_out(rg_buf, gua_buf, GA_w);
          const double* rg_p = rg_buf.data_ptr<double>();
          for (int64_t i = 0; i < nb * H; ++i) gyv[i] += static_cast<float>(rg_p[i]);
        } else {
          float* gp_f = gua_buf.data_ptr<float>();
          for (int64_t k = 0; k < nb; ++k) {
            std::memcpy(gp_f + k * 2 * H, gugv.data() + k * H, H * sizeof(float));
            std::memcpy(gp_f + k * 2 * H + H, gayv.data() + k * H, H * sizeof(float));
          }
          at::mm_out(rg_buf, gua_buf, GA_w);
          const float* rg_p = rg_buf.data_ptr<float>();
          if (round_operand) {
            for (int64_t i = 0; i < nb * H; ++i) gyv[i] += round_core_operand(rg_p[i], operand_dtype);
          } else {
            for (int64_t i = 0; i < nb * H; ++i) gyv[i] += rg_p[i];
          }
        }
      } else if (round_operand) {
        std::fill(recurrent_grad.begin(), recurrent_grad.end(), 0.0f);
        recurrent_matvec_adjoint(GA, gugv.data(), gayv.data(), recurrent_grad.data(), nb, H);
        for (int64_t i = 0; i < nb * H; ++i) gyv[i] += round_core_operand(recurrent_grad[i], operand_dtype);
      } else if (double_operand) {
        std::fill(wide_grad.begin(), wide_grad.end(), 0.0);
        recurrent_matvec_adjoint(double_weights, gugv.data(), gayv.data(), wide_grad.data(), nb, H);
        for (int64_t i = 0; i < nb * H; ++i) gyv[i] += static_cast<float>(wide_grad[i]);
      } else {
        recurrent_matvec_adjoint(GA, gugv.data(), gayv.data(), gyv.data(), nb, H);
      }
      for (int64_t k = 0; k < nb; ++k) {
        const int64_t bi = b0_lane + k;
        const int64_t off = (bi * T + t) * H;
        const float* yk = y.data() + k * H;
        const float* gyk = gyv.data() + k * H;
        float* gbk = gb.data() + k * H;
        for (int64_t i = 0; i < H; ++i) {
          float gpre_y = gyk[i] * (1.0f - yk[i] * yk[i]);
          dWxp[off + i] += gpre_y;
          gbk[i] += gpre_y;
        }
      }
    }
    std::copy(gb.begin(), gb.end(), dIBp + b0_lane * H);
    std::copy(ge.begin(), ge.end(), dIEp + b0_lane * H);
    std::copy(gc.begin(), gc.end(), dICp + b0_lane * H);
  }

  torch::Tensor dGA_w = GUA.reshape({B * T, 2 * H}).t().to(operand_dtype)
                         .mm(YT.reshape({B * T, H}).to(operand_dtype));
  torch::Tensor dpar = dpar_b.sum(0);     // (17, H)
  torch::Tensor dscal = dscal_b.sum(0);   // (3,)
  return {dWx, dWgx, dGA_w,
          dpar[0], dpar[1], dpar[2],
          dpar[3], dpar[4], dpar[5], dpar[6], dpar[7],
          dpar[8], dpar[9], dpar[10], dpar[11], dpar[12],
          dpar[13], dpar[14], dpar[15],
          dInitialB, dInitialE, dInitialC,
          dscal[0], dscal[1], dscal[2]};
}

// Forward-time online temporal-credit replay. This consumes only saved local
// values and current-step output cotangents. It never performs reverse-time
// recurrence and never reconstructs the four forward matrix-vector products.
std::vector<torch::Tensor> dabsn_core_online_replay_cpu(
    torch::Tensor inputs, torch::Tensor bpre, torch::Tensor epre, torch::Tensor cpre,
    torch::Tensor y_tape, torch::Tensor ay_tape, torch::Tensor gate_pre_tape,
    torch::Tensor gy_out, torch::Tensor gbn_out, torch::Tensor gnov_out,
    torch::Tensor gp_out, torch::Tensor gay_out, torch::Tensor gwrite_out,
    torch::Tensor ge_out, torch::Tensor gcpost_out,
    torch::Tensor W, torch::Tensor A, torch::Tensor Wg, torch::Tensor Ug,
    torch::Tensor Wg_bias, torch::Tensor beta, torch::Tensor log_kappa,
    torch::Tensor logit_recover, torch::Tensor k_s, torch::Tensor k_y,
    torch::Tensor k_b, torch::Tensor k_n, torch::Tensor k_bias,
    torch::Tensor r_s, torch::Tensor r_y, torch::Tensor r_b, torch::Tensor r_n,
    torch::Tensor r_bias, torch::Tensor k_c, torch::Tensor r_c,
    torch::Tensor logit_alpha, torch::Tensor log_lambda,
    torch::Tensor logit_c_decay, torch::Tensor logit_c_suppress,
    torch::Tensor w_elig, torch::Tensor a_elig, torch::Tensor wg_elig,
    torch::Tensor ug_elig, torch::Tensor local_elig, torch::Tensor global_elig) {

  inputs = inputs.contiguous(); bpre = bpre.contiguous(); epre = epre.contiguous();
  cpre = cpre.contiguous(); y_tape = y_tape.contiguous(); ay_tape = ay_tape.contiguous();
  gate_pre_tape = gate_pre_tape.contiguous(); gy_out = gy_out.contiguous();
  gbn_out = gbn_out.contiguous(); gnov_out = gnov_out.contiguous();
  gp_out = gp_out.contiguous(); gay_out = gay_out.contiguous();
  gwrite_out = gwrite_out.contiguous(); ge_out = ge_out.contiguous();
  gcpost_out = gcpost_out.contiguous(); W = W.contiguous(); A = A.contiguous();
  Wg = Wg.contiguous(); Ug = Ug.contiguous(); Wg_bias = Wg_bias.contiguous();
  w_elig = w_elig.contiguous(); a_elig = a_elig.contiguous();
  wg_elig = wg_elig.contiguous(); ug_elig = ug_elig.contiguous();
  local_elig = local_elig.contiguous(); global_elig = global_elig.contiguous();

  TORCH_CHECK(inputs.scalar_type() == torch::kFloat32, "online CPU replay requires float32");
  const int64_t B = inputs.size(0), T = inputs.size(1), I = inputs.size(2);
  const int64_t H = y_tape.size(2);
  TORCH_CHECK(bpre.sizes() == torch::IntArrayRef({B, T, H}), "invalid budget tape shape");
  TORCH_CHECK(epre.sizes() == bpre.sizes() && cpre.sizes() == bpre.sizes(), "invalid state tape shape");
  TORCH_CHECK(W.sizes() == torch::IntArrayRef({H, I}), "invalid W shape");
  TORCH_CHECK(A.sizes() == torch::IntArrayRef({H, H}), "invalid A shape");
  TORCH_CHECK(Wg.sizes() == torch::IntArrayRef({H, I}), "invalid Wg shape");
  TORCH_CHECK(Ug.sizes() == torch::IntArrayRef({H, H}), "invalid Ug shape");
  TORCH_CHECK(w_elig.sizes() == torch::IntArrayRef({B, H, I}), "invalid W eligibility shape");
  TORCH_CHECK(a_elig.sizes() == torch::IntArrayRef({B, H, H}), "invalid A eligibility shape");
  TORCH_CHECK(wg_elig.sizes() == torch::IntArrayRef({B, H, I}), "invalid Wg eligibility shape");
  TORCH_CHECK(ug_elig.sizes() == torch::IntArrayRef({B, H, H}), "invalid Ug eligibility shape");
  TORCH_CHECK(local_elig.sizes() == torch::IntArrayRef({B, H, 3, 16}), "invalid local eligibility shape");
  TORCH_CHECK(global_elig.sizes() == torch::IntArrayRef({B, H, 3, 4}), "invalid global eligibility shape");

  auto opts = inputs.options().dtype(torch::kFloat32);
  torch::Tensor next_w_elig, next_a_elig, next_wg_elig, next_ug_elig;
  torch::Tensor next_local_elig = local_elig.clone();
  torch::Tensor next_global_elig = global_elig.clone();
  torch::Tensor grad_input = torch::zeros({B, T, I}, opts);
  torch::Tensor dW = torch::zeros({H, I}, opts);
  torch::Tensor dA = torch::zeros({H, H}, opts);
  torch::Tensor dWg = torch::zeros({H, I}, opts);
  torch::Tensor dUg = torch::zeros({H, H}, opts);
  torch::Tensor dWg_bias = torch::zeros({H}, opts);
  torch::Tensor dlocal = torch::zeros({16, H}, opts);
  torch::Tensor dglobal = torch::zeros({4}, opts);

  const float* xp = inputs.data_ptr<float>();
  const float* bp = bpre.data_ptr<float>(); const float* ep = epre.data_ptr<float>();
  const float* cp = cpre.data_ptr<float>(); const float* yp = y_tape.data_ptr<float>();
  const float* ayp = ay_tape.data_ptr<float>(); const float* gateprep = gate_pre_tape.data_ptr<float>();
  const float* gyop = gy_out.data_ptr<float>(); const float* gbnop = gbn_out.data_ptr<float>();
  const float* gnop = gnov_out.data_ptr<float>(); const float* gpop = gp_out.data_ptr<float>();
  const float* gayop = gay_out.data_ptr<float>(); const float* gwop = gwrite_out.data_ptr<float>();
  const float* geop = ge_out.data_ptr<float>(); const float* gcop = gcpost_out.data_ptr<float>();
  const float* Wp = W.data_ptr<float>(); const float* Ap = A.data_ptr<float>();
  const float* Wgp = Wg.data_ptr<float>(); const float* Ugp = Ug.data_ptr<float>();
  const float* Wgbp = Wg_bias.data_ptr<float>(); const float* betap = beta.data_ptr<float>();
  const float* logkp = log_kappa.data_ptr<float>(); const float* logrp = logit_recover.data_ptr<float>();
  const float* ksp = k_s.data_ptr<float>(); const float* kyp = k_y.data_ptr<float>();
  const float* kbp = k_b.data_ptr<float>(); const float* knp = k_n.data_ptr<float>();
  const float* kbiasp = k_bias.data_ptr<float>(); const float* rsp = r_s.data_ptr<float>();
  const float* ryp = r_y.data_ptr<float>(); const float* rbp = r_b.data_ptr<float>();
  const float* rnp = r_n.data_ptr<float>(); const float* rbiasp = r_bias.data_ptr<float>();
  const float* kcp = k_c.data_ptr<float>(); const float* rcp = r_c.data_ptr<float>();
  const float alpha_logit = logit_alpha.reshape({}).item<float>();
  const float lambda_log = log_lambda.reshape({}).item<float>();
  const float decay_logit = logit_c_decay.reshape({}).item<float>();
  const float suppress_logit = logit_c_suppress.reshape({}).item<float>();
  const float alpha = sigmoidf(alpha_logit), lam = softplusf(lambda_log);
  const float decay = sigmoidf(decay_logit), suppress = sigmoidf(suppress_logit);

  float* lep = next_local_elig.data_ptr<float>(); float* gep = next_global_elig.data_ptr<float>();
  float* dlp = dlocal.data_ptr<float>(); float* dgp = dglobal.data_ptr<float>();

  // Current-step VJPs are independent across B*T. Compute their matrix
  // products once with BLAS, rather than reconstructing every output-row
  // cotangent inside every input-channel iteration.
  auto gate_tensor = torch::clamp(gate_pre_tape / 6.0 + 0.5, 0.0, 1.0);
  auto novelty_tensor = torch::tanh(torch::abs(ay_tape - bpre));
  auto p_tensor = gate_tensor * epre;
  auto write_gradient = gwrite_out + gbn_out * lam;
  auto plastic_gradient = gp_out + write_gradient * ay_tape;
  auto novelty_gradient = gnov_out + gcpost_out * (1.0f - decay) * (1.0f - epre);
  auto difference_gradient = novelty_gradient * (1.0f - novelty_tensor.square()) * torch::sign(ay_tape - bpre);
  auto expression_gradient = gay_out + write_gradient * p_tensor + difference_gradient;
  auto gate_gradient = plastic_gradient * epre *
      ((gate_pre_tape > -3.0) & (gate_pre_tape < 3.0)).to(torch::kFloat32) * (1.0f / 6.0f);
  auto flat_expression = expression_gradient.reshape({B * T, H});
  auto flat_gate = gate_gradient.reshape({B * T, H});
  auto flat_eg = torch::cat({flat_expression, flat_gate}, 1);
  auto y_gradient = gy_out + torch::mm(flat_eg, torch::cat({A, Ug}, 0)).reshape({B, T, H});
  auto ypre_gradient = y_gradient * (1.0f - y_tape.square());
  auto incoming_budget = (gbn_out * (1.0f - alpha) - difference_gradient + ypre_gradient).contiguous();
  auto incoming_energy = (ge_out + plastic_gradient * gate_tensor - gcpost_out * (1.0f - decay) * novelty_tensor).contiguous();
  auto incoming_saturation = (gcpost_out * decay).contiguous();
  auto flat_x = inputs.reshape({B * T, I});
  auto flat_y = y_tape.reshape({B * T, H});
  auto flat_ypre = ypre_gradient.reshape({B * T, H});
  auto flat_yg = torch::cat({flat_ypre, flat_gate}, 1);
  auto dWWg = torch::mm(flat_yg.t(), flat_x);
  dW = dWWg.slice(0, 0, H).contiguous();
  dWg = dWWg.slice(0, H, 2 * H).contiguous();
  auto dAUg = torch::mm(flat_eg.t(), flat_y);
  dA = dAUg.slice(0, 0, H).contiguous();
  dUg = dAUg.slice(0, H, 2 * H).contiguous();
  dWg_bias = flat_gate.sum(0);
  grad_input = torch::mm(flat_yg, torch::cat({W, Wg}, 0)).reshape({B, T, I});
  dlocal[1].copy_(gbn_out.sum(torch::IntArrayRef({0, 1})));
  dglobal[0].copy_((gbn_out * (-bpre) * alpha * (1.0f - alpha)).sum());
  dglobal[1].copy_((gbn_out * (p_tensor * ay_tape) * sigmoidf(lambda_log)).sum());
  dglobal[2].copy_((gcpost_out * (cpre - novelty_tensor * (1.0f - epre)) * decay * (1.0f - decay)).sum());
  const float* ibp = incoming_budget.data_ptr<float>();
  const float* iep = incoming_energy.data_ptr<float>();
  const float* icp = incoming_saturation.data_ptr<float>();

  auto response = torch::empty({B, H}, opts);
  auto multiplier = torch::empty({B, H}, opts);
  auto future = torch::empty({B, T, H}, opts);
  auto suffix = torch::empty({B, T, H}, opts);
  auto local_grad_bh = torch::zeros({B, H, 16}, opts);
  auto global_grad_bh = torch::zeros({B, H, 4}, opts);
  float* responsep = response.data_ptr<float>();
  float* multiplierp = multiplier.data_ptr<float>();
  float* futurep = future.data_ptr<float>();
  float* suffixp = suffix.data_ptr<float>();
  float* lg_bhp = local_grad_bh.data_ptr<float>();
  float* gg_bhp = global_grad_bh.data_ptr<float>();

  const float sig_lam = sigmoidf(lambda_log);
  const float d_alpha = alpha * (1.0f - alpha);
  const float d_decay = decay * (1.0f - decay);
  const float d_suppress = suppress * (1.0f - suppress);

  // Analytic Jacobian trace scan + fused reverse future/suffix scan across (bi, h):
  // replaces the single-threaded 23-lane OnlineDual forward-mode loop (~10x fewer FLOPs
  // per element) and parallelizes across all B*H independent state lanes!
  at::parallel_for(0, B * H, 16, [&](int64_t task0, int64_t task1) {
    std::vector<float> j_col(T);
    for (int64_t task = task0; task < task1; ++task) {
      const int64_t bi = task / H;
      const int64_t h = task % H;
      const float a_diag = Ap[h * H + h];
      const float ug_diag = Ugp[h * H + h];
      const float kappa = softplusf(logkp[h]);
      const float sig_kappa = sigmoidf(logkp[h]);
      const float recover = sigmoidf(logrp[h]);
      const float rec_prior = recover * (1.0f - recover);
      const float ks_h = ksp[h], ky_h = kyp[h], kb_h = kbp[h], kn_h = knp[h], kbias_h = kbiasp[h];
      const float rs_h = rsp[h], ry_h = ryp[h], rb_h = rbp[h], rn_h = rnp[h], rbias_h = rbiasp[h];
      const float ksat_h = kcp[h], rsat_h = rcp[h];

      const int64_t lbase = ((bi * H + h) * 3) * 16;
      const int64_t gbase = ((bi * H + h) * 3) * 4;
      float lb[16], le[16], ls_arr[16], lg_acc[16];
      float gb_arr[4], ge_arr[4], gs_arr[4], gg_acc[4];
      for (int p = 0; p < 16; ++p) {
        lb[p] = lep[lbase + p];
        le[p] = lep[lbase + 16 + p];
        ls_arr[p] = lep[lbase + 32 + p];
        lg_acc[p] = 0.0f;
      }
      for (int p = 0; p < 4; ++p) {
        gb_arr[p] = gep[gbase + p];
        ge_arr[p] = gep[gbase + 4 + p];
        gs_arr[p] = gep[gbase + 8 + p];
        gg_acc[p] = 0.0f;
      }

      for (int64_t ti = 0; ti < T; ++ti) {
        const int64_t off = (bi * T + ti) * H + h;
        const float b0 = bp[off], e0 = ep[off], c0 = cp[off];
        const float y = yp[off], ay = ayp[off], pre = gateprep[off];
        const float ib = ibp[off], ie = iep[off], iz = icp[off];

        const float gate = hardsigmoidf(pre);
        const float slope = (pre > -3.0f && pre < 3.0f) ? (1.0f / 6.0f) : 0.0f;
        const float delta = ay - b0;
        const float novelty = std::tanh(std::fabs(delta));
        const float sign = delta > 0.0f ? 1.0f : (delta < 0.0f ? -1.0f : 0.0f);
        const float one_minus_e = 1.0f - e0;
        const float next_sat = decay * c0 + (1.0f - decay) * novelty * one_minus_e;
        const float neff = novelty * (1.0f - suppress * next_sat);
        const float tb = std::tanh(b0);
        const float k = ks_h * gate + ky_h * y + kb_h * tb + kn_h * neff + kbias_h + ksat_h * next_sat;
        const float r = rs_h * gate + ry_h * y + rb_h * tb + rn_h * neff + rbias_h + rsat_h * next_sat;
        const float tk = std::tanh(k);
        const float tr = std::tanh(r);
        const float ek = std::exp(0.5f * tk);
        const float er = std::exp(0.5f * tr);
        const float cost = kappa * ek;
        const float raw_recovery = recover * er;
        const float recovery = std::min(std::max(raw_recovery, 0.0f), 1.0f);
        const float rec_open = (raw_recovery > 0.0f && raw_recovery < 1.0f) ? 1.0f : 0.0f;
        const float plasticity = gate * e0;
        const float raw_energy = e0 + recovery * one_minus_e - cost * plasticity;
        const float e_open = (raw_energy > 0.0f && raw_energy < 1.0f) ? 1.0f : 0.0f;
        const float ck = cost * 0.5f * (1.0f - tk * tk);
        const float cr = raw_recovery * 0.5f * (1.0f - tr * tr) * rec_open;
        const float kfac = -ck * plasticity * e_open;
        const float rfac = cr * one_minus_e * e_open;

        const float dy0 = 1.0f - y * y;
        const float dx0 = dy0 * a_diag;
        const float dg0 = slope * dy0 * ug_diag;
        const float dn0 = (1.0f - novelty * novelty) * sign * (dx0 - 1.0f);
        const float dns0 = (1.0f - decay) * one_minus_e * dn0;
        const float dneff0 = dn0 * (1.0f - suppress * next_sat) - novelty * suppress * dns0;
        const float dtb0 = 1.0f - tb * tb;
        const float dk0 = ks_h * dg0 + ky_h * dy0 + kb_h * dtb0 + kn_h * dneff0 + ksat_h * dns0;
        const float dr0 = rs_h * dg0 + ry_h * dy0 + rb_h * dtb0 + rn_h * dneff0 + rsat_h * dns0;
        const float dp0 = e0 * dg0;
        const float jb0 = (1.0f - alpha) + lam * (dp0 * ay + plasticity * dx0);
        const float je0 = rfac * dr0 + kfac * dk0 - cost * dp0 * e_open;
        const float dns1 = -(1.0f - decay) * novelty;
        const float dneff1 = -novelty * suppress * dns1;
        const float jb1 = lam * gate * ay;
        const float je1 = (1.0f - recovery - cost * gate) * e_open +
                          rfac * (rn_h * dneff1 + rsat_h * dns1) +
                          kfac * (kn_h * dneff1 + ksat_h * dns1);
        const float dneff2 = -novelty * suppress * decay;
        const float je2 = rfac * (rn_h * dneff2 + rsat_h * decay) +
                          kfac * (kn_h * dneff2 + ksat_h * decay);
        const float dns21 = (c0 - novelty * one_minus_e) * d_decay;
        const float dneff21 = -novelty * suppress * dns21;
        const float dneff22 = -novelty * next_sat * d_suppress;

        auto step_lane = [&](float& eb, float& ee, float& es, float& g,
                             float db, float de, float ds) {
          g += ib * eb + ie * ee + iz * es;
          const float nb_v = jb0 * eb + jb1 * ee + db;
          const float ne_v = je0 * eb + je1 * ee + je2 * es + de;
          const float ns_v = dns0 * eb + dns1 * ee + decay * es + ds;
          eb = nb_v; ee = ne_v; es = ns_v;
        };

        step_lane(lb[0], le[0], ls_arr[0], lg_acc[0],
                  lam * e0 * slope * ay,
                  slope * (rs_h * rfac + ks_h * kfac - cost * e0 * e_open), 0.0f);
        step_lane(lb[1], le[1], ls_arr[1], lg_acc[1], 1.0f, 0.0f, 0.0f);
        step_lane(lb[2], le[2], ls_arr[2], lg_acc[2], 0.0f, -sig_kappa * ek * plasticity * e_open, 0.0f);
        step_lane(lb[3], le[3], ls_arr[3], lg_acc[3], 0.0f, rec_prior * er * rec_open * one_minus_e * e_open, 0.0f);
        step_lane(lb[4], le[4], ls_arr[4], lg_acc[4], 0.0f, kfac * gate, 0.0f);
        step_lane(lb[5], le[5], ls_arr[5], lg_acc[5], 0.0f, kfac * y, 0.0f);
        step_lane(lb[6], le[6], ls_arr[6], lg_acc[6], 0.0f, kfac * tb, 0.0f);
        step_lane(lb[7], le[7], ls_arr[7], lg_acc[7], 0.0f, kfac * neff, 0.0f);
        step_lane(lb[8], le[8], ls_arr[8], lg_acc[8], 0.0f, kfac, 0.0f);
        step_lane(lb[9], le[9], ls_arr[9], lg_acc[9], 0.0f, rfac * gate, 0.0f);
        step_lane(lb[10], le[10], ls_arr[10], lg_acc[10], 0.0f, rfac * y, 0.0f);
        step_lane(lb[11], le[11], ls_arr[11], lg_acc[11], 0.0f, rfac * tb, 0.0f);
        step_lane(lb[12], le[12], ls_arr[12], lg_acc[12], 0.0f, rfac * neff, 0.0f);
        step_lane(lb[13], le[13], ls_arr[13], lg_acc[13], 0.0f, rfac, 0.0f);
        step_lane(lb[14], le[14], ls_arr[14], lg_acc[14], 0.0f, kfac * next_sat, 0.0f);
        step_lane(lb[15], le[15], ls_arr[15], lg_acc[15], 0.0f, rfac * next_sat, 0.0f);

        step_lane(gb_arr[0], ge_arr[0], gs_arr[0], gg_acc[0], -b0 * d_alpha, 0.0f, 0.0f);
        step_lane(gb_arr[1], ge_arr[1], gs_arr[1], gg_acc[1], plasticity * ay * sig_lam, 0.0f, 0.0f);
        step_lane(gb_arr[2], ge_arr[2], gs_arr[2], gg_acc[2], 0.0f,
                  rfac * (rn_h * dneff21 + rsat_h * dns21) + kfac * (kn_h * dneff21 + ksat_h * dns21),
                  dns21);
        step_lane(gb_arr[3], ge_arr[3], gs_arr[3], gg_acc[3], 0.0f,
                  rfac * rn_h * dneff22 + kfac * kn_h * dneff22, 0.0f);

        j_col[ti] = jb0;
      }

      for (int p = 0; p < 16; ++p) {
        lep[lbase + p] = lb[p];
        lep[lbase + 16 + p] = le[p];
        lep[lbase + 32 + p] = ls_arr[p];
        lg_bhp[(bi * H + h) * 16 + p] = lg_acc[p];
      }
      for (int p = 0; p < 4; ++p) {
        gep[gbase + p] = gb_arr[p];
        gep[gbase + 4 + p] = ge_arr[p];
        gep[gbase + 8 + p] = gs_arr[p];
        gg_bhp[(bi * H + h) * 4 + p] = gg_acc[p];
      }

      float carry = 0.0f, product = 1.0f;
      for (int64_t ti = T; ti-- > 0;) {
        const int64_t off = (bi * T + ti) * H + h;
        futurep[off] = carry;
        suffixp[off] = product;
        carry = ibp[off] + j_col[ti] * carry;
        product = j_col[ti] * product;
      }
      responsep[bi * H + h] = carry;
      multiplierp[bi * H + h] = product;
    }
  });

  dlocal.add_(local_grad_bh.sum(0).transpose(0, 1));
  dglobal.add_(global_grad_bh.sum(torch::IntArrayRef({0, 1})));
  auto slope = ((gate_pre_tape > -3.0) & (gate_pre_tape < 3.0)).to(torch::kFloat32) / 6.0;
  auto common = lam * epre;
  auto coefficient_g = common * ay_tape * slope;
  auto coefficient_a = common * gate_tensor;
  auto coefficient_w = common * (1.0f - y_tape.square()) *
      (ay_tape * slope * Ug.diagonal() + gate_tensor * A.diagonal());
  auto contract = [&](const torch::Tensor& initial, const torch::Tensor& coefficient,
                      const torch::Tensor& values, torch::Tensor& gradient) {
    auto final = torch::baddbmm(initial * multiplier.unsqueeze(-1),
                               (coefficient * suffix).transpose(1, 2), values);
    gradient.add_(torch::bmm(response.transpose(0, 1).unsqueeze(1),
                            initial.transpose(0, 1)).squeeze(1));
    gradient.addmm_((coefficient * future).reshape({B * T, H}).t(),
                    values.reshape({B * T, values.size(2)}));
    return final;
  };
  next_w_elig = contract(w_elig, coefficient_w, inputs, dW);
  next_a_elig = contract(a_elig, coefficient_a, y_tape, dA);
  next_wg_elig = contract(wg_elig, coefficient_g, inputs, dWg);
  next_ug_elig = contract(ug_elig, coefficient_g, y_tape, dUg);

  return {
      next_w_elig, next_a_elig, next_wg_elig, next_ug_elig, next_local_elig,
      next_global_elig, grad_input, dW, dA, dWg, dUg, dWg_bias + dlocal[0],
      dlocal[1], dglobal[0].reshape_as(logit_alpha), dglobal[1].reshape_as(log_lambda),
      dlocal[2], dlocal[3], dlocal[4], dlocal[5], dlocal[6], dlocal[7], dlocal[8],
      dlocal[9], dlocal[10], dlocal[11], dlocal[12], dlocal[13],
      dglobal[2].reshape_as(logit_c_decay), dlocal[14], dlocal[15],
      dglobal[3].reshape_as(logit_c_suppress)};
}

torch::Tensor permanent_delta_scan_cpu(
    torch::Tensor key, torch::Tensor value, torch::Tensor beta) {
  key = key.contiguous(); value = value.contiguous(); beta = beta.contiguous();
  const int64_t B = key.size(0), T = key.size(1), H = key.size(2);
  auto opts = key.options().dtype(torch::kFloat32);
  torch::Tensor output = torch::empty({B, T, H}, opts);
  if (B == 0 || T == 0 || H == 0) return output;
  const float* kp = key.data_ptr<float>();
  const float* vp = value.data_ptr<float>();
  const float* bp = beta.data_ptr<float>();
  float* op = output.data_ptr<float>();

  constexpr int64_t BR = 32;
  const int64_t nr = (H + BR - 1) / BR;
  at::parallel_for(0, B * nr, 1, [&](int64_t task0, int64_t task1) {
    std::vector<float> state_slab(BR * H);
    for (int64_t task = task0; task < task1; ++task) {
      const int64_t bi = task / nr;
      const int64_t r0 = (task % nr) * BR;
      const int64_t rows = std::min<int64_t>(BR, H - r0);
      std::fill(state_slab.begin(), state_slab.begin() + rows * H, 0.0f);
      for (int64_t t = 0; t < T; ++t) {
        const int64_t off = (bi * T + t) * H;
        const float* kt = kp + off;
        const float* vt = vp + off;
        const float bt = bp[bi * T + t];
        for (int64_t r = 0; r < rows; ++r) {
          float* srow = state_slab.data() + r * H;
          const float recon = dot8(srow, kt, H);
          op[off + r0 + r] = recon;
          const float scaled_error = bt * (vt[r0 + r] - recon);
          for (int64_t col = 0; col < H; ++col) {
            srow[col] += scaled_error * kt[col];
          }
        }
      }
    }
  });
  return output;
}

std::vector<torch::Tensor> permanent_delta_scan_bwd_cpu(
    torch::Tensor key, torch::Tensor value, torch::Tensor beta, torch::Tensor grad_output) {
  key = key.contiguous(); value = value.contiguous(); beta = beta.contiguous();
  grad_output = grad_output.contiguous();
  const int64_t B = key.size(0), T = key.size(1), H = key.size(2);
  auto opts = key.options().dtype(torch::kFloat32);
  torch::Tensor dkey = torch::zeros({B, T, H}, opts);
  torch::Tensor dvalue = torch::zeros({B, T, H}, opts);
  torch::Tensor dbeta = torch::zeros({B, T}, opts);
  const float* kp = key.data_ptr<float>();
  const float* vp = value.data_ptr<float>();
  const float* bp = beta.data_ptr<float>();
  const float* gp = grad_output.data_ptr<float>();
  float* dkp = dkey.data_ptr<float>();
  float* dvp = dvalue.data_ptr<float>();
  float* dbp = dbeta.data_ptr<float>();

  #pragma omp parallel for schedule(static) if (B > 1)
  for (int64_t bi = 0; bi < B; ++bi) {
    std::vector<float> state(H * H, 0.0f);
    std::vector<float> state_tape(T * H * H, 0.0f);
    std::vector<float> recon_tape(T * H, 0.0f);
    for (int64_t t = 0; t < T; ++t) {
      std::copy(state.begin(), state.end(), state_tape.begin() + t * H * H);
      const int64_t off = (bi * T + t) * H;
      for (int64_t row = 0; row < H; ++row) {
        float recon = 0.0f;
        for (int64_t col = 0; col < H; ++col) {
          recon += state[row * H + col] * kp[off + col];
        }
        recon_tape[t * H + row] = recon;
      }
      const float bt = bp[bi * T + t];
      for (int64_t row = 0; row < H; ++row) {
        const float scaled_error = bt * (vp[off + row] - recon_tape[t * H + row]);
        for (int64_t col = 0; col < H; ++col) {
          state[row * H + col] += scaled_error * kp[off + col];
        }
      }
    }

    std::vector<float> adjoint(H * H, 0.0f);
    std::vector<float> ak(H, 0.0f);
    for (int64_t t = T - 1; t >= 0; --t) {
      const int64_t off = (bi * T + t) * H;
      const float* state_i = state_tape.data() + t * H * H;
      const float bt = bp[bi * T + t];
      for (int64_t row = 0; row < H; ++row) {
        float sum = 0.0f;
        for (int64_t col = 0; col < H; ++col) {
          sum += adjoint[row * H + col] * kp[off + col];
        }
        ak[row] = sum;
        dvp[off + row] = bt * sum;
        dbp[bi * T + t] += sum * (vp[off + row] - recon_tape[t * H + row]);
      }
      for (int64_t col = 0; col < H; ++col) {
        float grad = 0.0f;
        for (int64_t row = 0; row < H; ++row) {
          grad += state_i[row * H + col] * gp[off + row];
          grad += bt * adjoint[row * H + col] * vp[off + row];
          grad -= bt * state_i[row * H + col] * ak[row];
          grad -= bt * adjoint[row * H + col] * recon_tape[t * H + row];
        }
        dkp[off + col] = grad;
      }
      for (int64_t row = 0; row < H; ++row) {
        for (int64_t col = 0; col < H; ++col) {
          adjoint[row * H + col] =
              gp[off + row] * kp[off + col]
              + adjoint[row * H + col]
              - bt * ak[row] * kp[off + col];
        }
      }
    }
  }
  return {dkey, dvalue, dbeta};
}

torch::Tensor local_field_gather_cpu(torch::Tensor inputs, torch::Tensor patch) {
  inputs = inputs.contiguous(); patch = patch.contiguous();
  const int64_t B = inputs.size(0), N = inputs.size(1), D = inputs.size(2);
  const int64_t M = patch.size(0), K = patch.size(1);
  torch::Tensor output = torch::empty({B, M, K, D}, inputs.options().dtype(torch::kFloat32));
  if (B == 0 || M == 0 || K == 0 || D == 0) return output;
  const float* xp = inputs.data_ptr<float>();
  const int64_t* pp = patch.data_ptr<int64_t>();
  float* op = output.data_ptr<float>();
  at::parallel_for(0, B * M, 16, [&](int64_t begin, int64_t end) {
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t bi = idx / M;
      const int64_t cell = idx % M;
      for (int64_t neighbor = 0; neighbor < K; ++neighbor) {
        int64_t source = pp[cell * K + neighbor];
        if (source < 0) source += N;
        std::memcpy(
            op + ((bi * M + cell) * K + neighbor) * D,
            xp + (bi * N + source) * D,
            D * sizeof(float));
      }
    }
  });
  return output;
}

torch::Tensor local_field_gather_bwd_cpu(
    torch::Tensor grad_output, torch::Tensor patch, int64_t cells) {
  grad_output = grad_output.contiguous(); patch = patch.contiguous();
  const int64_t B = grad_output.size(0), N = grad_output.size(1);
  const int64_t K = grad_output.size(2), D = grad_output.size(3);
  torch::Tensor grad_inputs = torch::zeros({B, cells, D}, grad_output.options().dtype(torch::kFloat32));
  const float* gp = grad_output.data_ptr<float>();
  const int64_t* pp = patch.data_ptr<int64_t>();
  float* xp = grad_inputs.data_ptr<float>();
  #pragma omp parallel for schedule(static) if (B > 1)
  for (int64_t bi = 0; bi < B; ++bi) {
    for (int64_t cell = 0; cell < N; ++cell) {
      for (int64_t neighbor = 0; neighbor < K; ++neighbor) {
        const int64_t source = pp[cell * K + neighbor];
        for (int64_t dim = 0; dim < D; ++dim) {
          xp[(bi * cells + source) * D + dim] +=
              gp[((bi * N + cell) * K + neighbor) * D + dim];
        }
      }
    }
  }
  return grad_inputs;
}



// ---------------------------------------------------------------------------
// LONG memory scan, CPU inference (FP32): the expectation, prediction-error,
// retention and long recurrences of kernels/long.py fused_long_scan_from_state
// in one pass, elementwise in the same operation order (``-ffp-contract=off``).
// Returns (long [B,T,H], long_final, expected_final, retention_final).
template <typename scalar_t>
void dabsn_long_scan_infer_impl(
    const torch::Tensor& write, const torch::Tensor& plasticity,
    const torch::Tensor& l0, const torch::Tensor& e0, const torch::Tensor& r0,
    torch::Tensor& out, torch::Tensor& lf, torch::Tensor& ef, torch::Tensor& rf,
    at::ScalarType out_dtype, at::ScalarType state_dtype,
    double retain_d, double eretain_d, double rdecay_d, double rstrength_d) {
  using compute_t = at::opmath_type<scalar_t>;
  const int64_t B = write.size(0), T = write.size(1), H = write.size(2);
  torch::Tensor l0_c = (state_dtype == out_dtype) ? l0 : l0.to(at::CppTypeToScalarType<compute_t>::value).contiguous();
  torch::Tensor e0_c = (state_dtype == out_dtype) ? e0 : e0.to(at::CppTypeToScalarType<compute_t>::value).contiguous();
  torch::Tensor r0_c = (state_dtype == out_dtype) ? r0 : r0.to(at::CppTypeToScalarType<compute_t>::value).contiguous();
  const bool same_state_dtype = (state_dtype == out_dtype);

  const compute_t retain = static_cast<compute_t>(retain_d);
  const compute_t er = static_cast<compute_t>(eretain_d);
  const compute_t rd = static_cast<compute_t>(rdecay_d);
  const compute_t rs = static_cast<compute_t>(rstrength_d);
  const compute_t one_er = static_cast<compute_t>(1) - er;
  const compute_t one_rd = static_cast<compute_t>(1) - rd;
  const compute_t one_retain = static_cast<compute_t>(1) - retain;

  const scalar_t* W = write.data_ptr<scalar_t>();
  const scalar_t* Pp = plasticity.data_ptr<scalar_t>();
  scalar_t* O = out.data_ptr<scalar_t>();

  torch::Tensor lf_c = same_state_dtype ? lf : torch::empty({B, H}, l0_c.options());
  torch::Tensor ef_c = same_state_dtype ? ef : torch::empty({B, H}, e0_c.options());
  torch::Tensor rf_c = same_state_dtype ? rf : torch::empty({B, H}, r0_c.options());

  constexpr int64_t BH = 64;
  const int64_t nh = (H + BH - 1) / BH;
  at::parallel_for(0, B * nh, 1, [&](int64_t task0, int64_t task1) {
    alignas(32) compute_t L[BH], E[BH], R[BH];
    for (int64_t task = task0; task < task1; ++task) {
      const int64_t b = task / nh;
      const int64_t h0 = (task % nh) * BH;
      const int64_t w_len = std::min<int64_t>(BH, H - h0);
      if (same_state_dtype) {
        const scalar_t* L0s = l0.data_ptr<scalar_t>() + b * H + h0;
        const scalar_t* E0s = e0.data_ptr<scalar_t>() + b * H + h0;
        const scalar_t* R0s = r0.data_ptr<scalar_t>() + b * H + h0;
        for (int64_t k = 0; k < w_len; ++k) {
          L[k] = static_cast<compute_t>(L0s[k]);
          E[k] = static_cast<compute_t>(E0s[k]);
          R[k] = static_cast<compute_t>(R0s[k]);
        }
      } else {
        const compute_t* L0c = l0_c.data_ptr<compute_t>() + b * H + h0;
        const compute_t* E0c = e0_c.data_ptr<compute_t>() + b * H + h0;
        const compute_t* R0c = r0_c.data_ptr<compute_t>() + b * H + h0;
        for (int64_t k = 0; k < w_len; ++k) {
          L[k] = L0c[k]; E[k] = E0c[k]; R[k] = R0c[k];
        }
      }

      for (int64_t t = 0; t < T; ++t) {
        const int64_t base = (b * T + t) * H + h0;
        int64_t k = 0;
        if constexpr (std::is_same_v<compute_t, float>) {
          constexpr int64_t SW = SimdF32::kWidth;
          const SimdF32 v_er = SimdF32::splat(er);
          const SimdF32 v_one_er = SimdF32::splat(one_er);
          const SimdF32 v_rd = SimdF32::splat(rd);
          const SimdF32 v_one_rd = SimdF32::splat(one_rd);
          const SimdF32 v_ret = SimdF32::splat(retain);
          const SimdF32 v_one_ret_rs = SimdF32::splat(one_retain * rs);
          const SimdF32 v_one = SimdF32::splat(1.0f);
          for (; k + SW <= w_len; k += SW) {
            const SimdF32 wv = SimdF32::load_as_f32(W + base + k);
            const SimdF32 pv = SimdF32::load_as_f32(Pp + base + k);
            SimdF32 ev = SimdF32::load(E + k);
            SimdF32 rv = SimdF32::load(R + k);
            SimdF32 lv = SimdF32::load(L + k);

            const SimdF32 pe = SimdF32::fast_tanh(SimdF32::abs(SimdF32::sub(wv, ev)));
            ev = SimdF32::add(SimdF32::mul(v_er, ev), SimdF32::mul(v_one_er, wv));
            rv = SimdF32::add(SimdF32::mul(v_rd, rv), SimdF32::mul(v_one_rd, SimdF32::sub(v_one, pe)));
            const SimdF32 eff = SimdF32::add(v_ret, SimdF32::mul(v_one_ret_rs, rv));
            const SimdF32 upd = SimdF32::mul(SimdF32::sub(v_one, eff), SimdF32::mul(SimdF32::mul(pv, pe), wv));
            lv = SimdF32::add(SimdF32::mul(eff, lv), upd);

            SimdF32::store(E + k, ev);
            SimdF32::store(R + k, rv);
            SimdF32::store(L + k, lv);
            if constexpr (std::is_same_v<scalar_t, float>) {
              SimdF32::store(O + base + k, lv);
            } else {
              for (int64_t m = 0; m < SW; ++m) O[base + k + m] = static_cast<scalar_t>(L[k + m]);
            }
          }
        }
        for (; k < w_len; ++k) {
          const compute_t w = static_cast<compute_t>(W[base + k]);
          const compute_t e_prev = E[k];
          E[k] = er * E[k] + one_er * w;
          compute_t pe;
          if constexpr (std::is_same_v<compute_t, float>) {
            pe = fast_tanhf(std::fabs(w - e_prev));
          } else {
            pe = std::tanh(std::fabs(w - e_prev));
          }
          const compute_t ps = static_cast<compute_t>(Pp[base + k]) * pe;
          R[k] = rd * R[k] + one_rd * (static_cast<compute_t>(1) - pe);
          const compute_t eff = retain + one_retain * rs * R[k];
          const compute_t upd = (static_cast<compute_t>(1) - eff) * (ps * w);
          L[k] = eff * L[k] + upd;
          O[base + k] = static_cast<scalar_t>(L[k]);
        }
      }
      if (same_state_dtype) {
        scalar_t* LFs = lf.data_ptr<scalar_t>() + b * H + h0;
        scalar_t* EFs = ef.data_ptr<scalar_t>() + b * H + h0;
        scalar_t* RFs = rf.data_ptr<scalar_t>() + b * H + h0;
        for (int64_t k = 0; k < w_len; ++k) {
          LFs[k] = static_cast<scalar_t>(L[k]);
          EFs[k] = static_cast<scalar_t>(E[k]);
          RFs[k] = static_cast<scalar_t>(R[k]);
        }
      } else {
        compute_t* LFc = lf_c.data_ptr<compute_t>() + b * H + h0;
        compute_t* EFc = ef_c.data_ptr<compute_t>() + b * H + h0;
        compute_t* RFc = rf_c.data_ptr<compute_t>() + b * H + h0;
        for (int64_t k = 0; k < w_len; ++k) {
          LFc[k] = L[k]; EFc[k] = E[k]; RFc[k] = R[k];
        }
      }
    }
  });
  if (!same_state_dtype) {
    lf.copy_(lf_c);
    ef.copy_(ef_c);
    rf.copy_(rf_c);
  }
}

std::vector<torch::Tensor> dabsn_long_scan_infer_cpu(
    torch::Tensor write, torch::Tensor plasticity,
    torch::Tensor l0, torch::Tensor e0, torch::Tensor r0,
    double retain_d, double eretain_d, double rdecay_d, double rstrength_d) {
  const auto out_dtype = write.scalar_type();
  const auto state_dtype = l0.scalar_type();
  write = write.contiguous();
  plasticity = plasticity.to(out_dtype).contiguous();
  l0 = l0.contiguous();
  e0 = e0.to(state_dtype).contiguous();
  r0 = r0.to(state_dtype).contiguous();
  const int64_t B = write.size(0), T = write.size(1), H = write.size(2);
  torch::Tensor out = torch::empty({B, T, H}, write.options());
  torch::Tensor lf = torch::empty({B, H}, l0.options());
  torch::Tensor ef = torch::empty({B, H}, e0.options());
  torch::Tensor rf = torch::empty({B, H}, r0.options());
  if (B == 0 || H == 0) return {out, lf, ef, rf};

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_dtype,
                                  "dabsn_long_scan_infer_cpu", [&] {
    dabsn_long_scan_infer_impl<scalar_t>(
        write, plasticity, l0, e0, r0, out, lf, ef, rf,
        out_dtype, state_dtype, retain_d, eretain_d, rdecay_d, rstrength_d);
  });
  return {out, lf, ef, rf};
}

// Fused CPU training LONG forward + checkpointed analytic reverse backward:
// replaces 3 separate linrec scans + ~15 elementwise passes with ONE unit-stride
// SIMD pass and checkpoints (L, E, R) every CL=256 steps (eliminating [B, T, H]
// eprev/rseq tapes!).
std::vector<torch::Tensor> dabsn_long_scan_train_cpu(
    torch::Tensor write, torch::Tensor plasticity,
    torch::Tensor l0, torch::Tensor e0, torch::Tensor r0,
    double retain_d, double eretain_d, double rdecay_d, double rstrength_d) {
  write = write.contiguous(); plasticity = plasticity.contiguous();
  l0 = l0.contiguous(); e0 = e0.contiguous(); r0 = r0.contiguous();
  const int64_t B = write.size(0), T = write.size(1), H = write.size(2);
  constexpr int64_t CL = 256;
  const int64_t NC = std::max<int64_t>(1, (T + CL - 1) / CL);
  const float retain = (float)retain_d, er = (float)eretain_d, rd = (float)rdecay_d,
              rs = (float)rstrength_d;
  const float one_er = 1.0f - er, one_rd = 1.0f - rd, one_retain = 1.0f - retain;
  auto opts = write.options().dtype(torch::kFloat32);
  torch::Tensor out = torch::empty({B, T, H}, opts);
  torch::Tensor lf = torch::empty({B, H}, opts);
  torch::Tensor ef = torch::empty({B, H}, opts);
  torch::Tensor rf = torch::empty({B, H}, opts);
  torch::Tensor ckpt = torch::empty({B, NC, 3, H}, opts);
  const float* W = write.data_ptr<float>(); const float* Pp = plasticity.data_ptr<float>();
  const float* L0 = l0.data_ptr<float>(); const float* E0 = e0.data_ptr<float>();
  const float* R0 = r0.data_ptr<float>();
  float* O = out.data_ptr<float>(); float* LF = lf.data_ptr<float>();
  float* EF = ef.data_ptr<float>(); float* RF = rf.data_ptr<float>();
  float* CK = ckpt.data_ptr<float>();

  constexpr int64_t BH = 64;
  const int64_t nh = (H + BH - 1) / BH;
  if (B > 0 && H > 0) {
    at::parallel_for(0, B * nh, 1, [&](int64_t task0, int64_t task1) {
      float L[BH], E[BH], R[BH];
      for (int64_t task = task0; task < task1; ++task) {
        const int64_t b = task / nh;
        const int64_t h0 = (task % nh) * BH;
        const int64_t w_len = std::min<int64_t>(BH, H - h0);
        for (int64_t k = 0; k < w_len; ++k) {
          L[k] = L0[b * H + h0 + k];
          E[k] = E0[b * H + h0 + k];
          R[k] = R0[b * H + h0 + k];
        }
        for (int64_t ch = 0; ch < NC; ++ch) {
          float* ck_base = CK + ((b * NC + ch) * 3) * H + h0;
          for (int64_t k = 0; k < w_len; ++k) {
            ck_base[0 * H + k] = L[k];
            ck_base[1 * H + k] = E[k];
            ck_base[2 * H + k] = R[k];
          }
          const int64_t t0 = ch * CL;
          const int64_t t1 = std::min<int64_t>(t0 + CL, T);
          for (int64_t t = t0; t < t1; ++t) {
            const int64_t base = (b * T + t) * H + h0;
            constexpr int64_t SW = SimdF32::kWidth;
            const SimdF32 v_er = SimdF32::splat(er);
            const SimdF32 v_one_er = SimdF32::splat(one_er);
            const SimdF32 v_rd = SimdF32::splat(rd);
            const SimdF32 v_one_rd = SimdF32::splat(one_rd);
            const SimdF32 v_ret = SimdF32::splat(retain);
            const SimdF32 v_one_ret_rs = SimdF32::splat(one_retain * rs);
            const SimdF32 v_one = SimdF32::splat(1.0f);
            int64_t k = 0;
            for (; k + SW <= w_len; k += SW) {
              const SimdF32 wv = SimdF32::load(W + base + k);
              const SimdF32 pv = SimdF32::load(Pp + base + k);
              SimdF32 ev = SimdF32::load(E + k);
              SimdF32 rv = SimdF32::load(R + k);
              SimdF32 lv = SimdF32::load(L + k);
              const SimdF32 pe = SimdF32::fast_tanh(SimdF32::abs(SimdF32::sub(wv, ev)));
              ev = SimdF32::add(SimdF32::mul(v_er, ev), SimdF32::mul(v_one_er, wv));
              rv = SimdF32::add(SimdF32::mul(v_rd, rv), SimdF32::mul(v_one_rd, SimdF32::sub(v_one, pe)));
              const SimdF32 eff = SimdF32::add(v_ret, SimdF32::mul(v_one_ret_rs, rv));
              const SimdF32 upd = SimdF32::mul(SimdF32::sub(v_one, eff), SimdF32::mul(SimdF32::mul(pv, pe), wv));
              lv = SimdF32::add(SimdF32::mul(eff, lv), upd);
              SimdF32::store(E + k, ev);
              SimdF32::store(R + k, rv);
              SimdF32::store(L + k, lv);
              SimdF32::store(O + base + k, lv);
            }
            for (; k < w_len; ++k) {
              const float w = W[base + k];
              const float e_prev = E[k];
              E[k] = er * E[k] + one_er * w;
              const float pe = fast_tanhf(std::fabs(w - e_prev));
              const float ps = Pp[base + k] * pe;
              R[k] = rd * R[k] + one_rd * (1.0f - pe);
              const float eff = retain + one_retain * rs * R[k];
              const float upd = (1.0f - eff) * (ps * w);
              L[k] = eff * L[k] + upd;
              O[base + k] = L[k];
            }
          }
        }
        for (int64_t k = 0; k < w_len; ++k) {
          LF[b * H + h0 + k] = L[k];
          EF[b * H + h0 + k] = E[k];
          RF[b * H + h0 + k] = R[k];
        }
      }
    });
  }
  return {out, lf, ef, rf, ckpt};
}

std::vector<torch::Tensor> dabsn_long_scan_bwd_cpu(
    torch::Tensor write, torch::Tensor plasticity, torch::Tensor ckpt,
    torch::Tensor gout, torch::Tensor glf, torch::Tensor gef, torch::Tensor grf,
    double retain_d, double eretain_d, double rdecay_d, double rstrength_d) {
  write = write.contiguous(); plasticity = plasticity.contiguous(); ckpt = ckpt.contiguous();
  gout = gout.contiguous(); glf = glf.contiguous(); gef = gef.contiguous(); grf = grf.contiguous();
  const int64_t B = write.size(0), T = write.size(1), H = write.size(2);
  constexpr int64_t CL = 256;
  const int64_t NC = ckpt.size(1);
  const float R_p = (float)retain_d, ae = (float)eretain_d, ar = (float)rdecay_d,
              S_p = (float)rstrength_d;
  auto opts = write.options().dtype(torch::kFloat32);
  torch::Tensor dw = torch::empty({B, T, H}, opts);
  torch::Tensor dp = torch::empty({B, T, H}, opts);
  torch::Tensor dl0 = torch::empty({B, H}, opts);
  torch::Tensor de0 = torch::empty({B, H}, opts);
  torch::Tensor dr0 = torch::empty({B, H}, opts);
  constexpr int64_t BH = 64;
  const int64_t nh = std::max<int64_t>(1, (H + BH - 1) / BH);
  torch::Tensor dpar = torch::zeros({std::max<int64_t>(1, B * nh), 4}, opts);

  if (B == 0 || T == 0 || H == 0) {
    if (B > 0 && H > 0) {
      dl0.copy_(glf); de0.copy_(gef); dr0.copy_(grf);
    }
    return {dw, dp, dl0, de0, dr0, dpar.sum(0)};
  }

  const float* W = write.data_ptr<float>(); const float* Pp = plasticity.data_ptr<float>();
  const float* CK = ckpt.data_ptr<float>(); const float* GO = gout.data_ptr<float>();
  const float* GLF = glf.data_ptr<float>(); const float* GEF = gef.data_ptr<float>();
  const float* GRF = grf.data_ptr<float>();
  float* DW = dw.data_ptr<float>(); float* DP = dp.data_ptr<float>();
  float* DL0 = dl0.data_ptr<float>(); float* DE0 = de0.data_ptr<float>();
  float* DR0 = dr0.data_ptr<float>(); float* DPAR = dpar.data_ptr<float>();

  at::parallel_for(0, B * nh, 1, [&](int64_t task0, int64_t task1) {
    // 3 * 256 * 64 * 4 = 192 KB per thread in L2 cache!
    std::vector<float> lp_ch(CL * BH), ep_ch(CL * BH), rp_ch(CL * BH), rt_ch(CL * BH);
    float L[BH], E[BH], R[BH], cL[BH], ce[BH], cr[BH];
    float gR[BH], gae[BH], gar[BH], gS[BH];
    for (int64_t task = task0; task < task1; ++task) {
      const int64_t b = task / nh;
      const int64_t h0 = (task % nh) * BH;
      const int64_t w_len = std::min<int64_t>(BH, H - h0);
      for (int64_t k = 0; k < w_len; ++k) {
        cL[k] = GLF[b * H + h0 + k];
        ce[k] = GEF[b * H + h0 + k];
        cr[k] = GRF[b * H + h0 + k];
        gR[k] = 0.0f; gae[k] = 0.0f; gar[k] = 0.0f; gS[k] = 0.0f;
      }
      for (int64_t ch = NC - 1; ch >= 0; --ch) {
        const int64_t t0 = ch * CL;
        const int64_t t1 = std::min<int64_t>(t0 + CL, T);
        const float* ck_base = CK + ((b * NC + ch) * 3) * H + h0;
        for (int64_t k = 0; k < w_len; ++k) {
          L[k] = ck_base[0 * H + k];
          E[k] = ck_base[1 * H + k];
          R[k] = ck_base[2 * H + k];
        }
        for (int64_t t = t0; t < t1; ++t) {
          const int64_t s = (t - t0) * BH;
          const int64_t base = (b * T + t) * H + h0;
          for (int64_t k = 0; k < w_len; ++k) {
            const float w = W[base + k];
            lp_ch[s + k] = L[k];
            ep_ch[s + k] = E[k];
            rp_ch[s + k] = R[k];
            const float pe = fast_tanhf(std::fabs(w - E[k]));
            E[k] = ae * E[k] + (1.0f - ae) * w;
            R[k] = ar * R[k] + (1.0f - ar) * (1.0f - pe);
            rt_ch[s + k] = R[k];
            const float eff = R_p + (1.0f - R_p) * S_p * R[k];
            L[k] = eff * L[k] + (1.0f - eff) * (Pp[base + k] * pe * w);
          }
        }
        for (int64_t t = t1 - 1; t >= t0; --t) {
          const int64_t s = (t - t0) * BH;
          const int64_t base = (b * T + t) * H + h0;
          for (int64_t k = 0; k < w_len; ++k) {
            const float w = W[base + k];
            const float p = Pp[base + k];
            const float ep = ep_ch[s + k];
            const float lp = lp_ch[s + k];
            const float rp = rp_ch[s + k];
            const float rt = rt_ch[s + k];
            const float d = w - ep;
            const float pe = fast_tanhf(std::fabs(d));
            const float eff = R_p + (1.0f - R_p) * S_p * rt;
            const float u = p * pe * w;
            const float lam = GO[base + k] + cL[k];
            const float g_eff = lam * (lp - u);
            const float g_u = lam * (1.0f - eff);
            cL[k] = lam * eff;
            gR[k] += g_eff * (1.0f - S_p * rt);
            gS[k] += g_eff * (1.0f - R_p) * rt;
            const float lr_v = cr[k] + g_eff * (1.0f - R_p) * S_p;
            gar[k] += lr_v * (rp - (1.0f - pe));
            cr[k] = lr_v * ar;
            const float g_pe = g_u * p * w - lr_v * (1.0f - ar);
            DP[base + k] = g_u * pe * w;
            const float sgn = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
            const float g_d = g_pe * (1.0f - pe * pe) * sgn;
            gae[k] += ce[k] * (ep - w);
            DW[base + k] = g_u * p * pe + ce[k] * (1.0f - ae) + g_d;
            ce[k] = ce[k] * ae - g_d;
          }
        }
      }
      float sum_gR = 0.0f, sum_gae = 0.0f, sum_gar = 0.0f, sum_gS = 0.0f;
      for (int64_t k = 0; k < w_len; ++k) {
        DL0[b * H + h0 + k] = cL[k];
        DE0[b * H + h0 + k] = ce[k];
        DR0[b * H + h0 + k] = cr[k];
        sum_gR += gR[k]; sum_gae += gae[k]; sum_gar += gar[k]; sum_gS += gS[k];
      }
      DPAR[task * 4 + 0] = sum_gR * R_p * (1.0f - R_p);
      DPAR[task * 4 + 1] = sum_gae * ae * (1.0f - ae);
      DPAR[task * 4 + 2] = sum_gar * ar * (1.0f - ar);
      DPAR[task * 4 + 3] = sum_gS * S_p * (1.0f - S_p);
    }
  });
  return {dw, dp, dl0, de0, dr0, dpar.sum(0)};
}

std::vector<torch::Tensor> dabsn_long_online_eligibility_cpu(
    torch::Tensor write, torch::Tensor plasticity, torch::Tensor checkpoints,
    torch::Tensor grad, torch::Tensor initial_trace,
    float retain, float expect_retain, float retention_decay, float strength) {
  const int64_t B = write.size(0), T = write.size(1), H = write.size(2);
  const int64_t chunks = checkpoints.size(1);
  auto trace = initial_trace.clone();
  auto gradients = torch::zeros({B, H, 4}, write.options());
  const float* W = write.data_ptr<float>();
  const float* P = plasticity.data_ptr<float>();
  const float* C = checkpoints.data_ptr<float>();
  const float* G = grad.data_ptr<float>();
  float* E = trace.data_ptr<float>();
  float* D = gradients.data_ptr<float>();
  const float lr_slope = retain * (1.0f - retain);
  const float le_slope = expect_retain * (1.0f - expect_retain);
  const float decay_slope = retention_decay * (1.0f - retention_decay);
  const float strength_slope = strength * (1.0f - strength);

  at::parallel_for(0, B * H, 16, [&](int64_t begin, int64_t end) {
    for (int64_t lane = begin; lane < end; ++lane) {
      const int64_t b = lane / H, h = lane % H;
      const float* start = C + b * chunks * 3 * H + h;
      float l = start[0], e = start[H], r = start[2 * H];
      float* dl = E + lane * 12;
      float* de = dl + 4;
      float* dr = de + 4;
      float* dparam = D + lane * 4;
      for (int64_t t = 0; t < T; ++t) {
        const int64_t i = (b * T + t) * H + h;
        const float w = W[i], p = P[i];
        const float diff = w - e;
        const float error = std::tanh(std::fabs(diff));
        const float sign = static_cast<float>((diff > 0.0f) - (diff < 0.0f));
        const float error_slope = -(1.0f - error * error) * sign;
        const float next_e = expect_retain * e + (1.0f - expect_retain) * w;
        const float next_r = retention_decay * r + (1.0f - retention_decay) * (1.0f - error);
        const float effective_retain = retain + (1.0f - retain) * strength * next_r;
        const float candidate = (p * error) * w;
        for (int k = 0; k < 4; ++k) {
          const float derror = error_slope * de[k];
          de[k] *= expect_retain;
          if (k == 1) de[k] += le_slope * (e - w);
          dr[k] = retention_decay * dr[k] - (1.0f - retention_decay) * derror;
          if (k == 2) dr[k] += decay_slope * (r - (1.0f - error));
          float dretain = (1.0f - retain) * strength * dr[k];
          if (k == 0) dretain += lr_slope * (1.0f - strength * next_r);
          if (k == 3) dretain += strength_slope * (1.0f - retain) * next_r;
          dl[k] = effective_retain * dl[k] + dretain * (l - candidate)
                  + (1.0f - effective_retain) * ((p * derror) * w);
          dparam[k] += G[i] * dl[k];
        }
        l = effective_retain * l + (1.0f - effective_retain) * candidate;
        e = next_e;
        r = next_r;
      }
    }
  });
  return {trace, gradients.sum(torch::IntArrayRef({0, 1}))};
}

// ---------------------------------------------------------------------------
// CPU decode read: the query-bank read for few query rows, using precomputed
// per-entry bias, bank cocktail and admission scores or an exact admission mask.
// The kernel performs causal prefix-max admission when given scores, then stable
// order (with the empty-admission rule of the Python path: the first entry of
// the order stays valid), then for each query row the three masked softmaxes
// over raw rows / row norms and one coefficient-weighted sum of bank rows.
// Accumulates in float or double according to the query compute dtype.
// Returns (retrieved [B,Q,H], counts [B] clamped >= 1, n_max).
template <typename compute_t, typename scalar_t>
inline compute_t dot_mixed(const compute_t* __restrict__ q, const scalar_t* __restrict__ w, int64_t n) {
  if constexpr (std::is_same_v<compute_t, float> && std::is_same_v<scalar_t, float>) {
    return dot8(q, w, n);
  }
  if constexpr (std::is_same_v<compute_t, float> &&
                (std::is_same_v<scalar_t, at::BFloat16> || std::is_same_v<scalar_t, at::Half>)) {
    constexpr int64_t W = SimdF32::kWidth;
    int64_t j = 0;
    if constexpr (W == 4) {
      SimdF32 acc0 = SimdF32::splat(0.0f);
      SimdF32 acc1 = SimdF32::splat(0.0f);
      for (; j + 8 <= n; j += 8) {
        acc0 = SimdF32::add(acc0, SimdF32::mul(SimdF32::load(q + j), SimdF32::load_as_f32(w + j)));
        acc1 = SimdF32::add(acc1, SimdF32::mul(SimdF32::load(q + j + 4), SimdF32::load_as_f32(w + j + 4)));
      }
      float sum = SimdF32::reduce_sum(acc0) + SimdF32::reduce_sum(acc1);
      for (; j < n; ++j) sum += q[j] * static_cast<float>(w[j]);
      return sum;
    } else {
      SimdF32 acc = SimdF32::splat(0.0f);
      for (; j + W <= n; j += W) {
        acc = SimdF32::add(acc, SimdF32::mul(SimdF32::load(q + j), SimdF32::load_as_f32(w + j)));
      }
      float sum = SimdF32::reduce_sum(acc);
      for (; j < n; ++j) sum += q[j] * static_cast<float>(w[j]);
      return sum;
    }
  }
  compute_t acc[8] = {};
  int64_t j = 0;
  for (; j + 8 <= n; j += 8) {
    for (int k = 0; k < 8; ++k) acc[k] += q[j + k] * static_cast<compute_t>(w[j + k]);
  }
  compute_t sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
  for (; j < n; ++j) sum += q[j] * static_cast<compute_t>(w[j]);
  return sum;
}

template <typename scalar_t>
inline float row_norm_sq_mixed(const scalar_t* __restrict__ w, int64_t n) {
  if constexpr (std::is_same_v<scalar_t, float>) {
    return dot8(w, w, n);
  }
  if constexpr (std::is_same_v<scalar_t, at::BFloat16> || std::is_same_v<scalar_t, at::Half>) {
    constexpr int64_t W = SimdF32::kWidth;
    int64_t j = 0;
    if constexpr (W == 4) {
      SimdF32 acc0 = SimdF32::splat(0.0f);
      SimdF32 acc1 = SimdF32::splat(0.0f);
      for (; j + 8 <= n; j += 8) {
        const SimdF32 w0 = SimdF32::load_as_f32(w + j);
        const SimdF32 w1 = SimdF32::load_as_f32(w + j + 4);
        acc0 = SimdF32::add(acc0, SimdF32::mul(w0, w0));
        acc1 = SimdF32::add(acc1, SimdF32::mul(w1, w1));
      }
      float sum = SimdF32::reduce_sum(acc0) + SimdF32::reduce_sum(acc1);
      for (; j < n; ++j) {
        const float v = static_cast<float>(w[j]);
        sum += v * v;
      }
      return sum;
    } else {
      SimdF32 acc = SimdF32::splat(0.0f);
      for (; j + W <= n; j += W) {
        const SimdF32 wv = SimdF32::load_as_f32(w + j);
        acc = SimdF32::add(acc, SimdF32::mul(wv, wv));
      }
      float sum = SimdF32::reduce_sum(acc);
      for (; j < n; ++j) {
        const float v = static_cast<float>(w[j]);
        sum += v * v;
      }
      return sum;
    }
  }
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  int64_t j = 0;
  for (; j + 8 <= n; j += 8) {
    for (int k = 0; k < 8; ++k) {
      const float v = static_cast<float>(w[j + k]);
      acc[k] += v * v;
    }
  }
  float sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
  for (; j < n; ++j) {
    const float v = static_cast<float>(w[j]);
    sum += v * v;
  }
  return sum;
}

template <typename compute_t, typename scalar_t>
inline void simd_axpy_mixed(compute_t* __restrict__ out, compute_t alpha,
                            const scalar_t* __restrict__ src, int64_t n) {
  if constexpr (std::is_same_v<compute_t, float> &&
                (std::is_same_v<scalar_t, float> ||
                 std::is_same_v<scalar_t, at::BFloat16> ||
                 std::is_same_v<scalar_t, at::Half>)) {
    constexpr int64_t W = SimdF32::kWidth;
    const SimdF32 va = SimdF32::splat(alpha);
    int64_t j = 0;
    for (; j + W <= n; j += W) {
      const SimdF32 sv = SimdF32::load_as_f32(src + j);
      SimdF32::store(out + j, SimdF32::add(SimdF32::load(out + j), SimdF32::mul(va, sv)));
    }
    for (; j < n; ++j) out[j] += alpha * static_cast<float>(src[j]);
    return;
  }
  for (int64_t j = 0; j < n; ++j) out[j] += alpha * static_cast<compute_t>(src[j]);
}

template <typename scalar_t>
inline void simd_axpy2_same_src_f32(float* __restrict__ out0, float a0,
                                    float* __restrict__ out1, float a1,
                                    const scalar_t* __restrict__ src, int64_t n) {
  if constexpr (std::is_same_v<scalar_t, float> ||
                std::is_same_v<scalar_t, at::BFloat16> ||
                std::is_same_v<scalar_t, at::Half>) {
    constexpr int64_t W = SimdF32::kWidth;
    const SimdF32 va0 = SimdF32::splat(a0);
    const SimdF32 va1 = SimdF32::splat(a1);
    int64_t j = 0;
    for (; j + W <= n; j += W) {
      const SimdF32 sv = SimdF32::load_as_f32(src + j);
      SimdF32::store(out0 + j, SimdF32::add(SimdF32::load(out0 + j), SimdF32::mul(va0, sv)));
      SimdF32::store(out1 + j, SimdF32::add(SimdF32::load(out1 + j), SimdF32::mul(va1, sv)));
    }
    for (; j < n; ++j) {
      const float sv = static_cast<float>(src[j]);
      out0[j] += a0 * sv;
      out1[j] += a1 * sv;
    }
    return;
  }
  for (int64_t j = 0; j < n; ++j) {
    const float sv = static_cast<float>(src[j]);
    out0[j] += a0 * sv;
    out1[j] += a1 * sv;
  }
}

void prepare_bank_decode_metadata_cpu(torch::Tensor write, torch::Tensor tags,
                                      torch::Tensor metadata, std::array<float, 8> params) {
  const int64_t B = write.size(0), N = write.size(1), H = write.size(2);
  if (write.stride(2) != 1 || write.stride(1) != H) write = write.contiguous();
  tags = tags.to(torch::kFloat32).contiguous();
  TORCH_CHECK(metadata.scalar_type() == torch::kFloat32,
              "prepare_bank_decode_metadata_cpu expects float32 metadata");
  const float* BT = tags.data_ptr<float>();
  float* M = metadata.data_ptr<float>();
  const int64_t wb_stride = write.stride(0), mb_stride = metadata.stride(0);
  const float hidden = static_cast<float>(H);
  const auto [p_gain, nov_gain, null_bias, adm_p, adm_nov, adm_sat, adm_energy, adm_bias] = params;
  AT_DISPATCH_FLOATING_TYPES_AND2(torch::kHalf, torch::kBFloat16, write.scalar_type(),
                                  "prepare_bank_decode_metadata_cpu", [&] {
    const scalar_t* W = write.data_ptr<scalar_t>();
    at::parallel_for(0, B * N, 64, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        const float* t = BT + i * 4;
        const scalar_t* w = W + (i / N) * wb_stride + (i % N) * H;
        float* m = M + (i / N) * mb_stride + (i % N) * 7;
        const float logp = std::log1p(t[3] * hidden);
        const float key_bias = p_gain * logp + nov_gain * t[2] + null_bias;
        const float admission = adm_p * logp + adm_nov * t[2] + adm_sat * t[1]
                                + adm_energy * t[0] + adm_bias;
        const float cn = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2] + t[3] * t[3]);
        const float cd = std::max(cn, 1.0e-12f);
        m[0] = key_bias + admission;
        m[1] = admission;
        for (int k = 0; k < 4; ++k) m[2 + k] = t[k] / cd;
        m[6] = 1.0f / std::max(std::sqrt(row_norm_sq_mixed(w, H)), 1.0e-12f);
      }
    });
  });
}

template <typename compute_t>
std::tuple<torch::Tensor, torch::Tensor, int64_t> bank_read_decode_cpu_impl(
    torch::Tensor expr,          // [B,Q,H] raw expression rows
    torch::Tensor q_tags,        // [B,Q,4] energy, saturation, novelty, plasticity means
    torch::Tensor bank_write,    // [B,N,H] (float32 / bfloat16 / float16 / float64)
    torch::Tensor metadata,      // [B,N,7] bias+admission, admission, cocktail, inverse norm
    torch::Tensor bank_valid,    // [B,N] bool
    torch::Tensor bank_pos,      // [B,N] int64
    torch::Tensor query_start,   // [B] int64
    double scale_d, double window_d, double sg_d, double pg_d, double ig_d, double cg_d,
    bool admission_is_mask) {
  expr = expr.contiguous();
  q_tags = q_tags.contiguous();
  bank_valid = bank_valid.contiguous();
  bank_pos = bank_pos.contiguous();
  query_start = query_start.contiguous();
  TORCH_CHECK(metadata.scalar_type() == expr.scalar_type() && q_tags.scalar_type() == expr.scalar_type(),
              "CPU decode query, tags and metadata must share a compute dtype");
  const int64_t B = expr.size(0), Q = expr.size(1), H = expr.size(2), N = bank_write.size(1);
  if (bank_write.stride(2) != 1 || bank_write.stride(1) != H) bank_write = bank_write.contiguous();
  const int64_t wb_stride = bank_write.stride(0), mb_stride = metadata.stride(0);
  const compute_t scale = (compute_t)scale_d, window = (compute_t)window_d, sg = (compute_t)sg_d,
              pg = (compute_t)pg_d, ig = (compute_t)ig_d, cg = (compute_t)cg_d;
  const compute_t* X = expr.data_ptr<compute_t>();
  const compute_t* QT = q_tags.data_ptr<compute_t>();
  const compute_t* M = metadata.data_ptr<compute_t>();
  const bool* V = bank_valid.data_ptr<bool>();
  const int64_t* P = bank_pos.data_ptr<int64_t>();
  const int64_t* QS = query_start.data_ptr<int64_t>();
  torch::Tensor out = torch::zeros({B, Q, H}, expr.options());
  torch::Tensor counts_t = torch::empty({B}, bank_pos.options());
  compute_t* O = out.data_ptr<compute_t>();
  int64_t* C = counts_t.data_ptr<int64_t>();

  std::vector<int64_t> order(B * N);
  int64_t n_max = 1;
  for (int64_t b = 0; b < B; ++b) {
    compute_t run_max = -std::numeric_limits<compute_t>::infinity();
    int64_t count = 0;
    for (int64_t n = 0; n < N; ++n) {
      if (!V[b * N + n]) continue;
      const compute_t a = M[b * mb_stride + n * 7 + 1];
      if (!admission_is_mask) run_max = std::max(run_max, a);
      if (admission_is_mask || a >= run_max - window) order[b * N + count++] = n;
    }
    if (count == 0 && N > 0) order[b * N] = 0;
    C[b] = std::max<int64_t>(count, 1);
    n_max = std::max(n_max, count);
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(torch::kHalf, torch::kBFloat16, bank_write.scalar_type(),
                                  "dabsn_bank_read_decode_cpu", [&] {
    const scalar_t* W = bank_write.data_ptr<scalar_t>();
    at::parallel_for(0, B * Q, 1, [&](int64_t qtask0, int64_t qtask1) {
      std::vector<compute_t> qn(H), qc(4), sshort(n_max), sperm(n_max), sinduct(n_max);
      std::vector<char> allow(n_max), induct(n_max);
      for (int64_t qtask = qtask0; qtask < qtask1; ++qtask) {
        const int64_t b = qtask / Q;
        const int64_t r = qtask % Q;
        const int64_t cnt = C[b];
        const compute_t* x = X + (b * Q + r) * H;
        const compute_t sq = dot_mixed(x, x, H);
        const compute_t xd = std::max(std::sqrt(sq), static_cast<compute_t>(1.0e-12));
        const compute_t inv_xd = 1.0f / xd;
        for (int64_t h = 0; h < H; ++h) qn[h] = x[h] * inv_xd;
        const compute_t* qt = QT + (b * Q + r) * 4;
        const compute_t qcn = std::max(std::sqrt(qt[0] * qt[0] + qt[1] * qt[1] + qt[2] * qt[2] + qt[3] * qt[3]), static_cast<compute_t>(1.0e-12));
        for (int k = 0; k < 4; ++k) qc[k] = qt[k] / qcn;
        bool any_allow = false, any_induct = false;
        compute_t max_s = -std::numeric_limits<compute_t>::infinity(), max_p = max_s, max_i = max_s;
        const int64_t grain = std::max<int64_t>(64, 32768 / std::max<int64_t>(H, 1));
        // For single-query decode the outer loop is serial, so distribute entries.
        at::parallel_for(0, cnt, grain, [&](int64_t begin, int64_t end) {
          for (int64_t j = begin; j < end; ++j) {
            const int64_t n = order[b * N + j];
            const int64_t rel = P[b * N + n] - QS[b];
            allow[j] = rel <= r;
            induct[j] = rel < r;
            if (!allow[j]) continue;
            const compute_t* m = M + b * mb_stride + n * 7;
            const scalar_t* w = W + b * wb_stride + n * H;
            const compute_t raw = dot_mixed(qn.data(), w, H) * m[6];
            const compute_t s = raw * scale + m[0];
            const compute_t* c = m + 2;
            const compute_t cc = qc[0] * c[0] + qc[1] * c[1] + qc[2] * c[2] + qc[3] * c[3];
            sshort[j] = s;
            sperm[j] = s + cc * cg;
          }
        });
        for (int64_t j = 0; j < cnt; ++j) {
          if (allow[j]) {
            any_allow = true;
            max_s = std::max(max_s, sshort[j]);
            max_p = std::max(max_p, sperm[j]);
          }
          if (induct[j]) { any_induct = true; max_i = std::max(max_i, sshort[j]); }
        }
        compute_t zs = 0.0f, zp = 0.0f, zi = 0.0f;
        for (int64_t j = 0; j < cnt; ++j) {
          if (!allow[j]) continue;
          const compute_t short_score = sshort[j];
          sshort[j] = fast_exp_t<compute_t>(short_score - max_s);
          sperm[j] = fast_exp_t<compute_t>(sperm[j] - max_p);
          zs += sshort[j];
          zp += sperm[j];
          if (induct[j]) {
            sinduct[j] = max_i == max_s ? sshort[j] : fast_exp_t<compute_t>(short_score - max_i);
            zi += sinduct[j];
          }
        }
        const compute_t inv_zs = (any_allow && zs > 0.0f) ? (sg / zs) : 0.0f;
        const compute_t inv_zp = (any_allow && zp > 0.0f) ? (pg / zp) : 0.0f;
        const compute_t inv_zi = (any_induct && zi > 0.0f) ? (ig / zi) : 0.0f;
        // Admitted indices are strictly increasing. Contributions to n and
        // min(n+1,N-1) therefore arrive in row order, including collisions.
        // Combine them before multiplying, as in the dense coefficient array.
        compute_t* o = O + (b * Q + r) * H;
        int64_t pending = -1;
        compute_t cf = 0;
        auto flush = [&]() {
          if (cf == 0) return;
          const scalar_t* w = W + b * wb_stride + pending * H;
          simd_axpy_mixed(o, cf, w, H);
        };
        auto add = [&](int64_t row, compute_t value) {
          if (row != pending) {
            flush();
            pending = row;
            cf = 0;
          }
          cf += value;
        };
        for (int64_t j = 0; j < cnt; ++j) {
          if (allow[j] && (inv_zs != 0.0f || inv_zp != 0.0f)) {
            const int64_t n = order[b * N + j];
            add(n, inv_zs * sshort[j] + inv_zp * sperm[j]);
          }
          if (induct[j] && inv_zi != 0.0f) {
            const int64_t n = order[b * N + j];
            const int64_t f = std::min<int64_t>(n + 1, N - 1);
            add(f, inv_zi * sinduct[j]);
          }
        }
        flush();
      }
    });
  });
  return {out, counts_t, n_max};
}

std::tuple<torch::Tensor, torch::Tensor, int64_t> dabsn_bank_read_decode_cpu(
    torch::Tensor expr, torch::Tensor q_tags, torch::Tensor bank_write, torch::Tensor metadata,
    torch::Tensor bank_valid, torch::Tensor bank_pos, torch::Tensor query_start,
    double scale, double window, double sg, double pg, double ig, double cg, bool admission_is_mask) {
  return AT_DISPATCH_FLOATING_TYPES(expr.scalar_type(), "dabsn_bank_read_decode_cpu", [&] {
    return bank_read_decode_cpu_impl<scalar_t>(
        expr, q_tags, bank_write, metadata, bank_valid, bank_pos, query_start,
        scale, window, sg, pg, ig, cg, admission_is_mask);
  });
}

using PreparedPageTensors = std::array<torch::Tensor, 8>;

template <typename scalar_t>
struct RawPreparedDecodePage {
  explicit RawPreparedDecodePage(const PreparedPageTensors& page) {
    for (int m = 0; m < 8; ++m) {
      holders[m] = page[m].is_contiguous() ? page[m] : page[m].contiguous();
    }
    page_len = holders[0].size(1);
    hidden = holders[0].size(2);
    writes = holders[0].template data_ptr<scalar_t>();
    successors = holders[1].template data_ptr<scalar_t>();
    positions = holders[2].template data_ptr<int64_t>();
    features = holders[3].template data_ptr<scalar_t>();
    norm = holders[4].template data_ptr<float>();
    admission = holders[5].template data_ptr<scalar_t>();
    bias = holders[6].template data_ptr<scalar_t>();
    valid = holders[7].template data_ptr<bool>();
  }

  PreparedPageTensors holders;
  int64_t page_len = 0;
  int64_t hidden = 0;
  const scalar_t* writes = nullptr;
  const scalar_t* successors = nullptr;
  const int64_t* positions = nullptr;
  const scalar_t* features = nullptr;
  const float* norm = nullptr;
  const scalar_t* admission = nullptr;
  const scalar_t* bias = nullptr;
  const bool* valid = nullptr;
};

template <typename scalar_t>
inline float dot4_features(const float* __restrict__ c, const scalar_t* __restrict__ f) {
  return c[0] * static_cast<float>(f[0]) + c[1] * static_cast<float>(f[1])
       + c[2] * static_cast<float>(f[2]) + c[3] * static_cast<float>(f[3]);
}

torch::Tensor prepared_bank_read_decode_cpu(
    torch::Tensor query, torch::Tensor cocktail, torch::Tensor query_starts,
    const std::vector<PreparedPageTensors>& tensors, int64_t entries,
    float scale, float cocktail_gain, float short_gain, float pad_gain, float induct_gain) {
  torch::NoGradGuard no_grad;
  query = query.contiguous(); cocktail = cocktail.contiguous(); query_starts = query_starts.contiguous();
  const int64_t B = query.size(0), Q = query.size(1), H = query.size(2);
  TORCH_CHECK(cocktail.sizes() == at::IntArrayRef({B, Q, 4}) &&
              query_starts.sizes() == at::IntArrayRef({B}),
              "CPU prepared decode expects cocktail [B,Q,4] and query starts [B]");
  auto result = torch::zeros_like(query);
  if (entries == 0 || B == 0 || Q == 0 || H == 0) return result;
  TORCH_CHECK(!tensors.empty(), "CPU prepared decode is missing bank pages");
  const int64_t page_size = tensors.front()[0].size(1);
  const int64_t page_count = (entries + page_size - 1) / page_size;
  TORCH_CHECK(page_count <= static_cast<int64_t>(tensors.size()),
              "CPU prepared decode entry bound exceeds page capacity");

  const float gains[3] = {short_gain, pad_gain, induct_gain};
  const bool use_s = gains[0] != 0.0f;
  const bool use_p = gains[1] != 0.0f;
  const bool use_i = gains[2] != 0.0f;
  if (!use_s && !use_p && !use_i) return result;

  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float* queries = query.data_ptr<float>();
  const float* cocktails = cocktail.data_ptr<float>();
  const int64_t* starts = query_starts.data_ptr<int64_t>();
  float* out = result.data_ptr<float>();

  AT_DISPATCH_FLOATING_TYPES_AND2(torch::kHalf, torch::kBFloat16, tensors.front()[0].scalar_type(),
                               "prepared_bank_read_decode_cpu", [&] {
    std::vector<RawPreparedDecodePage<scalar_t>> pages;
    pages.reserve(page_count);
    for (int64_t page = 0; page < page_count; ++page) pages.emplace_back(tensors[page]);

    // Multi-query BLAS path (prefill / chunked read against a prepared bank).
    if (Q >= 16 && H >= 64) {
      constexpr int64_t BM = 64;
      const int64_t nm = (Q + BM - 1) / BM;
      auto opts = query.options();
      at::parallel_for(0, B * nm, 1, [&](int64_t task0, int64_t task1) {
        torch::NoGradGuard worker_no_grad;
        auto raw_tile = torch::empty({BM, page_size}, opts);
        auto cd_tile = torch::empty({BM, page_size}, opts);
        auto ws_tile = torch::empty({BM, page_size}, opts);
        auto wp_tile = torch::empty({BM, page_size}, opts);
        auto wi_tile = torch::empty({BM, page_size}, opts);
        auto acc_s = torch::empty({BM, H}, opts);
        auto acc_p = torch::empty({BM, H}, opts);
        auto acc_i = torch::empty({BM, H}, opts);
        auto w_f32_buf = std::is_same_v<scalar_t, float> ? torch::Tensor() : torch::empty({page_size, H}, opts);
        auto n_f32_buf = (std::is_same_v<scalar_t, float> || !use_i) ? torch::Tensor() : torch::empty({page_size, H}, opts);
        auto f_f32_buf = (std::is_same_v<scalar_t, float> || !use_p) ? torch::Tensor() : torch::empty({page_size, 4}, opts);
        float ms[BM], mp[BM], mi[BM], ls[BM], lp[BM], li[BM];

        for (int64_t task = task0; task < task1; ++task) {
          const int64_t b = task / nm;
          const int64_t q0 = (task % nm) * BM;
          const int64_t bm = std::min<int64_t>(BM, Q - q0);
          for (int64_t r = 0; r < bm; ++r) {
            ms[r] = neg_inf; mp[r] = neg_inf; mi[r] = neg_inf;
            ls[r] = 0.0f; lp[r] = 0.0f; li[r] = 0.0f;
          }
          if (use_s) acc_s.narrow(0, 0, bm).zero_();
          if (use_p) acc_p.narrow(0, 0, bm).zero_();
          if (use_i) acc_i.narrow(0, 0, bm).zero_();

          auto q_sub = query.select(0, b).narrow(0, q0, bm);
          auto c_sub = cocktail.select(0, b).narrow(0, q0, bm);
          const int64_t max_qpos = starts[b] + q0 + bm - 1;

          for (int64_t pi = 0; pi < page_count; ++pi) {
            const auto& page = pages[pi];
            const int64_t rows = std::min(page_size, entries - pi * page_size);
            const int64_t P = page.page_len;
            const bool* valid_b = page.valid + b * P;
            const int64_t* pos_b = page.positions + b * P;
            bool page_any = false;
            for (int64_t i = 0; i < rows; ++i) {
              if (valid_b[i] && pos_b[i] <= max_qpos) { page_any = true; break; }
            }
            if (!page_any) continue;

            torch::Tensor w_mat, n_mat, f_mat;
            if constexpr (std::is_same_v<scalar_t, float>) {
              w_mat = page.holders[0].select(0, b).narrow(0, 0, rows);
              if (use_i) n_mat = page.holders[1].select(0, b).narrow(0, 0, rows);
              if (use_p) f_mat = page.holders[3].select(0, b).narrow(0, 0, rows);
            } else {
              w_mat = w_f32_buf.narrow(0, 0, rows);
              float* dst_w = w_mat.data_ptr<float>();
              const scalar_t* src_w = page.writes + b * P * H;
              for (int64_t e = 0; e < rows * H; ++e) dst_w[e] = static_cast<float>(src_w[e]);
              if (use_i) {
                n_mat = n_f32_buf.narrow(0, 0, rows);
                float* dst_n = n_mat.data_ptr<float>();
                const scalar_t* src_n = page.successors + b * P * H;
                for (int64_t e = 0; e < rows * H; ++e) dst_n[e] = static_cast<float>(src_n[e]);
              }
              if (use_p) {
                f_mat = f_f32_buf.narrow(0, 0, rows);
                float* dst_f = f_mat.data_ptr<float>();
                const scalar_t* src_f = page.features + b * P * 4;
                for (int64_t e = 0; e < rows * 4; ++e) dst_f[e] = static_cast<float>(src_f[e]);
              }
            }

            auto raw_sub = raw_tile.narrow(0, 0, bm).narrow(1, 0, rows);
            at::mm_out(raw_sub, q_sub, w_mat.transpose(0, 1));
            if (use_p) {
              auto cd_sub = cd_tile.narrow(0, 0, bm).narrow(1, 0, rows);
              at::mm_out(cd_sub, c_sub, f_mat.transpose(0, 1));
            }

            const float* norm_b = page.norm + b * P;
            const scalar_t* adm_b = page.admission + b * P;
            const scalar_t* bias_b = page.bias + b * P;
            const int64_t rstride = raw_tile.stride(0);
            const int64_t cstride = cd_tile.stride(0);
            const int64_t wstride = ws_tile.stride(0);
            bool blk_s = false, blk_p = false, blk_i = false;

            for (int64_t r = 0; r < bm; ++r) {
              const int64_t qpos = starts[b] + q0 + r;
              const float* rrow = raw_tile.data_ptr<float>() + r * rstride;
              const float* crow = cd_tile.data_ptr<float>() + r * cstride;
              float* wsr = ws_tile.data_ptr<float>() + r * wstride;
              float* wpr = wp_tile.data_ptr<float>() + r * wstride;
              float* wir = wi_tile.data_ptr<float>() + r * wstride;
              float ms_new = ms[r], mp_new = mp[r], mi_new = mi[r];

              for (int64_t i = 0; i < rows; ++i) {
                if (!valid_b[i] || pos_b[i] > qpos) continue;
                const float s_val = rrow[i] * norm_b[i] * scale
                    + (static_cast<float>(bias_b[i]) + static_cast<float>(adm_b[i]));
                if (use_s) ms_new = std::max(ms_new, s_val);
                if (use_p) mp_new = std::max(mp_new, s_val + cocktail_gain * crow[i]);
                if (use_i && pos_b[i] < qpos) mi_new = std::max(mi_new, s_val);
              }

              if (use_s && ms_new != neg_inf) {
                const float alpha = (ms[r] == neg_inf) ? 0.0f : fast_expf(ms[r] - ms_new);
                if (alpha != 1.0f) {
                  float* as_r = acc_s.data_ptr<float>() + r * H;
                  for (int64_t h = 0; h < H; ++h) as_r[h] *= alpha;
                }
                float sum = 0.0f;
                for (int64_t i = 0; i < rows; ++i) {
                  if (valid_b[i] && pos_b[i] <= qpos) {
                    const float s_val = rrow[i] * norm_b[i] * scale
                        + (static_cast<float>(bias_b[i]) + static_cast<float>(adm_b[i]));
                    const float pr = fast_expf(s_val - ms_new);
                    wsr[i] = pr;
                    sum += pr;
                    blk_s = true;
                  } else {
                    wsr[i] = 0.0f;
                  }
                }
                ls[r] = ls[r] * alpha + sum;
                ms[r] = ms_new;
              } else if (use_s) {
                std::fill(wsr, wsr + rows, 0.0f);
              }

              if (use_p && mp_new != neg_inf) {
                const float alpha = (mp[r] == neg_inf) ? 0.0f : fast_expf(mp[r] - mp_new);
                if (alpha != 1.0f) {
                  float* ap_r = acc_p.data_ptr<float>() + r * H;
                  for (int64_t h = 0; h < H; ++h) ap_r[h] *= alpha;
                }
                float sum = 0.0f;
                for (int64_t i = 0; i < rows; ++i) {
                  if (valid_b[i] && pos_b[i] <= qpos) {
                    const float s_val = rrow[i] * norm_b[i] * scale
                        + (static_cast<float>(bias_b[i]) + static_cast<float>(adm_b[i]));
                    const float pr = fast_expf(s_val + cocktail_gain * crow[i] - mp_new);
                    wpr[i] = pr;
                    sum += pr;
                    blk_p = true;
                  } else {
                    wpr[i] = 0.0f;
                  }
                }
                lp[r] = lp[r] * alpha + sum;
                mp[r] = mp_new;
              } else if (use_p) {
                std::fill(wpr, wpr + rows, 0.0f);
              }

              if (use_i && mi_new != neg_inf) {
                const float alpha = (mi[r] == neg_inf) ? 0.0f : fast_expf(mi[r] - mi_new);
                if (alpha != 1.0f) {
                  float* ai_r = acc_i.data_ptr<float>() + r * H;
                  for (int64_t h = 0; h < H; ++h) ai_r[h] *= alpha;
                }
                float sum = 0.0f;
                for (int64_t i = 0; i < rows; ++i) {
                  if (valid_b[i] && pos_b[i] < qpos) {
                    const float s_val = rrow[i] * norm_b[i] * scale
                        + (static_cast<float>(bias_b[i]) + static_cast<float>(adm_b[i]));
                    const float pr = fast_expf(s_val - mi_new);
                    wir[i] = pr;
                    sum += pr;
                    blk_i = true;
                  } else {
                    wir[i] = 0.0f;
                  }
                }
                li[r] = li[r] * alpha + sum;
                mi[r] = mi_new;
              } else if (use_i) {
                std::fill(wir, wir + rows, 0.0f);
              }
            }

            if (blk_s) {
              auto as_sub = acc_s.narrow(0, 0, bm);
              at::addmm_out(as_sub, as_sub, ws_tile.narrow(0, 0, bm).narrow(1, 0, rows), w_mat, 1.0f, 1.0f);
            }
            if (blk_p) {
              auto ap_sub = acc_p.narrow(0, 0, bm);
              at::addmm_out(ap_sub, ap_sub, wp_tile.narrow(0, 0, bm).narrow(1, 0, rows), w_mat, 1.0f, 1.0f);
            }
            if (blk_i) {
              auto ai_sub = acc_i.narrow(0, 0, bm);
              at::addmm_out(ai_sub, ai_sub, wi_tile.narrow(0, 0, bm).narrow(1, 0, rows), n_mat, 1.0f, 1.0f);
            }
          }

          for (int64_t r = 0; r < bm; ++r) {
            float* dst = out + (b * Q + q0 + r) * H;
            const float inv_s = (use_s && ls[r] > 0.0f) ? (short_gain / ls[r]) : 0.0f;
            const float inv_p = (use_p && lp[r] > 0.0f) ? (pad_gain / lp[r]) : 0.0f;
            const float inv_i = (use_i && li[r] > 0.0f) ? (induct_gain / li[r]) : 0.0f;
            const float* as_r = acc_s.data_ptr<float>() + r * H;
            const float* ap_r = acc_p.data_ptr<float>() + r * H;
            const float* ai_r = acc_i.data_ptr<float>() + r * H;
            for (int64_t h = 0; h < H; ++h) {
              dst[h] = inv_s * as_r[h] + inv_p * ap_r[h] + inv_i * ai_r[h];
            }
          }
        }
      });
      return;
    }

    // Few-query SIMD decode path: shard across 64-entry blocks (even within a
    // single page), stream raw contiguous pointers, and fuse short + permanent
    // value accumulation into a single bank-write load.
    constexpr int64_t SHARD_GRANULARITY = 64;
    const int64_t entry_blocks = (entries >= 128) ? ((entries + SHARD_GRANULARITY - 1) / SHARD_GRANULARITY) : 1;
    const int64_t shards = std::min(
        entry_blocks,
        std::max<int64_t>(int64_t{1}, at::get_num_threads() / std::max<int64_t>(int64_t{1}, B * Q)));

    auto sums = (shards > 1) ? torch::zeros({B * Q, shards, 3, H}, query.options()) : torch::Tensor();
    auto stats = (shards > 1) ? torch::empty({B * Q, shards, 3, 2}, query.options()) : torch::Tensor();
    float* sum_data = (shards > 1) ? sums.data_ptr<float>() : nullptr;
    float* stat_data = (shards > 1) ? stats.data_ptr<float>() : nullptr;

    auto worker = [&](int64_t begin, int64_t end) {
      std::vector<float> short_scores(page_size), permanent_scores(page_size);
      std::vector<int32_t> valid_indices(page_size);
      std::vector<float> local_num((shards == 1) ? (3 * H) : 0);

      for (int64_t task = begin; task < end; ++task) {
        const int64_t query_index = task / shards, shard = task % shards;
        const int64_t batch = query_index / Q, position = starts[batch] + query_index % Q;
        const float* q = queries + query_index * H;
        const float* c = cocktails + query_index * 4;
        float* numerator = (shards == 1) ? local_num.data() : (sum_data + task * 3 * H);
        if (shards == 1) std::fill(local_num.begin(), local_num.end(), 0.0f);

        float max_score[3] = {neg_inf, neg_inf, neg_inf};
        float denominator[3] = {0.0f, 0.0f, 0.0f};

        const int64_t e_begin = (entries * shard) / shards;
        const int64_t e_end = (entries * (shard + 1)) / shards;
        const int64_t p_first = e_begin / page_size;
        const int64_t p_last = (e_end + page_size - 1) / page_size;

        for (int64_t pi = p_first; pi < p_last; ++pi) {
          const auto& page = pages[pi];
          const int64_t page_base = pi * page_size;
          const int64_t r0 = std::max<int64_t>(int64_t{0}, e_begin - page_base);
          const int64_t r1 = std::min<int64_t>(page_size, e_end - page_base);
          if (r0 >= r1) continue;

          const int64_t P = page.page_len;
          const scalar_t* w_base = page.writes + batch * P * H;
          const scalar_t* next_base = page.successors + batch * P * H;
          const int64_t* pos_b = page.positions + batch * P;
          const scalar_t* feat_b = page.features + batch * P * 4;
          const float* norm_b = page.norm + batch * P;
          const scalar_t* adm_b = page.admission + batch * P;
          const scalar_t* bias_b = page.bias + batch * P;
          const bool* valid_b = page.valid + batch * P;

          float page_max[3] = {neg_inf, neg_inf, neg_inf};
          int64_t n_valid = 0;
          for (int64_t i = r0; i < r1; ++i) {
            if (!valid_b[i]) continue;
            const int64_t pos_i = pos_b[i];
            if (pos_i > position) continue;
            valid_indices[n_valid++] = static_cast<int32_t>(i);
            const float short_score = dot_mixed<float, scalar_t>(q, w_base + i * H, H)
                                      * norm_b[i] * scale
                                      + (static_cast<float>(bias_b[i]) + static_cast<float>(adm_b[i]));
            short_scores[i] = short_score;
            if (use_s) page_max[0] = std::max(page_max[0], short_score);
            if (use_p) {
              const float perm_score = short_score + cocktail_gain * dot4_features(c, feat_b + i * 4);
              permanent_scores[i] = perm_score;
              page_max[1] = std::max(page_max[1], perm_score);
            }
            if (use_i && pos_i < position) page_max[2] = std::max(page_max[2], short_score);
          }
          if (n_valid == 0) continue;

          for (int k = 0; k < 3; ++k) {
            if (gains[k] == 0.0f || page_max[k] <= max_score[k]) continue;
            if (max_score[k] != neg_inf) {
              const float factor = fast_expf(max_score[k] - page_max[k]);
              float* num_k = numerator + k * H;
              for (int64_t h = 0; h < H; ++h) num_k[h] *= factor;
              denominator[k] *= factor;
            }
            max_score[k] = page_max[k];
          }

          const bool active_s = use_s && max_score[0] != neg_inf;
          const bool active_p = use_p && max_score[1] != neg_inf;
          const bool active_i = use_i && max_score[2] != neg_inf;
          const bool same_max_si = active_s && active_i && (max_score[0] == max_score[2]);
          float* num_s = numerator;
          float* num_p = numerator + H;
          float* num_i = numerator + 2 * H;

          for (int64_t vi = 0; vi < n_valid; ++vi) {
            const int64_t i = valid_indices[vi];
            const float ws = active_s ? fast_expf(short_scores[i] - max_score[0]) : 0.0f;
            const float wp = active_p ? fast_expf(permanent_scores[i] - max_score[1]) : 0.0f;
            denominator[0] += ws;
            denominator[1] += wp;
            if (active_s && active_p) {
              simd_axpy2_same_src_f32(num_s, ws, num_p, wp, w_base + i * H, H);
            } else if (active_s) {
              simd_axpy_mixed(num_s, ws, w_base + i * H, H);
            } else if (active_p) {
              simd_axpy_mixed(num_p, wp, w_base + i * H, H);
            }
            if (active_i && pos_b[i] < position) {
              const float wi = same_max_si ? ws : fast_expf(short_scores[i] - max_score[2]);
              denominator[2] += wi;
              simd_axpy_mixed(num_i, wi, next_base + i * H, H);
            }
          }
        }

        if (shards == 1) {
          float* dst = out + query_index * H;
          const float f0 = (use_s && denominator[0] > 0.0f) ? (gains[0] / denominator[0]) : 0.0f;
          const float f1 = (use_p && denominator[1] > 0.0f) ? (gains[1] / denominator[1]) : 0.0f;
          const float f2 = (use_i && denominator[2] > 0.0f) ? (gains[2] / denominator[2]) : 0.0f;
          const float* n0 = numerator;
          const float* n1 = numerator + H;
          const float* n2 = numerator + 2 * H;
          for (int64_t h = 0; h < H; ++h) {
            dst[h] = f0 * n0[h] + f1 * n1[h] + f2 * n2[h];
          }
        } else {
          for (int k = 0; k < 3; ++k) {
            stat_data[task * 6 + k * 2] = max_score[k];
            stat_data[task * 6 + k * 2 + 1] = denominator[k];
          }
        }
      }
    };

    const int64_t total_tasks = B * Q * shards;
    if (total_tasks > 1) {
      at::parallel_for(0, total_tasks, 1, worker);
    } else {
      worker(0, total_tasks);
    }

    if (shards > 1) {
      auto reduce_fn = [&](int64_t begin, int64_t end) {
        for (int64_t q_idx = begin; q_idx < end; ++q_idx) {
          float* dst = out + q_idx * H;
          for (int k = 0; k < 3; ++k) {
            if (gains[k] == 0.0f) continue;
            float maximum = neg_inf;
            for (int64_t s = 0; s < shards; ++s) {
              maximum = std::max(maximum, stat_data[(q_idx * shards + s) * 6 + k * 2]);
            }
            if (maximum == neg_inf) continue;
            float denom = 0.0f;
            for (int64_t s = 0; s < shards; ++s) {
              const int64_t index = (q_idx * shards + s) * 6 + k * 2;
              if (stat_data[index] != neg_inf) {
                denom += stat_data[index + 1] * fast_expf(stat_data[index] - maximum);
              }
            }
            if (denom <= 0.0f) continue;
            for (int64_t s = 0; s < shards; ++s) {
              const int64_t index = (q_idx * shards + s) * 6 + k * 2;
              if (stat_data[index] == neg_inf) continue;
              const float factor = gains[k] * fast_expf(stat_data[index] - maximum) / denom;
              const float* num = sum_data + ((q_idx * shards + s) * 3 + k) * H;
              for (int64_t h = 0; h < H; ++h) dst[h] += factor * num[h];
            }
          }
        }
      };
      if (B * Q > 1) {
        at::parallel_for(0, B * Q, 1, reduce_fn);
      } else {
        reduce_fn(0, B * Q);
      }
    }
  });
  return result;
}

std::vector<torch::Tensor> dabsn_core_scan_fwd_train(
    torch::Tensor Wx, torch::Tensor Wgx, torch::Tensor GA_w,
    torch::Tensor beta, torch::Tensor log_kappa, torch::Tensor logit_recover,
    torch::Tensor k_s, torch::Tensor k_y, torch::Tensor k_b, torch::Tensor k_n, torch::Tensor k_bias,
    torch::Tensor r_s, torch::Tensor r_y, torch::Tensor r_b, torch::Tensor r_n, torch::Tensor r_bias,
    torch::Tensor logit_c_decay, torch::Tensor k_c, torch::Tensor r_c,
    torch::Tensor initial_b, torch::Tensor initial_e, torch::Tensor initial_c,
    double gate_alpha_d, double lam_d, double c_suppress_d) {
  return dabsn_core_scan_fwd_train_t(
      Wx, Wgx, GA_w, beta, log_kappa, logit_recover, k_s, k_y, k_b, k_n, k_bias,
      r_s, r_y, r_b, r_n, r_bias, logit_c_decay, k_c, r_c, initial_b, initial_e, initial_c,
      gate_alpha_d, lam_d, c_suppress_d, torch::Tensor(), true);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dabsn_core_scan_cpu", &dabsn_core_scan_cpu,
        "Fused DABSN core scan (CPU/OpenMP, fp32 forward)");
  m.def("three_way_read_cpu", &three_way_read_cpu,
        "Fused DABSN three-way admitted read (CPU/OpenMP, fp32 forward)");
  m.def("three_way_read_bwd", &three_way_read_bwd,
        "Fused DABSN three-way admitted read backward (CPU/OpenMP, fp32)");
  m.def("linrec_forward_cpu", &linrec_forward_cpu,
        "Fused diagonal linear recurrence (CPU/OpenMP, fp32 forward)");
  m.def("linrec_backward_cpu", &linrec_backward_cpu,
        "Fused diagonal linear recurrence backward (CPU/OpenMP, fp32)");
  m.def("dabsn_long_scan_infer_cpu", &dabsn_long_scan_infer_cpu,
        "LONG memory scan, CPU FP32 inference");
  m.def("dabsn_long_scan_train_cpu", &dabsn_long_scan_train_cpu,
        "LONG memory scan, CPU FP32 training forward with chunk checkpoints");
  m.def("dabsn_long_scan_bwd_cpu", &dabsn_long_scan_bwd_cpu,
        "LONG memory scan, CPU FP32 training backward");
  m.def("dabsn_long_online_eligibility_cpu", &dabsn_long_online_eligibility_cpu,
        "LONG forward-time parameter eligibility and online credit, CPU FP32");
  m.def("prepare_bank_decode_metadata_cpu", &prepare_bank_decode_metadata_cpu,
        "Prepare CPU decode metadata for a slice of bank rows");
  m.def("dabsn_bank_read_decode_cpu", &dabsn_bank_read_decode_cpu,
        "CPU decode query-bank read with FP32 or FP64 accumulation");
  m.def("prepared_bank_read_decode_cpu", &prepared_bank_read_decode_cpu,
        "CPU prepared-bank read with FP32 accumulation");
  m.def("dabsn_core_scan_fwd_train_t", &dabsn_core_scan_fwd_train_t,
        "DABSN core scan forward-train with a caller-provided recurrent transpose");
  m.def("dabsn_core_scan_fwd_train", &dabsn_core_scan_fwd_train,
        "DABSN core scan forward-train with state trajectory");
  m.def("dabsn_core_scan_bwd", &dabsn_core_scan_bwd,
        "DABSN core reverse-time backward");
  m.def("dabsn_core_online_replay_cpu", &dabsn_core_online_replay_cpu,
        "DABSN core forward-time online temporal-credit replay (CPU/OpenMP, fp32)");
  m.def("permanent_delta_scan_cpu", &permanent_delta_scan_cpu,
        "DABSN permanent delta scan (CPU/OpenMP)");
  m.def("permanent_delta_scan_bwd_cpu", &permanent_delta_scan_bwd_cpu,
        "DABSN permanent delta scan backward (CPU/OpenMP)");
  m.def("local_field_gather_cpu", &local_field_gather_cpu,
        "DABSN local-field gather (CPU/OpenMP)");
  m.def("local_field_gather_bwd_cpu", &local_field_gather_bwd_cpu,
        "DABSN local-field gather backward (CPU/OpenMP)");
}
