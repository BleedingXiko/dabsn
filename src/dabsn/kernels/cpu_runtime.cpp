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
#include <algorithm>
#include <limits>
#include <string>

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

inline float round_core_operand(float value, at::ScalarType dtype) {
  if (dtype == at::kBFloat16) return static_cast<float>(at::BFloat16(value));
  if (dtype == at::kHalf) return static_cast<float>(at::Half(value));
  return value;
}

// Dot product with eight fixed partial sums (combined in a fixed tree), so the
// compiler vectorizes it while the result stays deterministic.
inline float dot8(const float* __restrict__ a, const float* __restrict__ b, int64_t n) {
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  int64_t j = 0;
  for (; j + 8 <= n; j += 8) {
    for (int k = 0; k < 8; ++k) acc[k] += a[j + k] * b[j + k];
  }
  float sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
  for (; j < n; ++j) sum += a[j] * b[j];
  return sum;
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


std::vector<torch::Tensor> dabsn_core_scan_cpu(
    torch::Tensor Wx, torch::Tensor Wgx, torch::Tensor GA_w,   // GA_w=(2H,H): [Ug;A]
    torch::Tensor beta, torch::Tensor log_kappa, torch::Tensor logit_recover,
    torch::Tensor k_s, torch::Tensor k_y, torch::Tensor k_b, torch::Tensor k_n, torch::Tensor k_bias,
    torch::Tensor r_s, torch::Tensor r_y, torch::Tensor r_b, torch::Tensor r_n, torch::Tensor r_bias,
    torch::Tensor logit_c_decay, torch::Tensor k_c, torch::Tensor r_c,
    torch::Tensor initial_b, torch::Tensor initial_e, torch::Tensor initial_c,
    double gate_alpha_d, double lam_d, double c_suppress_d) {

  Wx = Wx.contiguous(); Wgx = Wgx.contiguous(); GA_w = GA_w.contiguous();
  initial_b = initial_b.contiguous(); initial_e = initial_e.contiguous(); initial_c = initial_c.contiguous();
  const int64_t B = Wx.size(0), T = Wx.size(1), H = Wx.size(2);

  auto opts = Wx.options().dtype(torch::kFloat32);
  torch::Tensor U     = torch::empty({B, T, 2 * H}, opts);
  torch::Tensor novel = torch::empty({B, T, H}, opts);
  torch::Tensor pout  = torch::empty({B, T, H}, opts);
  torch::Tensor ayout = torch::empty({B, T, H}, opts);
  torch::Tensor wout  = torch::empty({B, T, H}, opts);
  // cocktail tape (for the admission read): energy = PRE-update e, saturation = updated c.
  torch::Tensor eout  = torch::empty({B, T, H}, opts);
  torch::Tensor cout  = torch::empty({B, T, H}, opts);
  torch::Tensor bfinal = torch::empty({B, H}, opts);
  torch::Tensor efinal = torch::empty({B, H}, opts);
  torch::Tensor cfinal = torch::empty({B, H}, opts);

  const float* Wxp  = Wx.data_ptr<float>();
  const float* Wgxp = Wgx.data_ptr<float>();
  const float* GA   = GA_w.data_ptr<float>();      // row-major (2H, H)
  torch::Tensor GAT_tensor = GA_w.transpose(0, 1).contiguous();
  const float* GAT = GAT_tensor.data_ptr<float>();   // (H, 2H) for recurrent_matvec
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
  float* Wp = wout.data_ptr<float>();
  float* Ep = eout.data_ptr<float>(); float* Cp = cout.data_ptr<float>();
  float* Bfinal = bfinal.data_ptr<float>();
  float* Efinal = efinal.data_ptr<float>();
  float* Cfinal = cfinal.data_ptr<float>();

  const float gate_alpha = (float)gate_alpha_d;
  const float lam = (float)lam_d;
  const float c_suppress = (float)c_suppress_d;

  if (use_local_field_blas_shape(B, T)) {
    torch::Tensor b = initial_b.clone();
    torch::Tensor e = initial_e.clone();
    torch::Tensor c = initial_c.clone();
    torch::Tensor GA_t = GA_w.transpose(0, 1).contiguous();
    torch::Tensor gate_alpha_t = torch::tensor(gate_alpha, opts);
    torch::Tensor lam_t = torch::tensor(lam, opts);
    torch::Tensor c_suppress_t = torch::tensor(c_suppress, opts);
    torch::Tensor kappa = torch::nn::functional::softplus(log_kappa);
    torch::Tensor recover = torch::sigmoid(logit_recover);
    torch::Tensor c_decay = torch::sigmoid(logit_c_decay);

    for (int64_t t = 0; t < T; ++t) {
      torch::Tensor wx = Wx.select(1, t);
      torch::Tensor wgx = Wgx.select(1, t);
      torch::Tensor y = torch::tanh(wx + b);
      torch::Tensor ugay = torch::matmul(y, GA_t);
      torch::Tensor ug = ugay.slice(1, 0, H);
      torch::Tensor ay = ugay.slice(1, H, 2 * H);
      torch::Tensor s = torch::clamp(wgx + ug + 3.0, 0.0, 6.0) * (1.0 / 6.0);
      torch::Tensor novelty = torch::tanh(torch::abs(ay - b));
      torch::Tensor stress = novelty * (1.0 - e);
      c = c_decay * c + (1.0 - c_decay) * stress;
      torch::Tensor novelty_eff = novelty * (1.0 - c_suppress_t * c);
      torch::Tensor energy_nov = novelty_eff;
      torch::Tensor tb = torch::tanh(b);
      torch::Tensor k_sig = k_s * s + k_y * y + k_b * tb + k_n * energy_nov + k_bias;
      torch::Tensor r_sig = r_s * s + r_y * y + r_b * tb + r_n * energy_nov + r_bias;
      k_sig = k_sig + k_c * c;
      r_sig = r_sig + r_c * c;
      torch::Tensor k_t = kappa * torch::exp(0.5 * torch::tanh(k_sig));
      torch::Tensor r_t = torch::clamp(recover * torch::exp(0.5 * torch::tanh(r_sig)), 0.0, 1.0);
      torch::Tensor p = s * e;
      torch::Tensor write = p * ay;
      torch::Tensor bn = (1.0 - gate_alpha_t) * b + beta + lam_t * write;
      torch::Tensor en = torch::clamp(e + r_t * (1.0 - e) - k_t * p, 0.0, 1.0);

      torch::Tensor Ut = U.select(1, t);
      Ut.slice(1, 0, H).copy_(y);
      Ut.slice(1, H, 2 * H).copy_(bn);
      novel.select(1, t).copy_(novelty);
      pout.select(1, t).copy_(p);
      ayout.select(1, t).copy_(ay);
      wout.select(1, t).copy_(write);
      eout.select(1, t).copy_(e);
      cout.select(1, t).copy_(c);
      b = bn;
      e = en;
    }
    return {U, novel, pout, ayout, wout, eout, cout, b, e, c};
  }

  // Loop-invariant per-unit transforms (same function of the same input every
  // step, so hoisting them leaves every value bit-identical).
  std::vector<float> c_decay_v(H), kappa_v(H), recover_v(H);
  for (int64_t i = 0; i < H; ++i) {
    c_decay_v[i] = sigmoidf(lcd[i]);
    kappa_v[i] = softplusf(logk[i]);
    recover_v[i] = sigmoidf(logr[i]);
  }
  // One unit's step. Shared by the per-sequence path and the threaded
  // single-sequence path below, so both compute identical values.
  auto unit_step = [&](int64_t i, const float* wgx, const float* y, const float* ug,
                       const float* ay, float* b, float* e, float* c, float* up, float* np,
                       float* pp, float* ap, float* wp, float* eg, float* cg) {
    float s = hardsigmoidf(wgx[i] + ug[i]);
    float novelty = std::tanh(std::fabs(ay[i] - b[i]));
    float c_decay = c_decay_v[i];
    float stress = novelty * (1.0f - e[i]);
    c[i] = c_decay * c[i] + (1.0f - c_decay) * stress;
    float novelty_eff = novelty * (1.0f - c_suppress * c[i]);
    float energy_nov = novelty_eff;
    float tb = std::tanh(b[i]);
    float k_sig = ks[i] * s + ky[i] * y[i] + kb[i] * tb + kn[i] * energy_nov + kbias[i];
    float r_sig = rs[i] * s + ry[i] * y[i] + rb[i] * tb + rn[i] * energy_nov + rbias[i];
    k_sig += kcp[i] * c[i]; r_sig += rcp[i] * c[i];
    float kappa = kappa_v[i];
    float recover = recover_v[i];
    float k_t = kappa * std::exp(0.5f * std::tanh(k_sig));
    float r_t = std::min(std::max(recover * std::exp(0.5f * std::tanh(r_sig)), 0.0f), 1.0f);
    float p = s * e[i];                                 // uses OLD e
    float write = p * ay[i];
    float bn = (1.0f - gate_alpha) * b[i] + betap[i] + lam * (p * ay[i]);
    float en = std::min(std::max(e[i] + r_t * (1.0f - e[i]) - k_t * p, 0.0f), 1.0f);
    // outputs (U = cat[y, b_new]); cocktail: energy = OLD e (pre-update), saturation = c
    up[i] = y[i]; up[H + i] = bn;
    np[i] = novelty; pp[i] = p; ap[i] = ay[i]; wp[i] = write;
    eg[i] = e[i]; cg[i] = c[i];
    b[i] = bn; e[i] = en;
  };

#ifdef _OPENMP
  if (B >= 1 && B < omp_get_max_threads() && H >= 128 && omp_get_max_threads() > 1) {
    // Small batch (< thread count): split hidden units across all threads inside
    // each step AND share GAT row loads across all B lanes simultaneously.
    std::vector<float> b(B * H), e(B * H), c(B * H), ybuf(2 * B * H), ug(B * H), ay(B * H);
    std::copy(Binit, Binit + B * H, b.begin());
    std::copy(Einit, Einit + B * H, e.begin());
    std::copy(Cinit, Cinit + B * H, c.begin());
    #pragma omp parallel
    {
      const int64_t nth = omp_get_num_threads();
      const int64_t tid = omp_get_thread_num();
      const int64_t chunk = (H + nth - 1) / nth;
      const int64_t lo = std::min<int64_t>(H, tid * chunk);
      const int64_t hi = std::min<int64_t>(H, lo + chunk);
      for (int64_t t = 0; t < T; ++t) {
        float* y_step = ybuf.data() + (t & 1) * (B * H);
        for (int64_t bi = 0; bi < B; ++bi) {
          const float* wx = Wxp + (bi * T + t) * H;
          float* y = y_step + bi * H;
          float* bb = b.data() + bi * H;
          for (int64_t i = lo; i < hi; ++i) y[i] = std::tanh(wx[i] + bb[i]);
        }
        #pragma omp barrier
        for (int64_t bi = 0; bi < B; ++bi) {
          for (int64_t i = lo; i < hi; ++i) {
            ug[bi * H + i] = 0.0f;
            ay[bi * H + i] = 0.0f;
          }
        }
        for (int64_t j = 0; j < H; ++j) {
          const float* row = GAT + j * 2 * H;
          for (int64_t bi = 0; bi < B; ++bi) {
            const float yj = y_step[bi * H + j];
            float* ugb = ug.data() + bi * H;
            float* ayb = ay.data() + bi * H;
            for (int64_t i = lo; i < hi; ++i) ugb[i] += row[i] * yj;
            for (int64_t i = lo; i < hi; ++i) ayb[i] += row[H + i] * yj;
          }
        }
        for (int64_t bi = 0; bi < B; ++bi) {
          const int64_t off = (bi * T + t) * H;
          const float* wgx = Wgxp + off;
          const float* y = y_step + bi * H;
          float* up = Up + (bi * T + t) * 2 * H;
          for (int64_t i = lo; i < hi; ++i) {
            unit_step(i, wgx, y, ug.data() + bi * H, ay.data() + bi * H,
                      b.data() + bi * H, e.data() + bi * H, c.data() + bi * H, up,
                      Np + off, Pp + off, Ap + off, Wp + off, Ep + off, Cp + off);
          }
        }
      }
    }
    std::copy(b.begin(), b.end(), Bfinal);
    std::copy(e.begin(), e.end(), Efinal);
    std::copy(c.begin(), c.end(), Cfinal);
    return {U, novel, pout, ayout, wout, eout, cout, bfinal, efinal, cfinal};
  }
#endif

  const int64_t LB = recurrent_lane_tile(B);
  const int64_t n_blocks = (B + LB - 1) / LB;
  #pragma omp parallel for schedule(static) if (n_blocks > 1)
  for (int64_t blk = 0; blk < n_blocks; ++blk) {
    const int64_t b0 = blk * LB;
    const int64_t nb = std::min<int64_t>(LB, B - b0);
    std::vector<float> b(nb * H), e(nb * H), c(nb * H);
    std::copy(Binit + b0 * H, Binit + (b0 + nb) * H, b.begin());
    std::copy(Einit + b0 * H, Einit + (b0 + nb) * H, e.begin());
    std::copy(Cinit + b0 * H, Cinit + (b0 + nb) * H, c.begin());
    std::vector<float> y(nb * H), ug(nb * H), ay(nb * H);
    for (int64_t t = 0; t < T; ++t) {
      for (int64_t k = 0; k < nb; ++k) {
        const float* wx = Wxp + ((b0 + k) * T + t) * H;
        float* yk = y.data() + k * H;
        const float* bk = b.data() + k * H;
        for (int64_t i = 0; i < H; ++i) yk[i] = std::tanh(wx[i] + bk[i]);
      }
      recurrent_matvec_blocked(GAT, y.data(), ug.data(), ay.data(), nb, H);
      for (int64_t k = 0; k < nb; ++k) {
        const int64_t bi = b0 + k;
        const int64_t off = (bi * T + t) * H;
        const float* wgx = Wgxp + off;
        float* up = Up + (bi * T + t) * 2 * H;
        for (int64_t i = 0; i < H; ++i) {
          unit_step(i, wgx, y.data() + k * H, ug.data() + k * H, ay.data() + k * H,
                    b.data() + k * H, e.data() + k * H, c.data() + k * H,
                    up, Np + off, Pp + off, Ap + off, Wp + off, Ep + off, Cp + off);
        }
      }
    }
    std::copy(b.begin(), b.end(), Bfinal + b0 * H);
    std::copy(e.begin(), e.end(), Efinal + b0 * H);
    std::copy(c.begin(), c.end(), Cfinal + b0 * H);
  }
  return {U, novel, pout, ayout, wout, eout, cout, bfinal, efinal, cfinal};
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
            if (alpha_s != 1.0f) {
              scalar_t* as_r = asp + r * H;
              for (int64_t h = 0; h < H; ++h) as_r[h] *= alpha_s;
            }
            scalar_t sum_s = 0.0f;
            for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
              if (am[c_idx]) {
                const scalar_t s_val = rrow[c_idx] * scale + kbg[bi * N + n0 + c_idx] + adm[bi * N + n0 + c_idx];
                const scalar_t pr = std::exp(s_val - ms_new);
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
            const scalar_t alpha_p = (mp[r] == neg_inf) ? 0.0f : std::exp(mp[r] - mp_new);
            if (alpha_p != 1.0f) {
              scalar_t* ap_r = app + r * H;
              for (int64_t h = 0; h < H; ++h) ap_r[h] *= alpha_p;
            }
            scalar_t sum_p = 0.0f;
            for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
              if (am[c_idx]) {
                const scalar_t s_val = rrow[c_idx] * scale + kbg[bi * N + n0 + c_idx] + adm[bi * N + n0 + c_idx];
                const scalar_t p_val = s_val + crow[c_idx] * cocktail_gain;
                const scalar_t pr = std::exp(p_val - mp_new);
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
            const scalar_t alpha_i = (mi[r] == neg_inf) ? 0.0f : std::exp(mi[r] - mi_new);
            if (alpha_i != 1.0f) {
              scalar_t* ai_r = aip + r * H;
              for (int64_t h = 0; h < H; ++h) ai_r[h] *= alpha_i;
            }
            scalar_t sum_i = 0.0f;
            for (int64_t c_idx = 0; c_idx < bn; ++c_idx) {
              if (im[c_idx]) {
                const scalar_t s_val = rrow[c_idx] * scale + kbg[bi * N + n0 + c_idx] + adm[bi * N + n0 + c_idx];
                const scalar_t pr = std::exp(s_val - mi_new);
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
std::vector<torch::Tensor> dabsn_core_scan_fwd_train_t(
    torch::Tensor Wx, torch::Tensor Wgx, torch::Tensor GA_w,
    torch::Tensor beta, torch::Tensor log_kappa, torch::Tensor logit_recover,
    torch::Tensor k_s, torch::Tensor k_y, torch::Tensor k_b, torch::Tensor k_n, torch::Tensor k_bias,
    torch::Tensor r_s, torch::Tensor r_y, torch::Tensor r_b, torch::Tensor r_n, torch::Tensor r_bias,
    torch::Tensor logit_c_decay, torch::Tensor k_c, torch::Tensor r_c,
    torch::Tensor initial_b, torch::Tensor initial_e, torch::Tensor initial_c,
    double gate_alpha_d, double lam_d, double c_suppress_d, torch::Tensor GA_t,
    bool save_training_tape) {

  const auto operand_dtype = GA_w.scalar_type();
  const bool round_operand = operand_dtype == at::kBFloat16 || operand_dtype == at::kHalf;
  const bool double_operand = operand_dtype == at::kDouble;
  Wx = Wx.contiguous(); Wgx = Wgx.contiguous();
  GA_w = GA_w.to(double_operand ? at::kDouble : at::kFloat).contiguous();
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
  // Transcendental values the reverse scan needs, saved instead of recomputed
  // (the same values; the backward then evaluates no tanh/exp).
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
      ? GA_t.contiguous() : GA_w.transpose(0, 1).contiguous();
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

  if (operand_dtype == at::kFloat && use_local_field_blas_shape(B, T)) {
    torch::Tensor b = initial_b.clone();
    torch::Tensor e = initial_e.clone();
    torch::Tensor c = initial_c.clone();
    torch::Tensor gate_alpha_t = torch::tensor(gate_alpha, opts);
    torch::Tensor lam_t = torch::tensor(lam, opts);
    torch::Tensor c_suppress_t = torch::tensor(c_suppress, opts);
    torch::Tensor kappa = torch::nn::functional::softplus(log_kappa);
    torch::Tensor recover = torch::sigmoid(logit_recover);
    torch::Tensor c_decay = torch::sigmoid(logit_c_decay);

    for (int64_t t = 0; t < T; ++t) {
      torch::Tensor wx = Wx.select(1, t);
      torch::Tensor wgx = Wgx.select(1, t);
      if (save_training_tape) {
        bpre.select(1, t).copy_(b);
        cpre.select(1, t).copy_(c);
      }
      eout.select(1, t).copy_(e);
      torch::Tensor y = torch::tanh(wx + b);
      torch::Tensor ugay = torch::matmul(y, GAT_tensor);
      torch::Tensor ug = ugay.slice(1, 0, H);
      torch::Tensor ay = ugay.slice(1, H, 2 * H);
      torch::Tensor gate_pre = wgx + ug;
      if (save_training_tape) gatepre.select(1, t).copy_(gate_pre);
      torch::Tensor s = torch::clamp(gate_pre + 3.0, 0.0, 6.0) * (1.0 / 6.0);
      torch::Tensor novelty = torch::tanh(torch::abs(ay - b));
      torch::Tensor stress = novelty * (1.0 - e);
      c = c_decay * c + (1.0 - c_decay) * stress;
      torch::Tensor novelty_eff = novelty * (1.0 - c_suppress_t * c);
      torch::Tensor energy_nov = novelty_eff;
      torch::Tensor tb = torch::tanh(b);
      torch::Tensor k_sig = k_s * s + k_y * y + k_b * tb + k_n * energy_nov + k_bias;
      torch::Tensor r_sig = r_s * s + r_y * y + r_b * tb + r_n * energy_nov + r_bias;
      k_sig = k_sig + k_c * c;
      r_sig = r_sig + r_c * c;
      torch::Tensor tk = torch::tanh(k_sig);
      torch::Tensor ek = torch::exp(0.5 * tk);
      torch::Tensor tr = torch::tanh(r_sig);
      torch::Tensor er = torch::exp(0.5 * tr);
      torch::Tensor k_t = kappa * ek;
      torch::Tensor r_t = torch::clamp(recover * er, 0.0, 1.0);
      if (save_training_tape) {
        tbt.select(1, t).copy_(tb);
        tkt.select(1, t).copy_(tk);
        ekt.select(1, t).copy_(ek);
        trt.select(1, t).copy_(tr);
        ert.select(1, t).copy_(er);
      }
      torch::Tensor p = s * e;
      torch::Tensor write = p * ay;
      torch::Tensor bn = (1.0 - gate_alpha_t) * b + beta + lam_t * write;
      torch::Tensor en = torch::clamp(e + r_t * (1.0 - e) - k_t * p, 0.0, 1.0);

      torch::Tensor Ut = U.select(1, t);
      Ut.slice(1, 0, H).copy_(y);
      Ut.slice(1, H, 2 * H).copy_(bn);
      novel.select(1, t).copy_(novelty);
      pout.select(1, t).copy_(p);
      ayout.select(1, t).copy_(ay);
      wout.select(1, t).copy_(write);
      cout.select(1, t).copy_(c);
      b = bn;
      e = en;
    }
    return {U, novel, pout, ayout, wout, eout, cout, bpre, cpre, b, e, c, gatepre,
            tbt, tkt, ekt, trt, ert};
  }

  // Time-invariant per-unit parameter transforms, once (bitwise the same).
  std::vector<float> c_decay_v(H), kappa_v(H), recover_v(H);
  for (int64_t i = 0; i < H; ++i) {
    c_decay_v[i] = sigmoidf(lcd[i]);
    kappa_v[i] = softplusf(logk[i]);
    recover_v[i] = sigmoidf(logr[i]);
  }

#ifdef _OPENMP
  if (operand_dtype == at::kFloat && B >= 1 && B < omp_get_max_threads() && H >= 128 && omp_get_max_threads() > 1) {
    std::vector<float> b(B * H), e(B * H), c(B * H), ybuf(2 * B * H), ug(B * H), ay(B * H);
    std::copy(Binit, Binit + B * H, b.begin());
    std::copy(Einit, Einit + B * H, e.begin());
    std::copy(Cinit, Cinit + B * H, c.begin());
    #pragma omp parallel
    {
      const int64_t nth = omp_get_num_threads();
      const int64_t tid = omp_get_thread_num();
      const int64_t chunk = (H + nth - 1) / nth;
      const int64_t lo = std::min<int64_t>(H, tid * chunk);
      const int64_t hi = std::min<int64_t>(H, lo + chunk);
      for (int64_t t = 0; t < T; ++t) {
        float* y_step = ybuf.data() + (t & 1) * (B * H);
        for (int64_t bi = 0; bi < B; ++bi) {
          const float* wx = Wxp + (bi * T + t) * H;
          float* y = y_step + bi * H;
          const float* bb = b.data() + bi * H;
          for (int64_t i = lo; i < hi; ++i) y[i] = std::tanh(wx[i] + bb[i]);
        }
        #pragma omp barrier
        for (int64_t bi = 0; bi < B; ++bi) {
          for (int64_t i = lo; i < hi; ++i) {
            ug[bi * H + i] = 0.0f;
            ay[bi * H + i] = 0.0f;
          }
        }
        for (int64_t j = 0; j < H; ++j) {
          const float* row = GAT + j * 2 * H;
          for (int64_t bi = 0; bi < B; ++bi) {
            const float yj = y_step[bi * H + j];
            float* ugb = ug.data() + bi * H;
            float* ayb = ay.data() + bi * H;
            for (int64_t i = lo; i < hi; ++i) ugb[i] += row[i] * yj;
            for (int64_t i = lo; i < hi; ++i) ayb[i] += row[H + i] * yj;
          }
        }
        for (int64_t bi = 0; bi < B; ++bi) {
          const int64_t off = (bi * T + t) * H;
          const float* wgx = Wgxp + off;
          const float* y = y_step + bi * H;
          const float* ugb = ug.data() + bi * H;
          const float* ayb = ay.data() + bi * H;
          float* bb = b.data() + bi * H;
          float* eb = e.data() + bi * H;
          float* cb = c.data() + bi * H;
          float* up = Up + (bi * T + t) * 2 * H;
          for (int64_t i = lo; i < hi; ++i) {
            float b0 = bb[i], e0 = eb[i], c0 = cb[i];
            Ep[off + i] = e0;
            float gate_pre = wgx[i] + ugb[i];
            float s = hardsigmoidf(gate_pre);
            float novelty = std::tanh(std::fabs(ayb[i] - b0));
            float c_decay = c_decay_v[i];
            float stress = novelty * (1.0f - e0);
            float cpost = c_decay * c0 + (1.0f - c_decay) * stress;
            float novelty_eff = novelty * (1.0f - c_suppress * cpost);
            float tb = std::tanh(b0);
            float k_sig = ks[i] * s + ky[i] * y[i] + kb[i] * tb + kn[i] * novelty_eff + kbias[i] + kcp[i] * cpost;
            float r_sig = rs[i] * s + ry[i] * y[i] + rb[i] * tb + rn[i] * novelty_eff + rbias[i] + rcp[i] * cpost;
            const float tk = std::tanh(k_sig);
            const float ek = std::exp(0.5f * tk);
            const float tr = std::tanh(r_sig);
            const float er = std::exp(0.5f * tr);
            float k_t = kappa_v[i] * ek;
            float r_t = std::min(std::max(recover_v[i] * er, 0.0f), 1.0f);
            if (save_training_tape) {
              Bpre[off + i] = b0; Cpre[off + i] = c0; Gatepre[off + i] = gate_pre;
              TBp[off + i] = tb; TKp[off + i] = tk; EKp[off + i] = ek; TRp[off + i] = tr; ERp[off + i] = er;
            }
            float p = s * e0;
            float write = p * ayb[i];
            float bn = (1.0f - gate_alpha) * b0 + betap[i] + lam * (p * ayb[i]);
            float en = std::min(std::max(e0 + r_t * (1.0f - e0) - k_t * p, 0.0f), 1.0f);
            up[i] = y[i]; up[H + i] = bn;
            Np[off + i] = novelty; Pp[off + i] = p; Ap[off + i] = ayb[i]; Wp[off + i] = write;
            Cp[off + i] = cpost;
            bb[i] = bn; eb[i] = en; cb[i] = cpost;
          }
        }
      }
    }
    std::copy(b.begin(), b.end(), Bfinal);
    std::copy(e.begin(), e.end(), Efinal);
    std::copy(c.begin(), c.end(), Cfinal);
    return {U, novel, pout, ayout, wout, eout, cout, bpre, cpre, bfinal, efinal, cfinal, gatepre,
            tbt, tkt, ekt, trt, ert};
  }
#endif

  const int64_t LB = recurrent_lane_tile(B);
  const int64_t n_blocks = (B + LB - 1) / LB;
  #pragma omp parallel for schedule(static) if (n_blocks > 1)
  for (int64_t blk = 0; blk < n_blocks; ++blk) {
    const int64_t b0_lane = blk * LB;
    const int64_t nb = std::min<int64_t>(LB, B - b0_lane);
    std::vector<float> b(nb * H), e(nb * H), c(nb * H);
    std::copy(Binit + b0_lane * H, Binit + (b0_lane + nb) * H, b.begin());
    std::copy(Einit + b0_lane * H, Einit + (b0_lane + nb) * H, e.begin());
    std::copy(Cinit + b0_lane * H, Cinit + (b0_lane + nb) * H, c.begin());
    std::vector<float> y(nb * H), ug(nb * H), ay(nb * H);
    std::vector<float> y_operand(round_operand ? nb * H : 0);
    std::vector<double> wide_gate(double_operand ? nb * H : 0), wide_expression(wide_gate.size());
    for (int64_t t = 0; t < T; ++t) {
      for (int64_t k = 0; k < nb; ++k) {
        const float* wx = Wxp + ((b0_lane + k) * T + t) * H;
        float* yk = y.data() + k * H;
        const float* bk = b.data() + k * H;
        for (int64_t i = 0; i < H; ++i) yk[i] = std::tanh(wx[i] + bk[i]);
      }
      if (round_operand) {
        for (int64_t i = 0; i < nb * H; ++i) y_operand[i] = round_core_operand(y[i], operand_dtype);
        recurrent_matvec_blocked(GAT, y_operand.data(), ug.data(), ay.data(), nb, H);
        for (int64_t i = 0; i < nb * H; ++i) {
          ug[i] = round_core_operand(ug[i], operand_dtype);
          ay[i] = round_core_operand(ay[i], operand_dtype);
        }
      } else if (double_operand) {
        recurrent_matvec_blocked(double_weights, y.data(), wide_gate.data(), wide_expression.data(), nb, H);
        std::copy(wide_gate.begin(), wide_gate.end(), ug.begin());
        std::copy(wide_expression.begin(), wide_expression.end(), ay.begin());
      } else {
        recurrent_matvec_blocked(GAT, y.data(), ug.data(), ay.data(), nb, H);
      }
      for (int64_t k = 0; k < nb; ++k) {
        const int64_t bi = b0_lane + k;
        const int64_t off = (bi * T + t) * H;
        const float* wgx = Wgxp + off;
        const float* yk = y.data() + k * H;
        const float* ugk = ug.data() + k * H;
        const float* ayk = ay.data() + k * H;
        float* bk = b.data() + k * H;
        float* ek_s = e.data() + k * H;
        float* ck = c.data() + k * H;
        float* up = Up + (bi * T + t) * 2 * H;
        for (int64_t i = 0; i < H; ++i) {
          float b0 = bk[i], e0 = ek_s[i], c0 = ck[i];
          Ep[off + i] = e0;
          float gate_pre = wgx[i] + ugk[i];
          float s = hardsigmoidf(gate_pre);
          float novelty = std::tanh(std::fabs(ayk[i] - b0));
          float c_decay = c_decay_v[i];
          float stress = novelty * (1.0f - e0);
          float cpost = c_decay * c0 + (1.0f - c_decay) * stress;
          float novelty_eff = novelty * (1.0f - c_suppress * cpost);
          float energy_nov = novelty_eff;
          float tb = std::tanh(b0);
          float k_sig = ks[i] * s + ky[i] * yk[i] + kb[i] * tb + kn[i] * energy_nov + kbias[i];
          float r_sig = rs[i] * s + ry[i] * yk[i] + rb[i] * tb + rn[i] * energy_nov + rbias[i];
          k_sig += kcp[i] * cpost; r_sig += rcp[i] * cpost;
          float kappa = kappa_v[i], recover = recover_v[i];
          const float tk = std::tanh(k_sig);
          const float ek = std::exp(0.5f * tk);
          const float tr = std::tanh(r_sig);
          const float er = std::exp(0.5f * tr);
          float k_t = kappa * ek;
          float r_t = std::min(std::max(recover * er, 0.0f), 1.0f);
          if (save_training_tape) {
            Bpre[off + i] = b0; Cpre[off + i] = c0; Gatepre[off + i] = gate_pre;
            TBp[off + i] = tb; TKp[off + i] = tk; EKp[off + i] = ek; TRp[off + i] = tr; ERp[off + i] = er;
          }
          float p = s * e0;
          float write = p * ayk[i];
          float bn = (1.0f - gate_alpha) * b0 + betap[i] + lam * (p * ayk[i]);
          float en = std::min(std::max(e0 + r_t * (1.0f - e0) - k_t * p, 0.0f), 1.0f);
          up[i] = yk[i]; up[H + i] = bn;
          Np[off + i] = novelty; Pp[off + i] = p; Ap[off + i] = ayk[i]; Wp[off + i] = write;
          Cp[off + i] = cpost;
          bk[i] = bn; ek_s[i] = en; ck[i] = cpost;
        }
      }
    }
    std::copy(b.begin(), b.end(), Bfinal + b0_lane * H);
    std::copy(e.begin(), e.end(), Efinal + b0_lane * H);
    std::copy(c.begin(), c.end(), Cfinal + b0_lane * H);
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
            novelty = std::tanh(std::fabs(dnv));
            stress = novelty * (1.0f - e0);
            c_for_novelty = c_decay * c0 + (1.0f - c_decay) * stress;
            energy_nov = novelty * (1.0f - c_suppress * cpost);
            tb = std::tanh(b0);
            tk = std::tanh(ks[i] * s + ky[i] * yk[i] + kb[i] * tb + kn[i] * energy_nov + kbias[i] + kcp[i] * cpost);
            tr = std::tanh(rs[i] * s + ry[i] * yk[i] + rb[i] * tb + rn[i] * energy_nov + rbias[i] + rcp[i] * cpost);
            ek = std::exp(0.5f * tk);
            er = std::exp(0.5f * tr);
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
      if (round_operand) {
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
  const float* kp = key.data_ptr<float>();
  const float* vp = value.data_ptr<float>();
  const float* bp = beta.data_ptr<float>();
  float* op = output.data_ptr<float>();

  #pragma omp parallel for schedule(static) if (B > 1)
  for (int64_t bi = 0; bi < B; ++bi) {
    std::vector<float> state(H * H, 0.0f);
    std::vector<float> recon(H, 0.0f);
    for (int64_t t = 0; t < T; ++t) {
      const int64_t off = (bi * T + t) * H;
      for (int64_t row = 0; row < H; ++row) {
        float sum = 0.0f;
        for (int64_t col = 0; col < H; ++col) {
          sum += state[row * H + col] * kp[off + col];
        }
        recon[row] = sum;
        op[off + row] = sum;
      }
      const float bt = bp[bi * T + t];
      for (int64_t row = 0; row < H; ++row) {
        const float scaled_error = bt * (vp[off + row] - recon[row]);
        for (int64_t col = 0; col < H; ++col) {
          state[row * H + col] += scaled_error * kp[off + col];
        }
      }
    }
  }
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
  const int64_t K = patch.size(1);
  torch::Tensor output = torch::empty({B, N, K, D}, inputs.options().dtype(torch::kFloat32));
  const float* xp = inputs.data_ptr<float>();
  const int64_t* pp = patch.data_ptr<int64_t>();
  float* op = output.data_ptr<float>();
  #pragma omp parallel for schedule(static) if (B > 1)
  for (int64_t bi = 0; bi < B; ++bi) {
    for (int64_t cell = 0; cell < N; ++cell) {
      for (int64_t neighbor = 0; neighbor < K; ++neighbor) {
        const int64_t source = pp[cell * K + neighbor];
        for (int64_t dim = 0; dim < D; ++dim) {
          op[((bi * N + cell) * K + neighbor) * D + dim] =
              xp[(bi * N + source) * D + dim];
        }
      }
    }
  }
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
std::vector<torch::Tensor> dabsn_long_scan_infer_cpu(
    torch::Tensor write, torch::Tensor plasticity,
    torch::Tensor l0, torch::Tensor e0, torch::Tensor r0,
    double retain_d, double eretain_d, double rdecay_d, double rstrength_d) {
  write = write.contiguous(); plasticity = plasticity.contiguous();
  l0 = l0.contiguous(); e0 = e0.contiguous(); r0 = r0.contiguous();
  const int64_t B = write.size(0), T = write.size(1), H = write.size(2);
  const float retain = (float)retain_d, er = (float)eretain_d, rd = (float)rdecay_d,
              rs = (float)rstrength_d;
  const float one_er = 1.0f - er, one_rd = 1.0f - rd, one_retain = 1.0f - retain;
  torch::Tensor out = torch::empty({B, T, H}, write.options());
  torch::Tensor lf = torch::empty({B, H}, write.options());
  torch::Tensor ef = torch::empty({B, H}, write.options());
  torch::Tensor rf = torch::empty({B, H}, write.options());
  const float* W = write.data_ptr<float>(); const float* Pp = plasticity.data_ptr<float>();
  const float* L0 = l0.data_ptr<float>(); const float* E0 = e0.data_ptr<float>();
  const float* R0 = r0.data_ptr<float>();
  float* O = out.data_ptr<float>(); float* LF = lf.data_ptr<float>();
  float* EF = ef.data_ptr<float>(); float* RF = rf.data_ptr<float>();
  constexpr int64_t BH = 64;
  const int64_t nh = (H + BH - 1) / BH;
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
      for (int64_t t = 0; t < T; ++t) {
        const int64_t base = (b * T + t) * H + h0;
        for (int64_t k = 0; k < w_len; ++k) {
          const float w = W[base + k];
          const float e_prev = E[k];
          E[k] = er * E[k] + one_er * w;
          const float pe = std::tanh(std::fabs(w - e_prev));
          const float ps = Pp[base + k] * pe;
          R[k] = rd * R[k] + one_rd * (1.0f - pe);
          const float eff = retain + one_retain * rs * R[k];
          const float upd = (1.0f - eff) * (ps * w);
          L[k] = eff * L[k] + upd;
          O[base + k] = L[k];
        }
      }
      for (int64_t k = 0; k < w_len; ++k) {
        LF[b * H + h0 + k] = L[k];
        EF[b * H + h0 + k] = E[k];
        RF[b * H + h0 + k] = R[k];
      }
    }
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
            for (int64_t k = 0; k < w_len; ++k) {
              const float w = W[base + k];
              const float e_prev = E[k];
              E[k] = er * E[k] + one_er * w;
              const float pe = std::tanh(std::fabs(w - e_prev));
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
            const float pe = std::tanh(std::fabs(w - E[k]));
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
            const float pe = std::tanh(std::fabs(d));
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
      std::vector<compute_t> qn(H), qc(4), sshort(n_max), sperm(n_max), sinduct(n_max), coef(N);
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
          sshort[j] = std::exp(short_score - max_s);
          sperm[j] = std::exp(sperm[j] - max_p);
          zs += sshort[j];
          zp += sperm[j];
          if (induct[j]) {
            sinduct[j] = max_i == max_s ? sshort[j] : std::exp(short_score - max_i);
            zi += sinduct[j];
          }
        }
        std::fill(coef.begin(), coef.end(), 0.0f);
        const compute_t inv_zs = (any_allow && zs > 0.0f) ? (sg / zs) : 0.0f;
        const compute_t inv_zp = (any_allow && zp > 0.0f) ? (pg / zp) : 0.0f;
        const compute_t inv_zi = (any_induct && zi > 0.0f) ? (ig / zi) : 0.0f;
        for (int64_t j = 0; j < cnt; ++j) {
          if (allow[j] && (inv_zs != 0.0f || inv_zp != 0.0f)) {
            const int64_t n = order[b * N + j];
            coef[n] += inv_zs * sshort[j] + inv_zp * sperm[j];
          }
          if (induct[j] && inv_zi != 0.0f) {
            const int64_t n = order[b * N + j];
            const int64_t f = std::min<int64_t>(n + 1, N - 1);
            coef[f] += inv_zi * sinduct[j];
          }
        }
        compute_t* o = O + (b * Q + r) * H;
        for (int64_t n = 0; n < N; ++n) {
          const compute_t cf = coef[n];
          if (cf == 0.0f) continue;
          const scalar_t* w = W + b * wb_stride + n * H;
          for (int64_t h = 0; h < H; ++h) o[h] += cf * static_cast<compute_t>(w[h]);
        }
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
struct PreparedDecodePage {
  explicit PreparedDecodePage(const PreparedPageTensors& page)
      : writes(page[0].accessor<scalar_t, 3>()), successors(page[1].accessor<scalar_t, 3>()),
        positions(page[2].accessor<int64_t, 2>()), features(page[3].accessor<scalar_t, 3>()),
        norm(page[4].accessor<float, 2>()), admission(page[5].accessor<scalar_t, 2>()),
        bias(page[6].accessor<scalar_t, 2>()), valid(page[7].accessor<bool, 2>()) {}

  torch::TensorAccessor<scalar_t, 3> writes, successors;
  torch::TensorAccessor<int64_t, 2> positions;
  torch::TensorAccessor<scalar_t, 3> features;
  torch::TensorAccessor<float, 2> norm;
  torch::TensorAccessor<scalar_t, 2> admission, bias;
  torch::TensorAccessor<bool, 2> valid;
};

template <typename scalar_t>
float prepared_dot(const float* query, torch::TensorAccessor<scalar_t, 1> row, int64_t size) {
  if constexpr (std::is_same_v<scalar_t, float>) {
    if (row.stride(0) == 1) return dot8(query, row.data(), size);
  }
  float result = 0.0f;
  for (int64_t h = 0; h < size; ++h) result += query[h] * static_cast<float>(row[h]);
  return result;
}

torch::Tensor prepared_bank_read_decode_cpu(
    torch::Tensor query, torch::Tensor cocktail, torch::Tensor query_starts,
    const std::vector<PreparedPageTensors>& tensors, int64_t entries,
    float scale, float cocktail_gain, float short_gain, float pad_gain, float induct_gain) {
  query = query.contiguous(); cocktail = cocktail.contiguous(); query_starts = query_starts.contiguous();
  const int64_t B = query.size(0), Q = query.size(1), H = query.size(2);
  TORCH_CHECK(cocktail.sizes() == at::IntArrayRef({B, Q, 4}) &&
              query_starts.sizes() == at::IntArrayRef({B}),
              "CPU prepared decode expects cocktail [B,Q,4] and query starts [B]");
  auto result = torch::zeros_like(query);
  if (entries == 0 || B == 0 || Q == 0) return result;
  TORCH_CHECK(!tensors.empty(), "CPU prepared decode is missing bank pages");
  const int64_t page_size = tensors.front()[0].size(1);
  const int64_t page_count = (entries + page_size - 1) / page_size;
  TORCH_CHECK(page_count <= static_cast<int64_t>(tensors.size()),
              "CPU prepared decode entry bound exceeds page capacity");
  const int64_t shards = std::min(page_count, std::max<int64_t>(1, at::get_num_threads() / (B * Q)));
  const float gains[3] = {short_gain, pad_gain, induct_gain};
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float* queries = query.data_ptr<float>();
  const float* cocktails = cocktail.data_ptr<float>();
  const int64_t* starts = query_starts.data_ptr<int64_t>();
  auto sums = torch::zeros({B * Q, shards, 3, H}, query.options());
  auto stats = torch::empty({B * Q, shards, 3, 2}, query.options());
  float* sum_data = sums.data_ptr<float>();
  float* stat_data = stats.data_ptr<float>();
  float* out = result.data_ptr<float>();

  AT_DISPATCH_FLOATING_TYPES_AND2(torch::kHalf, torch::kBFloat16, tensors.front()[0].scalar_type(),
                               "prepared_bank_read_decode_cpu", [&] {
    std::vector<PreparedDecodePage<scalar_t>> pages;
    pages.reserve(page_count);
    for (int64_t page = 0; page < page_count; ++page) pages.emplace_back(tensors[page]);

    at::parallel_for(0, B * Q * shards, 1, [&](int64_t begin, int64_t end) {
      std::vector<float> short_scores(page_size), permanent_scores(page_size);
      for (int64_t task = begin; task < end; ++task) {
        const int64_t query_index = task / shards, shard = task % shards;
        const int64_t batch = query_index / Q, position = starts[batch] + query_index % Q;
        const float* q = queries + query_index * H;
        const float* c = cocktails + query_index * 4;
        float* numerator = sum_data + task * 3 * H;
        float max_score[3] = {neg_inf, neg_inf, neg_inf};
        float denominator[3] = {};
        for (int64_t pi = page_count * shard / shards; pi < page_count * (shard + 1) / shards; ++pi) {
          const auto& page = pages[pi];
          const int64_t rows = std::min(page_size, entries - pi * page_size);
          float page_max[3] = {neg_inf, neg_inf, neg_inf};
          for (int64_t i = 0; i < rows; ++i) {
            if (!page.valid[batch][i] || page.positions[batch][i] > position) continue;
            const float bias = static_cast<float>(page.bias[batch][i]);
            const float admission = static_cast<float>(page.admission[batch][i]);
            const float short_score = prepared_dot(q, page.writes[batch][i], H)
                                      * page.norm[batch][i] * scale + (bias + admission);
            const float permanent_score = short_score + cocktail_gain * prepared_dot(c, page.features[batch][i], 4);
            short_scores[i] = short_score;
            permanent_scores[i] = permanent_score;
            page_max[0] = std::max(page_max[0], short_score);
            page_max[1] = std::max(page_max[1], permanent_score);
            if (page.positions[batch][i] < position) page_max[2] = std::max(page_max[2], short_score);
          }
          for (int k = 0; k < 3; ++k) {
            if (gains[k] == 0.0f || page_max[k] <= max_score[k]) continue;
            const float factor = std::exp(max_score[k] - page_max[k]);
            for (int64_t h = 0; h < H; ++h) numerator[k * H + h] *= factor;
            denominator[k] *= factor;
            max_score[k] = page_max[k];
          }
          for (int64_t i = 0; i < rows; ++i) {
            if (!page.valid[batch][i] || page.positions[batch][i] > position) continue;
            const auto w = page.writes[batch][i];
            const auto next = page.successors[batch][i];
            const float scores[3] = {short_scores[i], permanent_scores[i], short_scores[i]};
            const bool older = page.positions[batch][i] < position;
            for (int k = 0; k < 3; ++k) {
              if (gains[k] == 0.0f || max_score[k] == neg_inf || (k == 2 && !older)) continue;
              const float weight = std::exp(scores[k] - max_score[k]);
              denominator[k] += weight;
              const auto values = k == 2 ? next : w;
              for (int64_t h = 0; h < H; ++h) numerator[k * H + h] += weight * static_cast<float>(values[h]);
            }
          }
        }
        for (int k = 0; k < 3; ++k) {
          stat_data[task * 6 + k * 2] = max_score[k];
          stat_data[task * 6 + k * 2 + 1] = denominator[k];
        }
      }
    });
  });

  at::parallel_for(0, B * Q, 1, [&](int64_t begin, int64_t end) {
    for (int64_t q = begin; q < end; ++q) {
      for (int k = 0; k < 3; ++k) {
        float maximum = neg_inf;
        for (int64_t s = 0; s < shards; ++s) maximum = std::max(maximum, stat_data[(q * shards + s) * 6 + k * 2]);
        if (maximum == neg_inf) continue;
        float denominator = 0.0f;
        for (int64_t s = 0; s < shards; ++s) {
          const int64_t index = (q * shards + s) * 6 + k * 2;
          denominator += stat_data[index + 1] * std::exp(stat_data[index] - maximum);
        }
        for (int64_t s = 0; s < shards; ++s) {
          const int64_t index = (q * shards + s) * 6 + k * 2;
          const float factor = gains[k] * std::exp(stat_data[index] - maximum) / denominator;
          const float* numerator = sum_data + ((q * shards + s) * 3 + k) * H;
          for (int64_t h = 0; h < H; ++h) out[q * H + h] += factor * numerator[h];
        }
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
