// Native C++/BLAS/ATen-parallel Capacity addressing, selected-row scan, and
// analytic temporal credit (BPTT and online, standard and gated).
//
// Memory & speed guarantees:
// - address(): chunked BLAS GEMM and parallel argmax with a scalar-order fallback
//   whenever the GEMM score margin cannot establish the same winner.
// - Dense forward/backward: BLAS matmuls + cache-contiguous (b, t, c) channel-tiled
//   parallel scans (bitwise identical to scalar reference).
// - Bucketed sparse forward/backward (BPTT & online, standard & gated):
//   O(M + G) counting sort, tile-bounded (TILE_M=512) per-bucket BLAS GEMMs across
//   ATen worker threads, zero inner-loop dtype switches, in-place buffer reuse
//   (no full-sequence gather matrices, no dre/u duplicates), and compact touched-row
//   allocations in sparse online mode.
// - Arbitrary sparse routes: hoisted dtype dispatch + batch-parallel execution.

#include <torch/extension.h>
#include <ATen/Context.h>
#include <ATen/Parallel.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using at::Tensor;

namespace {

constexpr int64_t kBucketTileM = 512;
constexpr int64_t kAddressScratchBytes = 16LL * 1024 * 1024;

template <int Mode, typename T>
inline T apply_operand(T x) {
  if constexpr (Mode == 1) {
    return static_cast<T>(static_cast<at::Half>(x));
  } else if constexpr (Mode == 2) {
    return static_cast<T>(static_cast<at::BFloat16>(x));
  } else {
    return x;
  }
}

template <typename T>
inline T operand_rt(T x, int64_t mode) {
  if (mode == 1) return static_cast<T>(static_cast<at::Half>(x));
  if (mode == 2) return static_cast<T>(static_cast<at::BFloat16>(x));
  return x;
}

Tensor operands_tensor(const Tensor& x, int64_t mode) {
  if (mode == 0) return x;
  return x.to(mode == 1 ? at::kHalf : at::kBFloat16).to(x.scalar_type());
}

void check_cpu_floating_table(const Tensor& t) {
  TORCH_CHECK(t.device().is_cpu() && t.is_contiguous(),
              "Capacity row tables must be contiguous CPU tensors");
  const auto dt = t.scalar_type();
  TORCH_CHECK(dt == at::kFloat || dt == at::kDouble || dt == at::kHalf || dt == at::kBFloat16,
              "Capacity row tables must be floating point");
}

void same_storage_contract(const Tensor& x, const std::vector<Tensor>& tensors) {
  TORCH_CHECK(x.device().is_cpu() && x.is_contiguous(), "Capacity requires contiguous CPU tensors");
  for (const auto& t : tensors) {
    TORCH_CHECK(t.device().is_cpu() && t.is_contiguous() && t.scalar_type() == x.scalar_type(),
                "Capacity native floating inputs must share CPU device, dtype and contiguous layout");
  }
}

void check_indices(const Tensor& indices) {
  TORCH_CHECK(indices.device().is_cpu() && indices.is_contiguous() && indices.scalar_type() == at::kLong,
              "Capacity native indices must be contiguous CPU int64");
}

// Copy [count] elements starting at [elem_offset] from any supported floating table
// into scalar_t destination, applying operand quantization once outside inner loops.
template <typename scalar_t>
void load_table_slice(const Tensor& table, int64_t elem_offset, int64_t count,
                      int64_t operand_mode, scalar_t* dst) {
  const auto dt = table.scalar_type();
  auto convert_loop = [&](auto* src_base) {
    const auto* src = src_base + elem_offset;
    if (operand_mode == 0) {
      for (int64_t i = 0; i < count; ++i) dst[i] = static_cast<scalar_t>(src[i]);
    } else if (operand_mode == 1) {
      for (int64_t i = 0; i < count; ++i) {
        dst[i] = static_cast<scalar_t>(static_cast<at::Half>(static_cast<scalar_t>(src[i])));
      }
    } else {
      for (int64_t i = 0; i < count; ++i) {
        dst[i] = static_cast<scalar_t>(static_cast<at::BFloat16>(static_cast<scalar_t>(src[i])));
      }
    }
  };
  switch (dt) {
    case at::kFloat: convert_loop(table.data_ptr<float>()); break;
    case at::kDouble: convert_loop(table.data_ptr<double>()); break;
    case at::kHalf: convert_loop(table.data_ptr<at::Half>()); break;
    case at::kBFloat16: convert_loop(table.data_ptr<at::BFloat16>()); break;
    default: TORCH_CHECK(false, "Unsupported Capacity row dtype");
  }
}

template <typename scalar_t>
scalar_t scalar_item_as(const Tensor& t) {
  scalar_t out = 0;
  load_table_slice<scalar_t>(t, 0, 1, 0, &out);
  return out;
}

struct RowTable {
  const void* data;
  at::ScalarType dtype;
  explicit RowTable(const Tensor& t) : data(t.const_data_ptr()), dtype(t.scalar_type()) {
    check_cpu_floating_table(t);
  }
  template <typename T>
  inline T get(int64_t index) const {
    switch (dtype) {
      case at::kFloat: return static_cast<T>(static_cast<const float*>(data)[index]);
      case at::kDouble: return static_cast<T>(static_cast<const double*>(data)[index]);
      case at::kHalf: return static_cast<T>(static_cast<const at::Half*>(data)[index]);
      case at::kBFloat16: return static_cast<T>(static_cast<const at::BFloat16*>(data)[index]);
      default: TORCH_CHECK(false, "Unsupported Capacity row dtype");
    }
  }
};

template <typename T>
inline void gated_act_and_deriv(T u, T g, int64_t act_mode, T& a, T& da_du, T& da_dg) {
  if (act_mode == 1) {
    T sig = static_cast<T>(1) / (static_cast<T>(1) + std::exp(-g));
    T silu_g = g * sig;
    T dsilu_g = sig * (static_cast<T>(1) + g * (static_cast<T>(1) - sig));
    a = silu_g * u;
    da_du = silu_g;
    da_dg = dsilu_g * u;
  } else {
    T u_act = std::tanh(u);
    T g_act = static_cast<T>(1) / (static_cast<T>(1) + std::exp(-g));
    a = g_act * u_act;
    da_du = g_act * (static_cast<T>(1) - u_act * u_act);
    da_dg = g_act * (static_cast<T>(1) - g_act) * u_act;
  }
}

struct BucketSchedule {
  int64_t M = 0;
  int64_t G = 0;
  std::vector<int64_t> bucket;    // [M]
  std::vector<int64_t> off;       // [G + 1]
  std::vector<int64_t> perm;      // [M] sorted stably by bucket (thus (b, t) ordered within g)
  std::vector<int64_t> nonempty;  // bucket IDs with count > 0
  struct WorkTile {
    int64_t g;
    int64_t lo;
    int64_t hi;
  };
  std::vector<WorkTile> tiles;
};

BucketSchedule build_bucket_schedule(const Tensor& indices, int64_t B, int64_t T,
                                     int64_t A, int64_t C, bool sparse, int64_t unit_width) {
  BucketSchedule sched;
  const int64_t M = B * T;
  TORCH_CHECK(A > 0 && C > 0 && C % A == 0, "Capacity grouped schedule requires C divisible by A");
  const int64_t G = C / A;
  sched.M = M;
  sched.G = G;
  sched.bucket.resize(M);
  sched.off.assign(G + 1, 0);
  sched.perm.resize(M);
  if (M == 0) return sched;

  if (sparse) {
    TORCH_CHECK(unit_width > 0 && A % unit_width == 0, "Invalid Capacity unit_width");
    const int64_t A_unit = A / unit_width;
    const int64_t C_unit = C / unit_width;
    TORCH_CHECK(indices.dim() == 3 && indices.size(0) == B && indices.size(1) == T &&
                    indices.size(2) == A_unit,
                "Capacity grouped indices shape mismatch");
    const auto* ip = indices.data_ptr<int64_t>();
    for (int64_t m = 0; m < M; ++m) {
      const int64_t base = ip[m * A_unit];
      TORCH_CHECK(base >= 0 && base < C_unit && (base % A_unit == 0),
                  "Capacity row index out of range or non-canonical bucket");
      for (int64_t u = 1; u < A_unit; ++u) {
        const int64_t idx = ip[m * A_unit + u];
        TORCH_CHECK(idx == base + u,
                    "Capacity bucketed routes must select one contiguous bucket");
      }
      const int64_t g = base / A_unit;
      sched.bucket[m] = g;
      sched.off[g + 1] += 1;
    }
  } else {
    TORCH_CHECK(G == 1, "Dense grouped schedule expects single bucket");
    std::fill(sched.bucket.begin(), sched.bucket.end(), 0);
    sched.off[1] = M;
  }

  for (int64_t g = 0; g < G; ++g) {
    sched.off[g + 1] += sched.off[g];
  }
  std::vector<int64_t> cursor(sched.off.begin(), sched.off.begin() + G);
  for (int64_t m = 0; m < M; ++m) {
    const int64_t g = sched.bucket[m];
    sched.perm[cursor[g]++] = m;
  }
  sched.nonempty.reserve(std::min(G, M));
  for (int64_t g = 0; g < G; ++g) {
    const int64_t lo = sched.off[g], hi = sched.off[g + 1];
    if (lo < hi) {
      sched.nonempty.push_back(g);
      for (int64_t p0 = lo; p0 < hi; p0 += kBucketTileM) {
        sched.tiles.push_back({g, p0, std::min(p0 + kBucketTileM, hi)});
      }
    }
  }
  return sched;
}

template <typename Fn>
void run_parallel_buckets(int64_t count, Fn&& fn) {
  if (count <= 0) return;
  if (count == 1) {
    fn(0, 1);
  } else {
    at::parallel_for(0, count, 1, std::forward<Fn>(fn));
  }
}

}  // namespace

Tensor address(Tensor x, Tensor projection, int64_t active) {
  same_storage_contract(x, {projection});
  TORCH_CHECK(x.dim() == 3 && (projection.dim() == 2 || projection.dim() == 3) && active > 0);
  TORCH_CHECK(projection.size(-1) == x.size(2) && projection.size(-2) > 0);
  const auto B = x.size(0), T = x.size(1), D = x.size(2);
  const auto M = B * T;
  const auto L = projection.dim() == 3 ? projection.size(0) : 1;
  const auto N = projection.size(projection.dim() - 2);
  const auto LN = L * N;
  auto out = at::empty({B, T, active}, x.options().dtype(at::kLong));
  if (M == 0) return out;
  auto* ids = out.data_ptr<int64_t>();
  if (D == 0) {
    at::parallel_for(0, M, 256, [&](int64_t m0, int64_t m1) {
      for (int64_t m = m0; m < m1; ++m) {
        for (int64_t a = 0; a < active; ++a) ids[m * active + a] = a;
      }
    });
    return out;
  }

  auto x_2d = x.reshape({M, D});
  auto proj_2d_t = projection.reshape({LN, D}).transpose(0, 1);
  // oneDNN can run float32 matmul with reduced-precision operands. Use its
  // ordinary double BLAS fallback for routing independently of that setting.
  const bool widen = x.scalar_type() == at::kFloat && at::hasMKLDNN()
                     && at::globalContext().userEnabledMkldnn();
  if (widen) {
    x_2d = x_2d.to(at::kDouble);
    proj_2d_t = proj_2d_t.to(at::kDouble);
  }
  const int64_t elem_bytes = static_cast<int64_t>(x_2d.element_size());
  const int64_t chunk_m = std::min<int64_t>(
      M, std::max<int64_t>(1, kAddressScratchBytes / std::max<int64_t>(1, LN * elem_bytes)));
  auto scores_buf = at::empty({chunk_m, LN}, x_2d.options());

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_address", [&] {
    const auto* xp = x.data_ptr<scalar_t>();
    const auto* pp = projection.data_ptr<scalar_t>();
    const long double relative_error = 8.0L * D * std::numeric_limits<scalar_t>::epsilon();
    // Allow for underflow, including BLAS implementations that flush subnormals.
    const long double absolute_error = 4.0L * D * std::numeric_limits<scalar_t>::min();
    const long double max_value = std::numeric_limits<scalar_t>::max();

    std::vector<scalar_t> p_level_max(L, static_cast<scalar_t>(0));
    bool proj_nonfinite = false;
    for (int64_t l = 0; l < L; ++l) {
      scalar_t pmax = 0;
      for (int64_t i = 0; i < N * D; ++i) {
        scalar_t v = std::fabs(pp[l * N * D + i]);
        if (!std::isfinite(v)) {
          proj_nonfinite = true;
        } else if (v > pmax) {
          pmax = v;
        }
      }
      p_level_max[l] = pmax;
    }

    for (int64_t m0 = 0; m0 < M; m0 += chunk_m) {
      const int64_t cm = std::min<int64_t>(chunk_m, M - m0);
      auto scores_slice = scores_buf.narrow(0, 0, cm);
      at::mm_out(scores_slice, x_2d.narrow(0, m0, cm), proj_2d_t);
      const auto* sp = widen ? nullptr : scores_slice.data_ptr<scalar_t>();
      const auto* wide_scores = widen ? scores_slice.data_ptr<double>() : nullptr;

      at::parallel_for(0, cm, 64, [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
          const int64_t m = m0 + i;
          const auto* xm = xp + m * D;
          long double x_l1 = 0;
          for (int64_t d = 0; d < D; ++d) x_l1 += std::fabs(xm[d]);
          const bool x_finite = std::isfinite(x_l1);

          int64_t bucket = 0;
          for (int64_t l = 0; l < L; ++l) {
            const int64_t score_offset = i * LN + l * N;
            double best = -std::numeric_limits<double>::infinity();
            double second_best = best;
            int64_t digit = 0;
            bool any_nonfinite = false;
            for (int64_t n = 0; n < N; ++n) {
              const double s = widen ? wide_scores[score_offset + n] : sp[score_offset + n];
              if (!std::isfinite(s)) {
                any_nonfinite = true;
              }
              if (s > best) {
                second_best = best;
                best = s;
                digit = n;
              } else if (s > second_best) {
                second_best = s;
              }
            }

            const long double magnitude = x_l1 * p_level_max[l];
            const long double err = relative_error * magnitude + absolute_error;
            if (proj_nonfinite || !x_finite || any_nonfinite ||
                relative_error >= 1.0L || magnitude > max_value / 2 ||
                !(static_cast<long double>(best) - second_best > 2 * err)) {
              scalar_t s_best = -std::numeric_limits<scalar_t>::infinity();
              int64_t s_digit = 0;
              const auto* pl = pp + l * N * D;
              for (int64_t n = 0; n < N; ++n) {
                scalar_t score = 0;
                const auto* pn = pl + n * D;
                for (int64_t d = 0; d < D; ++d) score += xm[d] * pn[d];
                // Strict comparison deliberately retains the first row on a tie.
                if (score > s_best || (std::isnan(score) && !std::isnan(s_best))) {
                  s_best = score;
                  s_digit = n;
                }
              }
              digit = s_digit;
            }
            bucket = bucket * N + digit;
          }
          for (int64_t a = 0; a < active; ++a) {
            ids[m * active + a] = bucket * active + a;
          }
        }
      });
    }
  });
  return out;
}

std::vector<Tensor> forward(Tensor x, Tensor key, Tensor bias, Tensor logit,
                            Tensor value, Tensor gain, Tensor features,
                            Tensor indices, bool sparse, int64_t operand_mode) {
  same_storage_contract(x, {features});
  check_indices(indices);
  if (!sparse) {
    same_storage_contract(x, {key, bias, logit, value, gain});
  } else {
    check_cpu_floating_table(key);
    check_cpu_floating_table(bias);
    check_cpu_floating_table(logit);
    check_cpu_floating_table(value);
    check_cpu_floating_table(gain);
  }
  TORCH_CHECK(x.dim() == 3 && key.dim() == 2 && value.dim() == 2 && gain.numel() == 1);
  const auto B = x.size(0), T = x.size(1), D = x.size(2), C = key.size(0), S = value.size(1);
  TORCH_CHECK(key.size(1) == D && bias.sizes() == at::IntArrayRef({C}) && logit.sizes() == bias.sizes());
  TORCH_CHECK(value.size(0) == C && features.sizes() == at::IntArrayRef({B, C}));
  TORCH_CHECK(!sparse || (indices.dim() == 3 && indices.size(0) == B && indices.size(1) == T));
  const auto A = sparse ? indices.size(2) : C;

  if (!sparse) {
    if (B == 0 || T == 0) {
      auto empty_a = at::empty({B, T, C}, x.options());
      return {at::zeros({B, T, S}, x.options()), empty_a, at::empty_like(empty_a), at::empty_like(empty_a)};
    }
    auto acts = operands_tensor(
        at::tanh(operands_tensor(
            at::matmul(x.reshape({B * T, D}), operands_tensor(key, operand_mode).transpose(0, 1)) +
                operands_tensor(bias, operand_mode),
            operand_mode)),
        operand_mode).reshape({B, T, C});
    auto old = at::empty_like(acts);
    auto states = at::empty_like(acts);
    auto rho = at::sigmoid(logit);
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_dense_recurrence", [&] {
      const auto* ap = acts.data_ptr<scalar_t>();
      const auto* rp = rho.data_ptr<scalar_t>();
      auto* zp = features.data_ptr<scalar_t>();
      auto* op = old.data_ptr<scalar_t>();
      auto* sp = states.data_ptr<scalar_t>();
      constexpr int64_t BC = 64;
      const int64_t nc = (C + BC - 1) / BC;
      at::parallel_for(0, B * nc, 1, [&](int64_t idx0, int64_t idx1) {
        for (int64_t idx = idx0; idx < idx1; ++idx) {
          const int64_t b = idx / nc;
          const int64_t c0 = (idx % nc) * BC;
          const int64_t c1 = std::min<int64_t>(c0 + BC, C);
          auto* zb = zp + b * C;
          for (int64_t t = 0; t < T; ++t) {
            const int64_t base = (b * T + t) * C;
            for (int64_t c = c0; c < c1; ++c) {
              const scalar_t prev = zb[c];
              const scalar_t r = rp[c];
              const scalar_t next = r * prev + (static_cast<scalar_t>(1) - r) * ap[base + c];
              op[base + c] = prev;
              sp[base + c] = next;
              zb[c] = next;
            }
          }
        }
      });
    });
    auto out = (at::matmul(operands_tensor(states.reshape({B * T, C}), operand_mode),
                           operands_tensor(value, operand_mode)) *
                gain)
                   .reshape({B, T, S});
    return {out, acts, old, states};
  }

  auto out = at::zeros({B, T, S}, x.options());
  auto acts = at::empty({B, T, A}, x.options());
  auto old = at::empty_like(acts);
  auto states = at::empty_like(acts);
  if (B == 0 || T == 0) return {out, acts, old, states};

  const auto* ip = indices.data_ptr<int64_t>();
  const int64_t total_events = B * T * A;
  for (int64_t q = 0; q < total_events; ++q) {
    const int64_t r = ip[q];
    TORCH_CHECK(r >= 0 && r < C, "Capacity row index out of range");
  }

  RowTable keys(key), biases(bias), logits(logit), values(value);
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_forward", [&] {
    const auto* xp = x.data_ptr<scalar_t>();
    auto* zp = features.data_ptr<scalar_t>();
    auto* yp = out.data_ptr<scalar_t>();
    auto* ap = acts.data_ptr<scalar_t>();
    auto* op = old.data_ptr<scalar_t>();
    auto* sp = states.data_ptr<scalar_t>();
    const scalar_t g = scalar_item_as<scalar_t>(gain);
    const bool same_dt = (key.scalar_type() == x.scalar_type() &&
                          bias.scalar_type() == x.scalar_type() &&
                          logit.scalar_type() == x.scalar_type() &&
                          value.scalar_type() == x.scalar_type());
    const scalar_t* kp_fast = same_dt ? key.data_ptr<scalar_t>() : nullptr;
    const scalar_t* bp_fast = same_dt ? bias.data_ptr<scalar_t>() : nullptr;
    const scalar_t* lp_fast = same_dt ? logit.data_ptr<scalar_t>() : nullptr;
    const scalar_t* vp_fast = same_dt ? value.data_ptr<scalar_t>() : nullptr;

    at::parallel_for(0, B, 1, [&](int64_t b0, int64_t b1) {
      for (int64_t b = b0; b < b1; ++b) {
        for (int64_t t = 0; t < T; ++t) {
          const auto* xbt = xp + (b * T + t) * D;
          auto* ybt = yp + (b * T + t) * S;
          for (int64_t a = 0; a < A; ++a) {
            const int64_t q = (b * T + t) * A + a;
            const int64_t r = ip[q];
            scalar_t dot, rho;
            if (same_dt && operand_mode == 0) {
              dot = bp_fast[r];
              const auto* kr = kp_fast + r * D;
              for (int64_t d = 0; d < D; ++d) dot += xbt[d] * kr[d];
              const scalar_t act = std::tanh(dot);
              rho = static_cast<scalar_t>(1) / (static_cast<scalar_t>(1) + std::exp(-lp_fast[r]));
              const scalar_t prev = zp[b * C + r];
              const scalar_t next = rho * prev + (static_cast<scalar_t>(1) - rho) * act;
              ap[q] = act;
              op[q] = prev;
              sp[q] = next;
              zp[b * C + r] = next;
              const auto* vr = vp_fast + r * S;
              const scalar_t gz_scale = g * next;
              for (int64_t s = 0; s < S; ++s) ybt[s] += gz_scale * vr[s];
            } else {
              dot = operand_rt(biases.get<scalar_t>(r), operand_mode);
              for (int64_t d = 0; d < D; ++d) {
                dot += xbt[d] * operand_rt(keys.get<scalar_t>(r * D + d), operand_mode);
              }
              const scalar_t act =
                  operand_rt(std::tanh(operand_rt(dot, operand_mode)), operand_mode);
              rho = static_cast<scalar_t>(1) /
                    (static_cast<scalar_t>(1) + std::exp(-logits.get<scalar_t>(r)));
              const scalar_t prev = zp[b * C + r];
              const scalar_t next = rho * prev + (static_cast<scalar_t>(1) - rho) * act;
              ap[q] = act;
              op[q] = prev;
              sp[q] = next;
              zp[b * C + r] = next;
              const scalar_t next_op = operand_rt(next, operand_mode);
              for (int64_t s = 0; s < S; ++s) {
                ybt[s] += g * next_op * operand_rt(values.get<scalar_t>(r * S + s), operand_mode);
              }
            }
          }
        }
      }
    });
  });
  return {out, acts, old, states};
}

std::vector<Tensor> backward(Tensor x, Tensor key, Tensor logit, Tensor value, Tensor gain,
    Tensor indices, Tensor local, int64_t rows, Tensor acts, Tensor old, Tensor states,
    Tensor gout, Tensor gfinal, Tensor ek, Tensor eb, Tensor er, bool sparse, bool online,
    int64_t operand_mode) {
  same_storage_contract(x, {acts, old, states, gout, gfinal, ek, eb, er});
  if (!sparse) {
    same_storage_contract(x, {key, logit, value, gain});
  } else {
    check_cpu_floating_table(key);
    check_cpu_floating_table(logit);
    check_cpu_floating_table(value);
    check_cpu_floating_table(gain);
  }
  check_indices(indices);
  check_indices(local);
  TORCH_CHECK(x.dim() == 3 && key.dim() == 2 && value.dim() == 2 && acts.dim() == 3 &&
              gain.numel() == 1 && rows >= 0);
  const auto B = x.size(0), T = x.size(1), D = x.size(2), C = key.size(0), S = value.size(1),
             A = acts.size(2);
  TORCH_CHECK(key.size(1) == D && value.size(0) == C && logit.sizes() == at::IntArrayRef({C}));
  TORCH_CHECK(acts.size(0) == B && acts.size(1) == T && old.sizes() == acts.sizes() &&
              states.sizes() == acts.sizes());
  TORCH_CHECK(gout.sizes() == at::IntArrayRef({B, T, S}));
  TORCH_CHECK(!sparse || (indices.sizes() == acts.sizes() && local.sizes() == indices.sizes()));
  TORCH_CHECK(sparse || A == C);
  if (online) {
    TORCH_CHECK(ek.sizes() == at::IntArrayRef({B, C, D}) &&
                eb.sizes() == at::IntArrayRef({B, C}) && er.sizes() == eb.sizes());
  } else {
    TORCH_CHECK(gfinal.sizes() == at::IntArrayRef({B, C}));
  }

  if (!sparse) {
    auto rho = at::sigmoid(logit);
    auto direct = at::matmul(gout.reshape({B * T, S}),
                             operands_tensor(value, operand_mode).transpose(0, 1))
                      .reshape({B, T, C});
    auto used_states = operands_tensor(states, operand_mode);
    auto gv = at::matmul(used_states.reshape({B * T, C}).transpose(0, 1),
                         gout.reshape({B * T, S})) *
              gain;
    auto gg = (direct * used_states).sum();
    auto adjoint = online ? at::zeros({B, C}, x.options()) : gfinal.clone();
    auto da = at::empty_like(acts);
    auto gr = at::zeros({C}, x.options());
    auto input_da = online ? at::empty_like(acts) : da;
    auto eligibility_weight = online ? at::empty_like(acts) : at::empty({0}, x.options());
    auto retention_weight = online ? at::zeros({B, C}, x.options()) : at::empty({0}, x.options());
    auto decay = at::ones({C}, x.options());

    if (B > 0 && T > 0) {
      AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_dense_reverse", [&] {
        const auto* rp = rho.data_ptr<scalar_t>();
        const auto* dp = direct.data_ptr<scalar_t>();
        const auto* ap = acts.data_ptr<scalar_t>();
        const auto* op = old.data_ptr<scalar_t>();
        auto* dz = adjoint.data_ptr<scalar_t>();
        auto* dap = da.data_ptr<scalar_t>();
        auto* idap = input_da.data_ptr<scalar_t>();
        auto* grp = gr.data_ptr<scalar_t>();
        auto* wp = eligibility_weight.data_ptr<scalar_t>();
        auto* rw = retention_weight.data_ptr<scalar_t>();
        auto* cp = decay.data_ptr<scalar_t>();
        const scalar_t g = gain.item<scalar_t>();

        // Channel-tiled parallel reverse scan: disjoint [c0, c1) per task gives
        // unit-stride inner loops, zero cross-thread contention on gr/decay, and
        // bitwise-identical summation order over (b, ti) per channel c.
        constexpr int64_t BC = 32;
        const int64_t nc = (C + BC - 1) / BC;
        at::parallel_for(0, nc, 1, [&](int64_t tile0, int64_t tile1) {
          scalar_t power_buf[BC];
          scalar_t dz_buf[BC];
          scalar_t gr_buf[BC];
          scalar_t rw_buf[BC];
          for (int64_t tile = tile0; tile < tile1; ++tile) {
            const int64_t c0 = tile * BC;
            const int64_t c1 = std::min<int64_t>(c0 + BC, C);
            const int64_t width = c1 - c0;
            for (int64_t k = 0; k < width; ++k) gr_buf[k] = 0;

            for (int64_t b = 0; b < B; ++b) {
              for (int64_t k = 0; k < width; ++k) {
                power_buf[k] = static_cast<scalar_t>(1);
                dz_buf[k] = dz[b * C + c0 + k];
                if (online) rw_buf[k] = rw[b * C + c0 + k];
              }
              for (int64_t ti = 0; ti < T; ++ti) {
                const int64_t t = T - 1 - ti;
                const int64_t base = (b * T + t) * C + c0;
                for (int64_t k = 0; k < width; ++k) {
                  const scalar_t r = rp[c0 + k];
                  const scalar_t a_val = ap[base + k];
                  const scalar_t slope = (static_cast<scalar_t>(1) - r) *
                                         (static_cast<scalar_t>(1) - a_val * a_val);
                  const scalar_t slope_rho =
                      r * (static_cast<scalar_t>(1) - r) * (op[base + k] - a_val);
                  const scalar_t direct_grad = g * dp[base + k];
                  const scalar_t full_grad = direct_grad + dz_buf[k];
                  dap[base + k] = full_grad * slope;
                  gr_buf[k] += full_grad * slope_rho;
                  dz_buf[k] = full_grad * r;
                  if (online) {
                    idap[base + k] = direct_grad * slope;
                    wp[base + k] = power_buf[k] * slope;
                    rw_buf[k] += power_buf[k] * slope_rho;
                    power_buf[k] *= r;
                  }
                }
              }
              for (int64_t k = 0; k < width; ++k) {
                dz[b * C + c0 + k] = dz_buf[k];
                if (online) {
                  rw[b * C + c0 + k] = rw_buf[k];
                  cp[c0 + k] = power_buf[k];
                }
              }
            }
            for (int64_t k = 0; k < width; ++k) grp[c0 + k] = gr_buf[k];
          }
        });
      });
    }

    auto gk = at::matmul(da.reshape({B * T, C}).transpose(0, 1), x.reshape({B * T, D}));
    auto gb = da.sum(at::IntArrayRef({0, 1}));
    auto gx = at::matmul(input_da.reshape({B * T, C}), operands_tensor(key, operand_mode))
                  .reshape({B, T, D});
    if (online) {
      gk += (adjoint.unsqueeze(-1) * ek).sum(0);
      gb += (adjoint * eb).sum(0);
      gr += (adjoint * er).sum(0);
      ek.mul_(decay.reshape({1, C, 1})).add_(at::bmm(eligibility_weight.transpose(1, 2), x));
      eb.mul_(decay).add_(eligibility_weight.sum(1));
      er.mul_(decay).add_(retention_weight);
      return {gx, gk, gb, gr, gv, gg, at::empty({0}, x.options())};
    }
    return {gx, gk, gb, gr, gv, gg, adjoint};
  }

  auto gx = at::zeros_like(x);
  auto gk = at::zeros({rows, D}, x.options());
  auto gb = at::zeros({rows}, x.options());
  auto gr = at::zeros_like(gb);
  auto gv = at::zeros({rows, S}, x.options());
  auto gg = at::zeros({}, x.options());
  auto gp = online ? at::empty({0}, x.options()) : gfinal.clone();
  if (B == 0 || T == 0) return {gx, gk, gb, gr, gv, gg, gp};

  const auto* ip = indices.data_ptr<int64_t>();
  const auto* lp = local.data_ptr<int64_t>();
  for (int64_t q = 0; q < B * T * A; ++q) {
    TORCH_CHECK(ip[q] >= 0 && ip[q] < C && lp[q] >= 0 && lp[q] < rows,
                "Capacity row index out of range");
  }

  RowTable keys(key), logits(logit), values(value);
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_backward", [&] {
    const auto* xp = x.data_ptr<scalar_t>();
    const auto* ap = acts.data_ptr<scalar_t>();
    const auto* op = old.data_ptr<scalar_t>();
    const auto* sp = states.data_ptr<scalar_t>();
    const auto* dy = gout.data_ptr<scalar_t>();
    auto* dx = gx.data_ptr<scalar_t>();
    auto* dk = gk.data_ptr<scalar_t>();
    auto* db = gb.data_ptr<scalar_t>();
    auto* dr = gr.data_ptr<scalar_t>();
    auto* dv = gv.data_ptr<scalar_t>();
    auto* dg = gg.data_ptr<scalar_t>();
    auto* dz = gp.data_ptr<scalar_t>();
    auto* ekey = ek.data_ptr<scalar_t>();
    auto* ebias = eb.data_ptr<scalar_t>();
    auto* erho = er.data_ptr<scalar_t>();
    const scalar_t g = scalar_item_as<scalar_t>(gain);
    const bool same_dt = (key.scalar_type() == x.scalar_type() &&
                          logit.scalar_type() == x.scalar_type() &&
                          value.scalar_type() == x.scalar_type());
    const scalar_t* kp_fast = same_dt ? key.data_ptr<scalar_t>() : nullptr;
    const scalar_t* lp_fast = same_dt ? logit.data_ptr<scalar_t>() : nullptr;
    const scalar_t* vp_fast = same_dt ? value.data_ptr<scalar_t>() : nullptr;

    for (int64_t b = 0; b < B; ++b) {
      for (int64_t ti = 0; ti < T; ++ti) {
        const int64_t t = online ? ti : T - 1 - ti;
        const auto* xbt = xp + (b * T + t) * D;
        const auto* dybt = dy + (b * T + t) * S;
        auto* dxbt = dx + (b * T + t) * D;
        for (int64_t a = 0; a < A; ++a) {
          const int64_t q = (b * T + t) * A + a;
          const int64_t r = ip[q], j = lp[q];
          const scalar_t logit_r = same_dt ? lp_fast[r] : logits.get<scalar_t>(r);
          const scalar_t rho =
              static_cast<scalar_t>(1) / (static_cast<scalar_t>(1) + std::exp(-logit_r));
          const scalar_t act = ap[q];
          const scalar_t slope =
              (static_cast<scalar_t>(1) - rho) * (static_cast<scalar_t>(1) - act * act);
          scalar_t gz = 0;
          const scalar_t z = operand_rt(sp[q], operand_mode);
          if (same_dt && operand_mode == 0) {
            const auto* vr = vp_fast + r * S;
            for (int64_t s = 0; s < S; ++s) {
              const scalar_t cot = dybt[s];
              gz += g * cot * vr[s];
              dv[j * S + s] += g * z * cot;
              *dg += cot * z * vr[s];
            }
          } else {
            for (int64_t s = 0; s < S; ++s) {
              const scalar_t cot = dybt[s];
              const scalar_t v = operand_rt(values.get<scalar_t>(r * S + s), operand_mode);
              gz += g * cot * v;
              dv[j * S + s] += g * z * cot;
              *dg += cot * z * v;
            }
          }
          if (online) {
            const int64_t br = b * C + r;
            ebias[br] = rho * ebias[br] + slope;
            erho[br] = rho * erho[br] +
                       rho * (static_cast<scalar_t>(1) - rho) * (op[q] - act);
            db[j] += gz * ebias[br];
            dr[j] += gz * erho[br];
            if (same_dt && operand_mode == 0) {
              const auto* kr = kp_fast + r * D;
              for (int64_t d = 0; d < D; ++d) {
                const int64_t k = br * D + d;
                ekey[k] = rho * ekey[k] + slope * xbt[d];
                dk[j * D + d] += gz * ekey[k];
                dxbt[d] += gz * slope * kr[d];
              }
            } else {
              for (int64_t d = 0; d < D; ++d) {
                const int64_t k = br * D + d;
                ekey[k] = rho * ekey[k] + slope * xbt[d];
                dk[j * D + d] += gz * ekey[k];
                dxbt[d] += gz * slope * operand_rt(keys.get<scalar_t>(r * D + d), operand_mode);
              }
            }
          } else {
            gz += dz[b * C + r];
            dz[b * C + r] = gz * rho;
            db[j] += gz * slope;
            dr[j] += gz * rho * (static_cast<scalar_t>(1) - rho) * (op[q] - act);
            const scalar_t gzs = gz * slope;
            if (same_dt && operand_mode == 0) {
              const auto* kr = kp_fast + r * D;
              for (int64_t d = 0; d < D; ++d) {
                dk[j * D + d] += gzs * xbt[d];
                dxbt[d] += gzs * kr[d];
              }
            } else {
              for (int64_t d = 0; d < D; ++d) {
                dk[j * D + d] += gzs * xbt[d];
                dxbt[d] += gzs * operand_rt(keys.get<scalar_t>(r * D + d), operand_mode);
              }
            }
          }
        }
      }
    }
  });
  return {gx, gk, gb, gr, gv, gg, gp};
}

// ---- Grouped (canonical bucketed) CPU BLAS + parallel kernels ---------------

std::vector<Tensor> grouped_forward(Tensor x, Tensor key, Tensor bias, Tensor logit,
                                    Tensor value, Tensor gain, Tensor features,
                                    Tensor indices, bool sparse, int64_t operand_mode,
                                    int64_t unit_width) {
  same_storage_contract(x, {features});
  check_cpu_floating_table(key);
  check_cpu_floating_table(bias);
  check_cpu_floating_table(logit);
  check_cpu_floating_table(value);
  check_cpu_floating_table(gain);
  check_indices(indices);
  TORCH_CHECK(x.dim() == 3 && key.dim() == 2 && value.dim() == 2 && gain.numel() == 1);
  const auto B = x.size(0), T = x.size(1), D = x.size(2), C = key.size(0), S = value.size(1);
  const auto A = sparse ? indices.size(2) * unit_width : C;
  TORCH_CHECK(key.size(1) == D && value.size(0) == C && features.sizes() == at::IntArrayRef({B, C}));
  TORCH_CHECK(bias.sizes() == at::IntArrayRef({C}) && logit.sizes() == bias.sizes());

  auto acts = at::empty({B, T, A}, x.options());
  auto old = at::empty_like(acts);
  auto states = at::empty_like(acts);
  if (B == 0 || T == 0) {
    return {at::zeros({B, T, S}, x.options()), acts, old, states};
  }
  auto out = at::empty({B, T, S}, x.options());
  const auto sched = build_bucket_schedule(indices, B, T, A, C, sparse, unit_width);
  const int64_t n_nonempty = static_cast<int64_t>(sched.nonempty.size());

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_grouped_forward_cpu", [&] {
    const auto* xp = x.data_ptr<scalar_t>();
    auto* zp = features.data_ptr<scalar_t>();
    auto* ap = acts.data_ptr<scalar_t>();
    auto* op = old.data_ptr<scalar_t>();
    auto* sp = states.data_ptr<scalar_t>();
    auto* yp = out.data_ptr<scalar_t>();
    const scalar_t g_scale = scalar_item_as<scalar_t>(gain);

    // 1. Per-bucket BLAS GEMM: pre = x_tile @ key_g^T, written into acts as scratch.
    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      auto x_tile = at::empty({kBucketTileM, D}, x.options());
      auto pre_tile = at::empty({kBucketTileM, A}, x.options());
      auto key_g = at::empty({A, D}, x.options());
      auto* xtp = x_tile.data_ptr<scalar_t>();
      auto* ptp = pre_tile.data_ptr<scalar_t>();
      auto* kgp = key_g.data_ptr<scalar_t>();

      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        const int64_t lo = sched.off[g], hi = sched.off[g + 1];
        load_table_slice<scalar_t>(key, g * A * D, A * D, operand_mode, kgp);
        auto key_gt = key_g.transpose(0, 1);

        for (int64_t p0 = lo; p0 < hi; p0 += kBucketTileM) {
          const int64_t nt = std::min<int64_t>(kBucketTileM, hi - p0);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            const auto* src = xp + m * D;
            auto* dst = xtp + i * D;
            if (operand_mode == 0) {
              std::copy(src, src + D, dst);
            } else {
              for (int64_t d = 0; d < D; ++d) dst[d] = operand_rt(src[d], operand_mode);
            }
          }
          auto pre_sub = pre_tile.narrow(0, 0, nt);
          at::mm_out(pre_sub, x_tile.narrow(0, 0, nt), key_gt);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            std::copy(ptp + i * A, ptp + (i + 1) * A, ap + m * A);
          }
        }
      }
    });

    // Preload bias (operand-quantized) and rho only for touched buckets.
    std::vector<scalar_t> bias_op(C, 0), rho_tbl(C, 0);
    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      std::vector<scalar_t> logit_tmp(A);
      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        load_table_slice<scalar_t>(bias, g * A, A, operand_mode, bias_op.data() + g * A);
        load_table_slice<scalar_t>(logit, g * A, A, 0, logit_tmp.data());
        for (int64_t a = 0; a < A; ++a) {
          rho_tbl[g * A + a] =
              static_cast<scalar_t>(1) / (static_cast<scalar_t>(1) + std::exp(-logit_tmp[a]));
        }
      }
    });

    // 2. Parallel retention scan over (b, a_tile): slots a in [0, A) partition
    //    rows by r % A == a, so (b, a_tile) tasks are 100% disjoint in features!
    constexpr int64_t BA = 32;
    const int64_t na = (A + BA - 1) / BA;
    at::parallel_for(0, B * na, 1, [&](int64_t task0, int64_t task1) {
      for (int64_t task = task0; task < task1; ++task) {
        const int64_t b = task / na;
        const int64_t a0 = (task % na) * BA;
        const int64_t a1 = std::min<int64_t>(a0 + BA, A);
        auto* zb = zp + b * C;
        for (int64_t t = 0; t < T; ++t) {
          const int64_t m = b * T + t;
          const int64_t g = sched.bucket[m];
          const int64_t r_base = g * A;
          const int64_t q_base = m * A;
          if (operand_mode == 0) {
            for (int64_t a = a0; a < a1; ++a) {
              const int64_t r = r_base + a;
              const int64_t q = q_base + a;
              const scalar_t act = std::tanh(ap[q] + bias_op[r]);
              const scalar_t rho = rho_tbl[r];
              const scalar_t prev = zb[r];
              const scalar_t next = rho * prev + (static_cast<scalar_t>(1) - rho) * act;
              ap[q] = act;
              op[q] = prev;
              sp[q] = next;
              zb[r] = next;
            }
          } else {
            for (int64_t a = a0; a < a1; ++a) {
              const int64_t r = r_base + a;
              const int64_t q = q_base + a;
              const scalar_t dot = operand_rt(ap[q] + bias_op[r], operand_mode);
              const scalar_t act = operand_rt(std::tanh(dot), operand_mode);
              const scalar_t rho = rho_tbl[r];
              const scalar_t prev = zb[r];
              const scalar_t next = rho * prev + (static_cast<scalar_t>(1) - rho) * act;
              ap[q] = act;
              op[q] = prev;
              sp[q] = next;
              zb[r] = next;
            }
          }
        }
      }
    });

    // 3. Per-bucket BLAS GEMM: out = gain * states_op @ value_g.
    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      auto s_tile = at::empty({kBucketTileM, A}, x.options());
      auto o_tile = at::empty({kBucketTileM, S}, x.options());
      auto val_g = at::empty({A, S}, x.options());
      auto* stp = s_tile.data_ptr<scalar_t>();
      auto* otp = o_tile.data_ptr<scalar_t>();
      auto* vgp = val_g.data_ptr<scalar_t>();

      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        const int64_t lo = sched.off[g], hi = sched.off[g + 1];
        load_table_slice<scalar_t>(value, g * A * S, A * S, operand_mode, vgp);

        for (int64_t p0 = lo; p0 < hi; p0 += kBucketTileM) {
          const int64_t nt = std::min<int64_t>(kBucketTileM, hi - p0);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            const auto* src = sp + m * A;
            auto* dst = stp + i * A;
            if (operand_mode == 0) {
              std::copy(src, src + A, dst);
            } else {
              for (int64_t a = 0; a < A; ++a) dst[a] = operand_rt(src[a], operand_mode);
            }
          }
          auto o_sub = o_tile.narrow(0, 0, nt);
          at::mm_out(o_sub, s_tile.narrow(0, 0, nt), val_g);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            auto* dst = yp + m * S;
            const auto* src = otp + i * S;
            for (int64_t s = 0; s < S; ++s) dst[s] = g_scale * src[s];
          }
        }
      }
    });
  });

  return {out, acts, old, states};
}

std::vector<Tensor> grouped_backward(Tensor x, Tensor key, Tensor logit, Tensor value, Tensor gain,
                                     Tensor indices, Tensor acts, Tensor old, Tensor states,
                                     Tensor gout, Tensor gfinal, bool sparse,
                                     int64_t operand_mode, int64_t unit_width) {
  same_storage_contract(x, {acts, old, states, gout, gfinal});
  check_cpu_floating_table(key);
  check_cpu_floating_table(logit);
  check_cpu_floating_table(value);
  check_cpu_floating_table(gain);
  check_indices(indices);
  const auto B = x.size(0), T = x.size(1), D = x.size(2), C = key.size(0), S = value.size(1),
             A = acts.size(2);
  auto gp = gfinal.clone();
  auto gk = at::zeros({C, D}, x.options());
  auto gb = at::zeros({C}, x.options());
  auto gr = at::zeros({C}, x.options());
  auto gv = at::zeros({C, S}, x.options());
  auto gg = at::zeros({}, x.options());
  if (B == 0 || T == 0) {
    return {at::zeros_like(x), gk, gb, gr, gv, gg, gp};
  }
  auto gx = at::empty_like(x);
  auto credit = at::empty({B, T, A}, x.options());
  const auto sched = build_bucket_schedule(indices, B, T, A, C, sparse, unit_width);
  const int64_t n_nonempty = static_cast<int64_t>(sched.nonempty.size());

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_grouped_backward_cpu", [&] {
    const auto* xp = x.data_ptr<scalar_t>();
    const auto* ap = acts.data_ptr<scalar_t>();
    const auto* op = old.data_ptr<scalar_t>();
    const auto* sp = states.data_ptr<scalar_t>();
    const auto* dyp = gout.data_ptr<scalar_t>();
    auto* dxp = gx.data_ptr<scalar_t>();
    auto* dzp = gp.data_ptr<scalar_t>();
    auto* crp = credit.data_ptr<scalar_t>();
    auto* gbp = gb.data_ptr<scalar_t>();
    auto* grp_ptr = gr.data_ptr<scalar_t>();
    const scalar_t g_scale = scalar_item_as<scalar_t>(gain);

    // 1. Per-bucket BLAS: u = gout_op @ value_g^T (into credit), gv_g = gain * states_op^T @ gout_op,
    //    and per-bucket gg partial sum (deterministic sum across nonempty buckets afterwards).
    std::vector<scalar_t> gg_partials(n_nonempty, 0);
    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      auto dy_tile = at::empty({kBucketTileM, S}, x.options());
      auto st_tile = at::empty({kBucketTileM, A}, x.options());
      auto u_tile = at::empty({kBucketTileM, A}, x.options());
      auto val_g = at::empty({A, S}, x.options());
      auto* dytp = dy_tile.data_ptr<scalar_t>();
      auto* sttp = st_tile.data_ptr<scalar_t>();
      auto* utp = u_tile.data_ptr<scalar_t>();
      auto* vgp = val_g.data_ptr<scalar_t>();

      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        const int64_t lo = sched.off[g], hi = sched.off[g + 1];
        load_table_slice<scalar_t>(value, g * A * S, A * S, operand_mode, vgp);
        auto val_gt = val_g.transpose(0, 1);
        auto gv_g = gv.narrow(0, g * A, A);
        scalar_t gg_acc = 0;

        for (int64_t p0 = lo; p0 < hi; p0 += kBucketTileM) {
          const int64_t nt = std::min<int64_t>(kBucketTileM, hi - p0);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            const auto* dy_src = dyp + m * S;
            const auto* st_src = sp + m * A;
            auto* dy_dst = dytp + i * S;
            auto* st_dst = sttp + i * A;
            if (operand_mode == 0) {
              std::copy(dy_src, dy_src + S, dy_dst);
              std::copy(st_src, st_src + A, st_dst);
            } else {
              for (int64_t s = 0; s < S; ++s) dy_dst[s] = operand_rt(dy_src[s], operand_mode);
              for (int64_t a = 0; a < A; ++a) st_dst[a] = operand_rt(st_src[a], operand_mode);
            }
          }
          auto dy_sub = dy_tile.narrow(0, 0, nt);
          auto st_sub = st_tile.narrow(0, 0, nt);
          auto u_sub = u_tile.narrow(0, 0, nt);
          at::mm_out(u_sub, dy_sub, val_gt);
          at::addmm_out(gv_g, gv_g, st_sub.transpose(0, 1), dy_sub,
                        /*beta=*/1, /*alpha=*/g_scale);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            auto* cr_dst = crp + m * A;
            const auto* u_src = utp + i * A;
            const auto* st_src = sttp + i * A;
            for (int64_t a = 0; a < A; ++a) {
              gg_acc += st_src[a] * u_src[a];
              cr_dst[a] = u_src[a];
            }
          }
        }
        gg_partials[bi] = gg_acc;
      }
    });
    scalar_t gg_total = 0;
    for (int64_t bi = 0; bi < n_nonempty; ++bi) gg_total += gg_partials[bi];
    *gg.data_ptr<scalar_t>() = gg_total;

    std::vector<scalar_t> rho_tbl(C, 0);
    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      std::vector<scalar_t> logit_tmp(A);
      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        load_table_slice<scalar_t>(logit, g * A, A, 0, logit_tmp.data());
        for (int64_t a = 0; a < A; ++a) {
          rho_tbl[g * A + a] =
              static_cast<scalar_t>(1) / (static_cast<scalar_t>(1) + std::exp(-logit_tmp[a]));
        }
      }
    });

    // 2. Reverse scan parallelized over a_tile (disjoint congruence classes r % A == a,
    //    so gb[r] and gr[r] accumulate in deterministic (b, ti) order with zero races
    //    and NO extra [B, T, A] dre buffer!).
    constexpr int64_t BA = 32;
    const int64_t na = (A + BA - 1) / BA;
    at::parallel_for(0, na, 1, [&](int64_t at0, int64_t at1) {
      for (int64_t at_idx = at0; at_idx < at1; ++at_idx) {
        const int64_t a0 = at_idx * BA;
        const int64_t a1 = std::min<int64_t>(a0 + BA, A);
        for (int64_t b = 0; b < B; ++b) {
          auto* dzb = dzp + b * C;
          for (int64_t ti = 0; ti < T; ++ti) {
            const int64_t t = T - 1 - ti;
            const int64_t m = b * T + t;
            const int64_t r_base = sched.bucket[m] * A;
            const int64_t q_base = m * A;
            for (int64_t a = a0; a < a1; ++a) {
              const int64_t r = r_base + a;
              const int64_t q = q_base + a;
              const scalar_t rho = rho_tbl[r];
              const scalar_t act = ap[q];
              const scalar_t prev = op[q];
              const scalar_t gz = g_scale * crp[q] + dzb[r];
              dzb[r] = gz * rho;
              const scalar_t cr_val =
                  gz * ((static_cast<scalar_t>(1) - rho) * (static_cast<scalar_t>(1) - act * act));
              crp[q] = cr_val;
              gbp[r] += cr_val;
              grp_ptr[r] += gz * rho * (static_cast<scalar_t>(1) - rho) * (prev - act);
            }
          }
        }
      }
    });

    // 3. Per-bucket BLAS: gk_g = credit_g^T @ x_op_g and gx_g = credit_g @ key_g.
    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      auto cr_tile = at::empty({kBucketTileM, A}, x.options());
      auto x_tile = at::empty({kBucketTileM, D}, x.options());
      auto gx_tile = at::empty({kBucketTileM, D}, x.options());
      auto key_g = at::empty({A, D}, x.options());
      auto* crtp = cr_tile.data_ptr<scalar_t>();
      auto* xtp = x_tile.data_ptr<scalar_t>();
      auto* gxtp = gx_tile.data_ptr<scalar_t>();
      auto* kgp = key_g.data_ptr<scalar_t>();

      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        const int64_t lo = sched.off[g], hi = sched.off[g + 1];
        load_table_slice<scalar_t>(key, g * A * D, A * D, operand_mode, kgp);
        auto gk_g = gk.narrow(0, g * A, A);

        for (int64_t p0 = lo; p0 < hi; p0 += kBucketTileM) {
          const int64_t nt = std::min<int64_t>(kBucketTileM, hi - p0);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            std::copy(crp + m * A, crp + (m + 1) * A, crtp + i * A);
            const auto* x_src = xp + m * D;
            auto* x_dst = xtp + i * D;
            if (operand_mode == 0) {
              std::copy(x_src, x_src + D, x_dst);
            } else {
              for (int64_t d = 0; d < D; ++d) x_dst[d] = operand_rt(x_src[d], operand_mode);
            }
          }
          auto cr_sub = cr_tile.narrow(0, 0, nt);
          auto x_sub = x_tile.narrow(0, 0, nt);
          auto gx_sub = gx_tile.narrow(0, 0, nt);
          at::addmm_out(gk_g, gk_g, cr_sub.transpose(0, 1), x_sub, /*beta=*/1, /*alpha=*/1);
          at::mm_out(gx_sub, cr_sub, key_g);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            std::copy(gxtp + i * D, gxtp + (i + 1) * D, dxp + m * D);
          }
        }
      }
    });
  });

  return {gx, gk, gb, gr, gv, gg, gp};
}

std::vector<Tensor> grouped_online_backward(
    Tensor x, Tensor key, Tensor logit, Tensor value, Tensor gain,
    Tensor indices, Tensor acts, Tensor old, Tensor states, Tensor gout,
    Tensor ek, Tensor eb, Tensor er, bool sparse, int64_t operand_mode,
    int64_t unit_width, Tensor unique_bases, bool compact) {
  same_storage_contract(x, {acts, old, states, gout, ek, eb, er});
  check_cpu_floating_table(key);
  check_cpu_floating_table(logit);
  check_cpu_floating_table(value);
  check_cpu_floating_table(gain);
  check_indices(indices);
  if (compact) check_indices(unique_bases);
  const auto B = x.size(0), T = x.size(1), D = x.size(2), C = key.size(0), S = value.size(1),
             A = acts.size(2);
  const int64_t out_rows = compact ? unique_bases.size(0) * A : C;
  auto gk = at::zeros({out_rows, D}, x.options());
  auto gb = at::zeros({out_rows}, x.options());
  auto gr = at::zeros({out_rows}, x.options());
  auto gv = at::zeros({out_rows, S}, x.options());
  auto gg = at::zeros({}, x.options());
  if (B == 0 || T == 0) {
    return {at::zeros_like(x), gk, gb, gr, gv, gg};
  }
  auto gx = at::empty_like(x);
  // Stable sort by bucket places (b=0, t=0..T-1), (b=1, t=0..T-1), ... contiguously
  // within every bucket g! We therefore get per-(g, b) token segments directly from
  // sched.perm without a second sort and without [B, C] scratch tensors.
  const auto sched = build_bucket_schedule(indices, B, T, A, C, sparse, unit_width);
  const int64_t n_nonempty = static_cast<int64_t>(sched.nonempty.size());

  std::vector<int64_t> bucket_out_row(sched.G, -1);
  if (compact) {
    const int64_t A_unit = A / unit_width;
    const auto* ubp = unique_bases.data_ptr<int64_t>();
    for (int64_t u = 0; u < unique_bases.size(0); ++u) {
      const int64_t g = ubp[u] / A_unit;
      TORCH_CHECK(g >= 0 && g < sched.G, "Compact unique_bases out of range");
      bucket_out_row[g] = u * A;
    }
  } else {
    for (int64_t g = 0; g < sched.G; ++g) bucket_out_row[g] = g * A;
  }

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_grouped_online_backward_cpu", [&] {
    const auto* xp = x.data_ptr<scalar_t>();
    const auto* ap = acts.data_ptr<scalar_t>();
    const auto* op = old.data_ptr<scalar_t>();
    const auto* sp = states.data_ptr<scalar_t>();
    const auto* dyp = gout.data_ptr<scalar_t>();
    auto* dxp = gx.data_ptr<scalar_t>();
    auto* ekp = ek.data_ptr<scalar_t>();
    auto* ebp = eb.data_ptr<scalar_t>();
    auto* erp = er.data_ptr<scalar_t>();
    auto* gbp = gb.data_ptr<scalar_t>();
    auto* grp_ptr = gr.data_ptr<scalar_t>();
    const scalar_t g_scale = scalar_item_as<scalar_t>(gain);

    std::vector<scalar_t> gg_partials(n_nonempty, 0);

    // Every bucket g owns disjoint rows in gk/gb/gr/gv AND disjoint [b, g*A:(g+1)*A]
    // slices in ek/eb/er AND disjoint token indices perm[lo..hi) in gx!
    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      auto val_g = at::empty({A, S}, x.options());
      auto key_g = at::empty({A, D}, x.options());
      auto* vgp = val_g.data_ptr<scalar_t>();
      auto* kgp = key_g.data_ptr<scalar_t>();
      std::vector<scalar_t> logit_tmp(A), rho_g(A);
      std::vector<scalar_t> q_acc(A), m_acc(A), sb_acc(A), sr_acc(A);

      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        const int64_t out_r0 = bucket_out_row[g];
        TORCH_CHECK(out_r0 >= 0, "Routed bucket missing from compact row map");
        const int64_t lo = sched.off[g], hi = sched.off[g + 1];
        const int64_t n_g = hi - lo;

        load_table_slice<scalar_t>(value, g * A * S, A * S, operand_mode, vgp);
        load_table_slice<scalar_t>(key, g * A * D, A * D, operand_mode, kgp);
        load_table_slice<scalar_t>(logit, g * A, A, 0, logit_tmp.data());
        for (int64_t a = 0; a < A; ++a) {
          rho_g[a] =
              static_cast<scalar_t>(1) / (static_cast<scalar_t>(1) + std::exp(-logit_tmp[a]));
        }

        auto gv_g = gv.narrow(0, out_r0, A);
        auto gk_g = gk.narrow(0, out_r0, A);
        auto val_gt = val_g.transpose(0, 1);

        // Allocate per-bucket event buffers [n_g, A] only for this bucket's tokens.
        auto u_bkt = at::empty({n_g, A}, x.options());
        auto w_bkt = at::empty({n_g, A}, x.options());
        auto ci_bkt = at::empty({n_g, A}, x.options());
        auto es_bkt = at::empty({n_g, A}, x.options());
        auto* ubp = u_bkt.data_ptr<scalar_t>();
        auto* wbp = w_bkt.data_ptr<scalar_t>();
        auto* cibp = ci_bkt.data_ptr<scalar_t>();
        auto* esbp = es_bkt.data_ptr<scalar_t>();

        // Tile gout/states for u_bkt and gv_g.
        auto dy_tile = at::empty({std::min<int64_t>(n_g, kBucketTileM), S}, x.options());
        auto st_tile = at::empty({std::min<int64_t>(n_g, kBucketTileM), A}, x.options());
        auto* dytp = dy_tile.data_ptr<scalar_t>();
        auto* sttp = st_tile.data_ptr<scalar_t>();
        scalar_t gg_acc = 0;

        for (int64_t rel0 = 0; rel0 < n_g; rel0 += kBucketTileM) {
          const int64_t nt = std::min<int64_t>(kBucketTileM, n_g - rel0);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[lo + rel0 + i];
            const auto* dy_src = dyp + m * S;
            const auto* st_src = sp + m * A;
            auto* dy_dst = dytp + i * S;
            auto* st_dst = sttp + i * A;
            if (operand_mode == 0) {
              std::copy(dy_src, dy_src + S, dy_dst);
              std::copy(st_src, st_src + A, st_dst);
            } else {
              for (int64_t s = 0; s < S; ++s) dy_dst[s] = operand_rt(dy_src[s], operand_mode);
              for (int64_t a = 0; a < A; ++a) st_dst[a] = operand_rt(st_src[a], operand_mode);
            }
          }
          auto dy_sub = dy_tile.narrow(0, 0, nt);
          auto st_sub = st_tile.narrow(0, 0, nt);
          auto u_sub = u_bkt.narrow(0, rel0, nt);
          at::mm_out(u_sub, dy_sub, val_gt);
          at::addmm_out(gv_g, gv_g, st_sub.transpose(0, 1), dy_sub, /*beta=*/1, /*alpha=*/g_scale);
          const auto* u_ptr = u_sub.data_ptr<scalar_t>();
          for (int64_t i = 0; i < nt * A; ++i) gg_acc += sttp[i] * u_ptr[i];
        }
        gg_partials[bi] = gg_acc;

        // Walk contiguous per-sequence runs [seg_lo, seg_hi) inside perm[lo..hi).
        scalar_t gb_local_sum = 0;
        (void)gb_local_sum;
        auto x_seg_buf = at::empty({std::min<int64_t>(n_g, kBucketTileM), D}, x.options());
        auto gx_tile = at::empty({std::min<int64_t>(n_g, kBucketTileM), D}, x.options());
        auto* xsp = x_seg_buf.data_ptr<scalar_t>();
        auto* gxtp = gx_tile.data_ptr<scalar_t>();

        int64_t pos = 0;
        while (pos < n_g) {
          const int64_t b = sched.perm[lo + pos] / T;
          int64_t seg_end = pos + 1;
          while (seg_end < n_g && (sched.perm[lo + seg_end] / T) == b) ++seg_end;

          std::fill(q_acc.begin(), q_acc.end(), static_cast<scalar_t>(0));
          std::fill(m_acc.begin(), m_acc.end(), static_cast<scalar_t>(1));
          std::fill(sb_acc.begin(), sb_acc.end(), static_cast<scalar_t>(0));
          std::fill(sr_acc.begin(), sr_acc.end(), static_cast<scalar_t>(0));

          for (int64_t idx = seg_end - 1; idx >= pos; --idx) {
            const int64_t m = sched.perm[lo + idx];
            const int64_t q_base = m * A;
            const auto* u_row = ubp + idx * A;
            auto* w_row = wbp + idx * A;
            auto* ci_row = cibp + idx * A;
            auto* es_row = esbp + idx * A;
            for (int64_t a = 0; a < A; ++a) {
              const scalar_t rho = rho_g[a];
              const scalar_t act = ap[q_base + a];
              const scalar_t prev = op[q_base + a];
              const scalar_t slope =
                  (static_cast<scalar_t>(1) - rho) * (static_cast<scalar_t>(1) - act * act);
              const scalar_t h = rho * (static_cast<scalar_t>(1) - rho) * (prev - act);
              const scalar_t gz = g_scale * u_row[a];
              const scalar_t total = gz + q_acc[a];
              q_acc[a] = total * rho;
              w_row[a] = total * slope;
              ci_row[a] = gz * slope;
              gbp[out_r0 + a] += total * slope;
              grp_ptr[out_r0 + a] += total * h;
              const scalar_t mv = m_acc[a];
              es_row[a] = mv * slope;
              sb_acc[a] += mv * slope;
              sr_acc[a] += mv * h;
              m_acc[a] = mv * rho;
            }
          }

          // Incoming carried trace contribution to gk, gb, gr BEFORE advancing ek, eb, er.
          const int64_t br_base = b * C + g * A;
          auto* gk_gp = gk_g.data_ptr<scalar_t>();
          for (int64_t a = 0; a < A; ++a) {
            const scalar_t qa = q_acc[a];
            gbp[out_r0 + a] += qa * ebp[br_base + a];
            grp_ptr[out_r0 + a] += qa * erp[br_base + a];
            auto* ek_row = ekp + (br_base + a) * D;
            auto* gk_row = gk_gp + a * D;
            const scalar_t ma = m_acc[a];
            for (int64_t d = 0; d < D; ++d) {
              gk_row[d] += qa * ek_row[d];
              ek_row[d] *= ma;
            }
            ebp[br_base + a] = ma * ebp[br_base + a] + sb_acc[a];
            erp[br_base + a] = ma * erp[br_base + a] + sr_acc[a];
          }

          // Advance ek[b, g*A:(g+1)*A] += es_seg^T @ x_seg, accumulate gk_g += w_seg^T @ x_seg,
          // and compute gx_seg = ci_seg @ key_g via tiled BLAS.
          auto ek_bg = ek.select(0, b).narrow(0, g * A, A);
          for (int64_t s0 = pos; s0 < seg_end; s0 += kBucketTileM) {
            const int64_t nt = std::min<int64_t>(kBucketTileM, seg_end - s0);
            for (int64_t i = 0; i < nt; ++i) {
              const int64_t m = sched.perm[lo + s0 + i];
              const auto* x_src = xp + m * D;
              auto* x_dst = xsp + i * D;
              if (operand_mode == 0) {
                std::copy(x_src, x_src + D, x_dst);
              } else {
                for (int64_t d = 0; d < D; ++d) x_dst[d] = operand_rt(x_src[d], operand_mode);
              }
            }
            auto x_sub = x_seg_buf.narrow(0, 0, nt);
            auto w_sub = w_bkt.narrow(0, s0, nt);
            auto es_sub = es_bkt.narrow(0, s0, nt);
            auto ci_sub = ci_bkt.narrow(0, s0, nt);
            auto gx_sub = gx_tile.narrow(0, 0, nt);
            at::addmm_out(gk_g, gk_g, w_sub.transpose(0, 1), x_sub, /*beta=*/1, /*alpha=*/1);
            at::addmm_out(ek_bg, ek_bg, es_sub.transpose(0, 1), x_sub, /*beta=*/1, /*alpha=*/1);
            at::mm_out(gx_sub, ci_sub, key_g);
            for (int64_t i = 0; i < nt; ++i) {
              const int64_t m = sched.perm[lo + s0 + i];
              std::copy(gxtp + i * D, gxtp + (i + 1) * D, dxp + m * D);
            }
          }
          pos = seg_end;
        }
      }
    });

    scalar_t gg_total = 0;
    for (int64_t bi = 0; bi < n_nonempty; ++bi) gg_total += gg_partials[bi];
    *gg.data_ptr<scalar_t>() = gg_total;
  });

  return {gx, gk, gb, gr, gv, gg};
}

// ---- Gated Capacity (SwiGLU / bounded_gate) ---------------------------------

std::vector<Tensor> gated_forward(Tensor x, Tensor key, Tensor gate, Tensor bias, Tensor logit,
                                  Tensor value, Tensor gain, Tensor features,
                                  Tensor indices, bool sparse, int64_t operand_mode,
                                  int64_t act_mode) {
  same_storage_contract(x, {features});
  check_indices(indices);
  if (!sparse) {
    same_storage_contract(x, {key, gate, bias, logit, value, gain});
  } else {
    check_cpu_floating_table(key);
    check_cpu_floating_table(gate);
    check_cpu_floating_table(bias);
    check_cpu_floating_table(logit);
    check_cpu_floating_table(value);
    check_cpu_floating_table(gain);
  }
  TORCH_CHECK(x.dim() == 3 && key.dim() == 2 && gate.dim() == 2 && value.dim() == 2 &&
              gain.numel() == 1);
  const auto B = x.size(0), T = x.size(1), D = x.size(2), C = key.size(0), S = value.size(1);
  TORCH_CHECK(key.size(1) == D && gate.sizes() == key.sizes() &&
              bias.sizes() == at::IntArrayRef({C}) && logit.sizes() == bias.sizes());
  TORCH_CHECK(value.size(0) == C && features.sizes() == at::IntArrayRef({B, C}));
  TORCH_CHECK(!sparse || (indices.dim() == 3 && indices.size(0) == B && indices.size(1) == T));
  const auto A = sparse ? indices.size(2) : C;

  if (!sparse) {
    if (B == 0 || T == 0) {
      auto empty_a = at::empty({B, T, C}, x.options());
      return {at::zeros({B, T, S}, x.options()), empty_a, at::empty_like(empty_a),
              at::empty_like(empty_a), at::empty_like(empty_a), at::empty_like(empty_a)};
    }
    auto us = operands_tensor(
        at::matmul(x.reshape({B * T, D}), operands_tensor(key, operand_mode).transpose(0, 1)) +
            operands_tensor(bias, operand_mode),
        operand_mode).reshape({B, T, C});
    auto gs = operands_tensor(
        at::matmul(x.reshape({B * T, D}), operands_tensor(gate, operand_mode).transpose(0, 1)),
        operand_mode).reshape({B, T, C});
    auto acts = at::empty_like(us);
    auto old = at::empty_like(us);
    auto states = at::empty_like(us);
    auto rho = at::sigmoid(logit);
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_gated_dense_recurrence", [&] {
      const auto* up = us.data_ptr<scalar_t>();
      const auto* gp = gs.data_ptr<scalar_t>();
      auto* ap = acts.data_ptr<scalar_t>();
      const auto* rp = rho.data_ptr<scalar_t>();
      auto* zp = features.data_ptr<scalar_t>();
      auto* op = old.data_ptr<scalar_t>();
      auto* sp = states.data_ptr<scalar_t>();
      constexpr int64_t BC = 64;
      const int64_t nc = (C + BC - 1) / BC;
      at::parallel_for(0, B * nc, 1, [&](int64_t idx0, int64_t idx1) {
        for (int64_t idx = idx0; idx < idx1; ++idx) {
          const int64_t b = idx / nc;
          const int64_t c0 = (idx % nc) * BC;
          const int64_t c1 = std::min<int64_t>(c0 + BC, C);
          auto* zb = zp + b * C;
          for (int64_t t = 0; t < T; ++t) {
            const int64_t base = (b * T + t) * C;
            for (int64_t c = c0; c < c1; ++c) {
              scalar_t a, du, dg;
              gated_act_and_deriv(up[base + c], gp[base + c], act_mode, a, du, dg);
              a = operand_rt(a, operand_mode);
              const scalar_t prev = zb[c];
              const scalar_t r = rp[c];
              const scalar_t next = r * prev + (static_cast<scalar_t>(1) - r) * a;
              ap[base + c] = a;
              op[base + c] = prev;
              sp[base + c] = next;
              zb[c] = next;
            }
          }
        }
      });
    });
    auto out = (at::matmul(operands_tensor(states.reshape({B * T, C}), operand_mode),
                           operands_tensor(value, operand_mode)) *
                gain)
                   .reshape({B, T, S});
    return {out, us, gs, acts, old, states};
  }

  auto out = at::zeros({B, T, S}, x.options());
  auto us = at::empty({B, T, A}, x.options());
  auto gs = at::empty_like(us);
  auto acts = at::empty_like(us);
  auto old = at::empty_like(us);
  auto states = at::empty_like(us);
  if (B == 0 || T == 0) return {out, us, gs, acts, old, states};

  const auto* ip = indices.data_ptr<int64_t>();
  for (int64_t q = 0; q < B * T * A; ++q) {
    TORCH_CHECK(ip[q] >= 0 && ip[q] < C, "Capacity row index out of range");
  }

  RowTable keys(key), gates(gate), biases(bias), logits(logit), values(value);
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_gated_forward", [&] {
    const auto* xp = x.data_ptr<scalar_t>();
    auto* zp = features.data_ptr<scalar_t>();
    auto* yp = out.data_ptr<scalar_t>();
    auto* up = us.data_ptr<scalar_t>();
    auto* gp = gs.data_ptr<scalar_t>();
    auto* ap = acts.data_ptr<scalar_t>();
    auto* op = old.data_ptr<scalar_t>();
    auto* sp = states.data_ptr<scalar_t>();
    const scalar_t g_scale = scalar_item_as<scalar_t>(gain);
    const bool same_dt = (key.scalar_type() == x.scalar_type() &&
                          gate.scalar_type() == x.scalar_type() &&
                          bias.scalar_type() == x.scalar_type() &&
                          logit.scalar_type() == x.scalar_type() &&
                          value.scalar_type() == x.scalar_type());
    const scalar_t* kp_fast = same_dt ? key.data_ptr<scalar_t>() : nullptr;
    const scalar_t* gtp_fast = same_dt ? gate.data_ptr<scalar_t>() : nullptr;
    const scalar_t* bp_fast = same_dt ? bias.data_ptr<scalar_t>() : nullptr;
    const scalar_t* lp_fast = same_dt ? logit.data_ptr<scalar_t>() : nullptr;
    const scalar_t* vp_fast = same_dt ? value.data_ptr<scalar_t>() : nullptr;

    at::parallel_for(0, B, 1, [&](int64_t b0, int64_t b1) {
      for (int64_t b = b0; b < b1; ++b) {
        for (int64_t t = 0; t < T; ++t) {
          const auto* xbt = xp + (b * T + t) * D;
          auto* ybt = yp + (b * T + t) * S;
          for (int64_t a_i = 0; a_i < A; ++a_i) {
            const int64_t q = (b * T + t) * A + a_i;
            const int64_t r = ip[q];
            scalar_t dot_u, dot_g = 0;
            if (same_dt && operand_mode == 0) {
              dot_u = bp_fast[r];
              const auto* kr = kp_fast + r * D;
              const auto* gr_row = gtp_fast + r * D;
              for (int64_t d = 0; d < D; ++d) {
                const scalar_t xv = xbt[d];
                dot_u += xv * kr[d];
                dot_g += xv * gr_row[d];
              }
              scalar_t act, du, dg;
              gated_act_and_deriv(dot_u, dot_g, act_mode, act, du, dg);
              const scalar_t rho =
                  static_cast<scalar_t>(1) / (static_cast<scalar_t>(1) + std::exp(-lp_fast[r]));
              const scalar_t prev = zp[b * C + r];
              const scalar_t next = rho * prev + (static_cast<scalar_t>(1) - rho) * act;
              up[q] = dot_u;
              gp[q] = dot_g;
              ap[q] = act;
              op[q] = prev;
              sp[q] = next;
              zp[b * C + r] = next;
              const auto* vr = vp_fast + r * S;
              const scalar_t gz_s = g_scale * next;
              for (int64_t s = 0; s < S; ++s) ybt[s] += gz_s * vr[s];
            } else {
              dot_u = operand_rt(biases.get<scalar_t>(r), operand_mode);
              for (int64_t d = 0; d < D; ++d) {
                const scalar_t xv = xbt[d];
                dot_u += xv * operand_rt(keys.get<scalar_t>(r * D + d), operand_mode);
                dot_g += xv * operand_rt(gates.get<scalar_t>(r * D + d), operand_mode);
              }
              dot_u = operand_rt(dot_u, operand_mode);
              dot_g = operand_rt(dot_g, operand_mode);
              scalar_t act, du, dg;
              gated_act_and_deriv(dot_u, dot_g, act_mode, act, du, dg);
              act = operand_rt(act, operand_mode);
              const scalar_t rho = static_cast<scalar_t>(1) /
                                   (static_cast<scalar_t>(1) + std::exp(-logits.get<scalar_t>(r)));
              const scalar_t prev = zp[b * C + r];
              const scalar_t next = rho * prev + (static_cast<scalar_t>(1) - rho) * act;
              up[q] = dot_u;
              gp[q] = dot_g;
              ap[q] = act;
              op[q] = prev;
              sp[q] = next;
              zp[b * C + r] = next;
              const scalar_t next_op = operand_rt(next, operand_mode);
              for (int64_t s = 0; s < S; ++s) {
                ybt[s] += g_scale * next_op *
                          operand_rt(values.get<scalar_t>(r * S + s), operand_mode);
              }
            }
          }
        }
      }
    });
  });
  return {out, us, gs, acts, old, states};
}

std::vector<Tensor> gated_backward(Tensor x, Tensor key, Tensor gate, Tensor logit, Tensor value,
    Tensor gain, Tensor indices, Tensor local, int64_t rows, Tensor us, Tensor gs, Tensor acts,
    Tensor old, Tensor states, Tensor gout, Tensor gfinal, Tensor ek, Tensor eg, Tensor eb, Tensor er,
    bool sparse, bool online, int64_t operand_mode, int64_t act_mode) {
  same_storage_contract(x, {us, gs, acts, old, states, gout, gfinal, ek, eg, eb, er});
  if (!sparse) {
    same_storage_contract(x, {key, gate, logit, value, gain});
  } else {
    check_cpu_floating_table(key);
    check_cpu_floating_table(gate);
    check_cpu_floating_table(logit);
    check_cpu_floating_table(value);
    check_cpu_floating_table(gain);
  }
  check_indices(indices);
  check_indices(local);
  TORCH_CHECK(x.dim() == 3 && key.dim() == 2 && gate.dim() == 2 && value.dim() == 2 &&
              acts.dim() == 3 && gain.numel() == 1 && rows >= 0);
  const auto B = x.size(0), T = x.size(1), D = x.size(2), C = key.size(0), S = value.size(1),
             A = acts.size(2);
  TORCH_CHECK(key.size(1) == D && gate.sizes() == key.sizes() && value.size(0) == C &&
              logit.sizes() == at::IntArrayRef({C}));
  TORCH_CHECK(acts.size(0) == B && acts.size(1) == T && us.sizes() == acts.sizes() &&
              gs.sizes() == acts.sizes() && old.sizes() == acts.sizes() &&
              states.sizes() == acts.sizes());
  TORCH_CHECK(gout.sizes() == at::IntArrayRef({B, T, S}));
  TORCH_CHECK(!sparse || (indices.sizes() == acts.sizes() && local.sizes() == indices.sizes()));
  TORCH_CHECK(sparse || A == C);
  if (online) {
    TORCH_CHECK(ek.sizes() == at::IntArrayRef({B, C, D}) && eg.sizes() == ek.sizes() &&
                eb.sizes() == at::IntArrayRef({B, C}) && er.sizes() == eb.sizes());
  } else {
    TORCH_CHECK(gfinal.sizes() == at::IntArrayRef({B, C}));
  }

  if (!sparse) {
    auto rho = at::sigmoid(logit);
    auto direct = at::matmul(gout.reshape({B * T, S}),
                             operands_tensor(value, operand_mode).transpose(0, 1))
                      .reshape({B, T, C});
    auto used_states = operands_tensor(states, operand_mode);
    auto gv = at::matmul(used_states.reshape({B * T, C}).transpose(0, 1),
                         gout.reshape({B * T, S})) *
              gain;
    auto gg = (direct * used_states).sum();
    auto adjoint = online ? at::zeros({B, C}, x.options()) : gfinal.clone();
    auto da_k = at::empty_like(acts), da_g = at::empty_like(acts);
    auto gr = at::zeros({C}, x.options());
    auto in_da_k = online ? at::empty_like(acts) : da_k;
    auto in_da_g = online ? at::empty_like(acts) : da_g;
    auto ew_k = online ? at::empty_like(acts) : at::empty({0}, x.options());
    auto ew_g = online ? at::empty_like(acts) : at::empty({0}, x.options());
    auto rw = online ? at::zeros({B, C}, x.options()) : at::empty({0}, x.options());
    auto decay = at::ones({C}, x.options());

    if (B > 0 && T > 0) {
      AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_gated_dense_reverse", [&] {
        const auto* rp = rho.data_ptr<scalar_t>();
        const auto* dp = direct.data_ptr<scalar_t>();
        const auto* up = us.data_ptr<scalar_t>();
        const auto* g_pre = gs.data_ptr<scalar_t>();
        const auto* ap = acts.data_ptr<scalar_t>();
        const auto* op = old.data_ptr<scalar_t>();
        auto* dz = adjoint.data_ptr<scalar_t>();
        auto* dakp = da_k.data_ptr<scalar_t>();
        auto* dagp = da_g.data_ptr<scalar_t>();
        auto* idakp = in_da_k.data_ptr<scalar_t>();
        auto* idagp = in_da_g.data_ptr<scalar_t>();
        auto* grp = gr.data_ptr<scalar_t>();
        auto* wkp = ew_k.data_ptr<scalar_t>();
        auto* wgp = ew_g.data_ptr<scalar_t>();
        auto* rwp = rw.data_ptr<scalar_t>();
        auto* cp = decay.data_ptr<scalar_t>();
        const scalar_t g_scale = gain.item<scalar_t>();

        constexpr int64_t BC = 32;
        const int64_t nc = (C + BC - 1) / BC;
        at::parallel_for(0, nc, 1, [&](int64_t tile0, int64_t tile1) {
          scalar_t power_buf[BC];
          scalar_t dz_buf[BC];
          scalar_t gr_buf[BC];
          scalar_t rw_buf[BC];
          for (int64_t tile = tile0; tile < tile1; ++tile) {
            const int64_t c0 = tile * BC;
            const int64_t c1 = std::min<int64_t>(c0 + BC, C);
            const int64_t width = c1 - c0;
            for (int64_t k = 0; k < width; ++k) gr_buf[k] = 0;

            for (int64_t b = 0; b < B; ++b) {
              for (int64_t k = 0; k < width; ++k) {
                power_buf[k] = static_cast<scalar_t>(1);
                dz_buf[k] = dz[b * C + c0 + k];
                if (online) rw_buf[k] = rwp[b * C + c0 + k];
              }
              for (int64_t ti = 0; ti < T; ++ti) {
                const int64_t t = T - 1 - ti;
                const int64_t base = (b * T + t) * C + c0;
                for (int64_t k = 0; k < width; ++k) {
                  const scalar_t r = rp[c0 + k];
                  scalar_t a_val, du, dg;
                  gated_act_and_deriv(up[base + k], g_pre[base + k], act_mode, a_val, du, dg);
                  const scalar_t sk = (static_cast<scalar_t>(1) - r) * du;
                  const scalar_t sg = (static_cast<scalar_t>(1) - r) * dg;
                  const scalar_t slope_rho =
                      r * (static_cast<scalar_t>(1) - r) * (op[base + k] - ap[base + k]);
                  const scalar_t direct_grad = g_scale * dp[base + k];
                  const scalar_t full_grad = direct_grad + dz_buf[k];
                  dakp[base + k] = full_grad * sk;
                  dagp[base + k] = full_grad * sg;
                  gr_buf[k] += full_grad * slope_rho;
                  dz_buf[k] = full_grad * r;
                  if (online) {
                    idakp[base + k] = direct_grad * sk;
                    idagp[base + k] = direct_grad * sg;
                    wkp[base + k] = power_buf[k] * sk;
                    wgp[base + k] = power_buf[k] * sg;
                    rw_buf[k] += power_buf[k] * slope_rho;
                    power_buf[k] *= r;
                  }
                }
              }
              for (int64_t k = 0; k < width; ++k) {
                dz[b * C + c0 + k] = dz_buf[k];
                if (online) {
                  rwp[b * C + c0 + k] = rw_buf[k];
                  cp[c0 + k] = power_buf[k];
                }
              }
            }
            for (int64_t k = 0; k < width; ++k) grp[c0 + k] = gr_buf[k];
          }
        });
      });
    }

    auto gk = at::matmul(da_k.reshape({B * T, C}).transpose(0, 1), x.reshape({B * T, D}));
    auto ggate = at::matmul(da_g.reshape({B * T, C}).transpose(0, 1), x.reshape({B * T, D}));
    auto gb = da_k.sum(at::IntArrayRef({0, 1}));
    auto gx = (at::matmul(in_da_k.reshape({B * T, C}), operands_tensor(key, operand_mode)) +
               at::matmul(in_da_g.reshape({B * T, C}), operands_tensor(gate, operand_mode)))
                  .reshape({B, T, D});
    if (online) {
      gk += (adjoint.unsqueeze(-1) * ek).sum(0);
      ggate += (adjoint.unsqueeze(-1) * eg).sum(0);
      gb += (adjoint * eb).sum(0);
      gr += (adjoint * er).sum(0);
      ek.mul_(decay.reshape({1, C, 1})).add_(at::bmm(ew_k.transpose(1, 2), x));
      eg.mul_(decay.reshape({1, C, 1})).add_(at::bmm(ew_g.transpose(1, 2), x));
      eb.mul_(decay).add_(ew_k.sum(1));
      er.mul_(decay).add_(rw);
      return {gx, gk, ggate, gb, gr, gv, gg, at::empty({0}, x.options())};
    }
    return {gx, gk, ggate, gb, gr, gv, gg, adjoint};
  }

  auto gx = at::zeros_like(x), gk = at::zeros({rows, D}, x.options()),
       ggate = at::zeros({rows, D}, x.options());
  auto gb = at::zeros({rows}, x.options()), gr = at::zeros_like(gb);
  auto gv = at::zeros({rows, S}, x.options()), gg = at::zeros({}, x.options());
  auto gp = online ? at::empty({0}, x.options()) : gfinal.clone();
  if (B == 0 || T == 0) return {gx, gk, ggate, gb, gr, gv, gg, gp};

  const auto* ip = indices.data_ptr<int64_t>();
  const auto* lp = local.data_ptr<int64_t>();
  for (int64_t q = 0; q < B * T * A; ++q) {
    TORCH_CHECK(ip[q] >= 0 && ip[q] < C && lp[q] >= 0 && lp[q] < rows,
                "Capacity row index out of range");
  }

  RowTable keys(key), gates(gate), logits(logit), values(value);
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_gated_backward", [&] {
    const auto* xp = x.data_ptr<scalar_t>();
    const auto* up = us.data_ptr<scalar_t>();
    const auto* g_pre = gs.data_ptr<scalar_t>();
    const auto* ap = acts.data_ptr<scalar_t>();
    const auto* op = old.data_ptr<scalar_t>();
    const auto* sp = states.data_ptr<scalar_t>();
    const auto* dy = gout.data_ptr<scalar_t>();
    auto* dx = gx.data_ptr<scalar_t>();
    auto* dk = gk.data_ptr<scalar_t>();
    auto* dgate = ggate.data_ptr<scalar_t>();
    auto* db = gb.data_ptr<scalar_t>();
    auto* dr = gr.data_ptr<scalar_t>();
    auto* dv = gv.data_ptr<scalar_t>();
    auto* dg = gg.data_ptr<scalar_t>();
    auto* dz = gp.data_ptr<scalar_t>();
    auto* ekey = ek.data_ptr<scalar_t>();
    auto* egate = eg.data_ptr<scalar_t>();
    auto* ebias = eb.data_ptr<scalar_t>();
    auto* erho = er.data_ptr<scalar_t>();
    const scalar_t g_scale = scalar_item_as<scalar_t>(gain);
    const bool same_dt = (key.scalar_type() == x.scalar_type() &&
                          gate.scalar_type() == x.scalar_type() &&
                          logit.scalar_type() == x.scalar_type() &&
                          value.scalar_type() == x.scalar_type());
    const scalar_t* kp_fast = same_dt ? key.data_ptr<scalar_t>() : nullptr;
    const scalar_t* gtp_fast = same_dt ? gate.data_ptr<scalar_t>() : nullptr;
    const scalar_t* lp_fast = same_dt ? logit.data_ptr<scalar_t>() : nullptr;
    const scalar_t* vp_fast = same_dt ? value.data_ptr<scalar_t>() : nullptr;

    for (int64_t b = 0; b < B; ++b) {
      for (int64_t ti = 0; ti < T; ++ti) {
        const int64_t t = online ? ti : T - 1 - ti;
        const auto* xbt = xp + (b * T + t) * D;
        const auto* dybt = dy + (b * T + t) * S;
        auto* dxbt = dx + (b * T + t) * D;
        for (int64_t a_i = 0; a_i < A; ++a_i) {
          const int64_t q = (b * T + t) * A + a_i;
          const int64_t r = ip[q], j = lp[q];
          const scalar_t logit_r = same_dt ? lp_fast[r] : logits.get<scalar_t>(r);
          const scalar_t rho =
              static_cast<scalar_t>(1) / (static_cast<scalar_t>(1) + std::exp(-logit_r));
          scalar_t a_val, du, dg_d;
          gated_act_and_deriv(up[q], g_pre[q], act_mode, a_val, du, dg_d);
          const scalar_t sk = (static_cast<scalar_t>(1) - rho) * du;
          const scalar_t sg = (static_cast<scalar_t>(1) - rho) * dg_d;
          scalar_t gz = 0;
          const scalar_t z = operand_rt(sp[q], operand_mode);
          if (same_dt && operand_mode == 0) {
            const auto* vr = vp_fast + r * S;
            for (int64_t s = 0; s < S; ++s) {
              const scalar_t cot = dybt[s];
              gz += g_scale * cot * vr[s];
              dv[j * S + s] += g_scale * z * cot;
              *dg += cot * z * vr[s];
            }
          } else {
            for (int64_t s = 0; s < S; ++s) {
              const scalar_t cot = dybt[s];
              const scalar_t v = operand_rt(values.get<scalar_t>(r * S + s), operand_mode);
              gz += g_scale * cot * v;
              dv[j * S + s] += g_scale * z * cot;
              *dg += cot * z * v;
            }
          }
          if (online) {
            const int64_t br = b * C + r;
            ebias[br] = rho * ebias[br] + sk;
            erho[br] =
                rho * erho[br] + rho * (static_cast<scalar_t>(1) - rho) * (op[q] - ap[q]);
            db[j] += gz * ebias[br];
            dr[j] += gz * erho[br];
            if (same_dt && operand_mode == 0) {
              const auto* kr = kp_fast + r * D;
              const auto* gr_row = gtp_fast + r * D;
              for (int64_t d = 0; d < D; ++d) {
                const int64_t k = br * D + d;
                const scalar_t xv = xbt[d];
                ekey[k] = rho * ekey[k] + sk * xv;
                egate[k] = rho * egate[k] + sg * xv;
                dk[j * D + d] += gz * ekey[k];
                dgate[j * D + d] += gz * egate[k];
                dxbt[d] += gz * (sk * kr[d] + sg * gr_row[d]);
              }
            } else {
              for (int64_t d = 0; d < D; ++d) {
                const int64_t k = br * D + d;
                const scalar_t xv = xbt[d];
                ekey[k] = rho * ekey[k] + sk * xv;
                egate[k] = rho * egate[k] + sg * xv;
                dk[j * D + d] += gz * ekey[k];
                dgate[j * D + d] += gz * egate[k];
                dxbt[d] += gz * (sk * operand_rt(keys.get<scalar_t>(r * D + d), operand_mode) +
                                 sg * operand_rt(gates.get<scalar_t>(r * D + d), operand_mode));
              }
            }
          } else {
            gz += dz[b * C + r];
            dz[b * C + r] = gz * rho;
            db[j] += gz * sk;
            dr[j] += gz * rho * (static_cast<scalar_t>(1) - rho) * (op[q] - ap[q]);
            const scalar_t gz_sk = gz * sk;
            const scalar_t gz_sg = gz * sg;
            if (same_dt && operand_mode == 0) {
              const auto* kr = kp_fast + r * D;
              const auto* gr_row = gtp_fast + r * D;
              for (int64_t d = 0; d < D; ++d) {
                const scalar_t xv = xbt[d];
                dk[j * D + d] += gz_sk * xv;
                dgate[j * D + d] += gz_sg * xv;
                dxbt[d] += gz_sk * kr[d] + gz_sg * gr_row[d];
              }
            } else {
              for (int64_t d = 0; d < D; ++d) {
                const scalar_t xv = xbt[d];
                dk[j * D + d] += gz_sk * xv;
                dgate[j * D + d] += gz_sg * xv;
                dxbt[d] += gz_sk * operand_rt(keys.get<scalar_t>(r * D + d), operand_mode) +
                           gz_sg * operand_rt(gates.get<scalar_t>(r * D + d), operand_mode);
              }
            }
          }
        }
      }
    }
  });
  return {gx, gk, ggate, gb, gr, gv, gg, gp};
}

std::vector<Tensor> grouped_gated_forward(
    Tensor x, Tensor key, Tensor gate, Tensor bias, Tensor logit,
    Tensor value, Tensor gain, Tensor features, Tensor indices, bool sparse,
    int64_t operand_mode, int64_t unit_width, int64_t act_mode) {
  same_storage_contract(x, {features});
  check_cpu_floating_table(key);
  check_cpu_floating_table(gate);
  check_cpu_floating_table(bias);
  check_cpu_floating_table(logit);
  check_cpu_floating_table(value);
  check_cpu_floating_table(gain);
  check_indices(indices);
  const auto B = x.size(0), T = x.size(1), D = x.size(2), C = key.size(0), S = value.size(1);
  const auto A = sparse ? indices.size(2) * unit_width : C;

  auto us = at::empty({B, T, A}, x.options());
  auto gs = at::empty_like(us);
  auto acts = at::empty_like(us);
  auto old = at::empty_like(us);
  auto states = at::empty_like(us);
  if (B == 0 || T == 0) {
    return {at::zeros({B, T, S}, x.options()), us, gs, acts, old, states};
  }
  auto out = at::empty({B, T, S}, x.options());
  const auto sched = build_bucket_schedule(indices, B, T, A, C, sparse, unit_width);
  const int64_t n_nonempty = static_cast<int64_t>(sched.nonempty.size());

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_grouped_gated_forward_cpu", [&] {
    const auto* xp = x.data_ptr<scalar_t>();
    auto* zp = features.data_ptr<scalar_t>();
    auto* up = us.data_ptr<scalar_t>();
    auto* gp = gs.data_ptr<scalar_t>();
    auto* ap = acts.data_ptr<scalar_t>();
    auto* op = old.data_ptr<scalar_t>();
    auto* sp = states.data_ptr<scalar_t>();
    auto* yp = out.data_ptr<scalar_t>();
    const scalar_t g_scale = scalar_item_as<scalar_t>(gain);

    // Fuse [key_g; gate_g] into a single [2*A, D] weight slab per bucket so x_tile is
    // projected once by BLAS into [nt, 2*A]!
    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      auto x_tile = at::empty({kBucketTileM, D}, x.options());
      auto ug_tile = at::empty({kBucketTileM, 2 * A}, x.options());
      auto kg_slab = at::empty({2 * A, D}, x.options());
      auto* xtp = x_tile.data_ptr<scalar_t>();
      auto* ugtp = ug_tile.data_ptr<scalar_t>();
      auto* kgp = kg_slab.data_ptr<scalar_t>();

      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        const int64_t lo = sched.off[g], hi = sched.off[g + 1];
        load_table_slice<scalar_t>(key, g * A * D, A * D, operand_mode, kgp);
        load_table_slice<scalar_t>(gate, g * A * D, A * D, operand_mode, kgp + A * D);
        auto kg_t = kg_slab.transpose(0, 1);

        for (int64_t p0 = lo; p0 < hi; p0 += kBucketTileM) {
          const int64_t nt = std::min<int64_t>(kBucketTileM, hi - p0);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            const auto* src = xp + m * D;
            auto* dst = xtp + i * D;
            if (operand_mode == 0) {
              std::copy(src, src + D, dst);
            } else {
              for (int64_t d = 0; d < D; ++d) dst[d] = operand_rt(src[d], operand_mode);
            }
          }
          auto ug_sub = ug_tile.narrow(0, 0, nt);
          at::mm_out(ug_sub, x_tile.narrow(0, 0, nt), kg_t);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            const auto* row = ugtp + i * (2 * A);
            std::copy(row, row + A, up + m * A);
            if (operand_mode == 0) {
              std::copy(row + A, row + 2 * A, gp + m * A);
            } else {
              for (int64_t a = 0; a < A; ++a) {
                gp[m * A + a] = operand_rt(row[A + a], operand_mode);
              }
            }
          }
        }
      }
    });

    std::vector<scalar_t> bias_op(C, 0), rho_tbl(C, 0);
    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      std::vector<scalar_t> logit_tmp(A);
      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        load_table_slice<scalar_t>(bias, g * A, A, operand_mode, bias_op.data() + g * A);
        load_table_slice<scalar_t>(logit, g * A, A, 0, logit_tmp.data());
        for (int64_t a = 0; a < A; ++a) {
          rho_tbl[g * A + a] =
              static_cast<scalar_t>(1) / (static_cast<scalar_t>(1) + std::exp(-logit_tmp[a]));
        }
      }
    });

    constexpr int64_t BA = 32;
    const int64_t na = (A + BA - 1) / BA;
    at::parallel_for(0, B * na, 1, [&](int64_t task0, int64_t task1) {
      for (int64_t task = task0; task < task1; ++task) {
        const int64_t b = task / na;
        const int64_t a0 = (task % na) * BA;
        const int64_t a1 = std::min<int64_t>(a0 + BA, A);
        auto* zb = zp + b * C;
        for (int64_t t = 0; t < T; ++t) {
          const int64_t m = b * T + t;
          const int64_t r_base = sched.bucket[m] * A;
          const int64_t q_base = m * A;
          for (int64_t a = a0; a < a1; ++a) {
            const int64_t r = r_base + a;
            const int64_t q = q_base + a;
            const scalar_t u_val = operand_rt(up[q] + bias_op[r], operand_mode);
            const scalar_t g_val = gp[q];
            scalar_t act, du, dg;
            gated_act_and_deriv(u_val, g_val, act_mode, act, du, dg);
            act = operand_rt(act, operand_mode);
            const scalar_t rho = rho_tbl[r];
            const scalar_t prev = zb[r];
            const scalar_t next = rho * prev + (static_cast<scalar_t>(1) - rho) * act;
            up[q] = u_val;
            ap[q] = act;
            op[q] = prev;
            sp[q] = next;
            zb[r] = next;
          }
        }
      }
    });

    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      auto s_tile = at::empty({kBucketTileM, A}, x.options());
      auto o_tile = at::empty({kBucketTileM, S}, x.options());
      auto val_g = at::empty({A, S}, x.options());
      auto* stp = s_tile.data_ptr<scalar_t>();
      auto* otp = o_tile.data_ptr<scalar_t>();
      auto* vgp = val_g.data_ptr<scalar_t>();

      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        const int64_t lo = sched.off[g], hi = sched.off[g + 1];
        load_table_slice<scalar_t>(value, g * A * S, A * S, operand_mode, vgp);

        for (int64_t p0 = lo; p0 < hi; p0 += kBucketTileM) {
          const int64_t nt = std::min<int64_t>(kBucketTileM, hi - p0);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            const auto* src = sp + m * A;
            auto* dst = stp + i * A;
            if (operand_mode == 0) {
              std::copy(src, src + A, dst);
            } else {
              for (int64_t a = 0; a < A; ++a) dst[a] = operand_rt(src[a], operand_mode);
            }
          }
          auto o_sub = o_tile.narrow(0, 0, nt);
          at::mm_out(o_sub, s_tile.narrow(0, 0, nt), val_g);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            auto* dst = yp + m * S;
            const auto* src = otp + i * S;
            for (int64_t s = 0; s < S; ++s) dst[s] = g_scale * src[s];
          }
        }
      }
    });
  });

  return {out, us, gs, acts, old, states};
}

std::vector<Tensor> grouped_gated_backward(
    Tensor x, Tensor key, Tensor gate, Tensor logit, Tensor value, Tensor gain,
    Tensor indices, Tensor us, Tensor gs, Tensor acts, Tensor old, Tensor states,
    Tensor gout, Tensor gfinal, bool sparse, int64_t operand_mode,
    int64_t unit_width, int64_t act_mode) {
  same_storage_contract(x, {us, gs, acts, old, states, gout, gfinal});
  check_cpu_floating_table(key);
  check_cpu_floating_table(gate);
  check_cpu_floating_table(logit);
  check_cpu_floating_table(value);
  check_cpu_floating_table(gain);
  check_indices(indices);
  const auto B = x.size(0), T = x.size(1), D = x.size(2), C = key.size(0), S = value.size(1),
             A = acts.size(2);
  auto gp = gfinal.clone();
  auto gk = at::zeros({C, D}, x.options());
  auto ggate = at::zeros({C, D}, x.options());
  auto gb = at::zeros({C}, x.options());
  auto gr = at::zeros({C}, x.options());
  auto gv = at::zeros({C, S}, x.options());
  auto gg = at::zeros({}, x.options());
  if (B == 0 || T == 0) {
    return {at::zeros_like(x), gk, ggate, gb, gr, gv, gg, gp};
  }
  auto gx = at::empty_like(x);
  auto credit_k = at::empty({B, T, A}, x.options());
  auto credit_g = at::empty({B, T, A}, x.options());
  const auto sched = build_bucket_schedule(indices, B, T, A, C, sparse, unit_width);
  const int64_t n_nonempty = static_cast<int64_t>(sched.nonempty.size());

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_grouped_gated_backward_cpu", [&] {
    const auto* xp = x.data_ptr<scalar_t>();
    const auto* up = us.data_ptr<scalar_t>();
    const auto* g_pre = gs.data_ptr<scalar_t>();
    const auto* ap = acts.data_ptr<scalar_t>();
    const auto* op = old.data_ptr<scalar_t>();
    const auto* sp = states.data_ptr<scalar_t>();
    const auto* dyp = gout.data_ptr<scalar_t>();
    auto* dxp = gx.data_ptr<scalar_t>();
    auto* dzp = gp.data_ptr<scalar_t>();
    auto* ckp = credit_k.data_ptr<scalar_t>();
    auto* cgp = credit_g.data_ptr<scalar_t>();
    auto* gbp = gb.data_ptr<scalar_t>();
    auto* grp_ptr = gr.data_ptr<scalar_t>();
    const scalar_t g_scale = scalar_item_as<scalar_t>(gain);

    std::vector<scalar_t> gg_partials(n_nonempty, 0);
    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      auto dy_tile = at::empty({kBucketTileM, S}, x.options());
      auto st_tile = at::empty({kBucketTileM, A}, x.options());
      auto u_tile = at::empty({kBucketTileM, A}, x.options());
      auto val_g = at::empty({A, S}, x.options());
      auto* dytp = dy_tile.data_ptr<scalar_t>();
      auto* sttp = st_tile.data_ptr<scalar_t>();
      auto* utp = u_tile.data_ptr<scalar_t>();
      auto* vgp = val_g.data_ptr<scalar_t>();

      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        const int64_t lo = sched.off[g], hi = sched.off[g + 1];
        load_table_slice<scalar_t>(value, g * A * S, A * S, operand_mode, vgp);
        auto val_gt = val_g.transpose(0, 1);
        auto gv_g = gv.narrow(0, g * A, A);
        scalar_t gg_acc = 0;

        for (int64_t p0 = lo; p0 < hi; p0 += kBucketTileM) {
          const int64_t nt = std::min<int64_t>(kBucketTileM, hi - p0);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            const auto* dy_src = dyp + m * S;
            const auto* st_src = sp + m * A;
            auto* dy_dst = dytp + i * S;
            auto* st_dst = sttp + i * A;
            if (operand_mode == 0) {
              std::copy(dy_src, dy_src + S, dy_dst);
              std::copy(st_src, st_src + A, st_dst);
            } else {
              for (int64_t s = 0; s < S; ++s) dy_dst[s] = operand_rt(dy_src[s], operand_mode);
              for (int64_t a = 0; a < A; ++a) st_dst[a] = operand_rt(st_src[a], operand_mode);
            }
          }
          auto dy_sub = dy_tile.narrow(0, 0, nt);
          auto st_sub = st_tile.narrow(0, 0, nt);
          auto u_sub = u_tile.narrow(0, 0, nt);
          at::mm_out(u_sub, dy_sub, val_gt);
          at::addmm_out(gv_g, gv_g, st_sub.transpose(0, 1), dy_sub, /*beta=*/1, /*alpha=*/g_scale);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            auto* ck_dst = ckp + m * A;
            const auto* u_src = utp + i * A;
            const auto* st_src = sttp + i * A;
            for (int64_t a = 0; a < A; ++a) {
              gg_acc += st_src[a] * u_src[a];
              ck_dst[a] = u_src[a];
            }
          }
        }
        gg_partials[bi] = gg_acc;
      }
    });
    scalar_t gg_total = 0;
    for (int64_t bi = 0; bi < n_nonempty; ++bi) gg_total += gg_partials[bi];
    *gg.data_ptr<scalar_t>() = gg_total;

    std::vector<scalar_t> rho_tbl(C, 0);
    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      std::vector<scalar_t> logit_tmp(A);
      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        load_table_slice<scalar_t>(logit, g * A, A, 0, logit_tmp.data());
        for (int64_t a = 0; a < A; ++a) {
          rho_tbl[g * A + a] =
              static_cast<scalar_t>(1) / (static_cast<scalar_t>(1) + std::exp(-logit_tmp[a]));
        }
      }
    });

    constexpr int64_t BA = 32;
    const int64_t na = (A + BA - 1) / BA;
    at::parallel_for(0, na, 1, [&](int64_t at0, int64_t at1) {
      for (int64_t at_idx = at0; at_idx < at1; ++at_idx) {
        const int64_t a0 = at_idx * BA;
        const int64_t a1 = std::min<int64_t>(a0 + BA, A);
        for (int64_t b = 0; b < B; ++b) {
          auto* dzb = dzp + b * C;
          for (int64_t ti = 0; ti < T; ++ti) {
            const int64_t t = T - 1 - ti;
            const int64_t m = b * T + t;
            const int64_t r_base = sched.bucket[m] * A;
            const int64_t q_base = m * A;
            for (int64_t a = a0; a < a1; ++a) {
              const int64_t r = r_base + a;
              const int64_t q = q_base + a;
              const scalar_t rho = rho_tbl[r];
              scalar_t a_val, du, dg_d;
              gated_act_and_deriv(up[q], g_pre[q], act_mode, a_val, du, dg_d);
              const scalar_t gz = g_scale * ckp[q] + dzb[r];
              dzb[r] = gz * rho;
              const scalar_t ck_val = gz * ((static_cast<scalar_t>(1) - rho) * du);
              const scalar_t cg_val = gz * ((static_cast<scalar_t>(1) - rho) * dg_d);
              ckp[q] = ck_val;
              cgp[q] = cg_val;
              gbp[r] += ck_val;
              grp_ptr[r] += gz * rho * (static_cast<scalar_t>(1) - rho) * (op[q] - ap[q]);
            }
          }
        }
      }
    });

    // Stack [credit_k | credit_g] ([nt, 2*A]) against [key_g; gate_g] ([2*A, D]) for
    // ONE gx GEMM per tile and ONE [2*A, D] weight-grad GEMM into [gk_g; ggate_g]!
    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      auto ckg_tile = at::empty({kBucketTileM, 2 * A}, x.options());
      auto x_tile = at::empty({kBucketTileM, D}, x.options());
      auto gx_tile = at::empty({kBucketTileM, D}, x.options());
      auto kg_slab = at::empty({2 * A, D}, x.options());
      auto dkg_slab = at::zeros({2 * A, D}, x.options());
      auto* ckgtp = ckg_tile.data_ptr<scalar_t>();
      auto* xtp = x_tile.data_ptr<scalar_t>();
      auto* gxtp = gx_tile.data_ptr<scalar_t>();
      auto* kgp = kg_slab.data_ptr<scalar_t>();

      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        const int64_t lo = sched.off[g], hi = sched.off[g + 1];
        load_table_slice<scalar_t>(key, g * A * D, A * D, operand_mode, kgp);
        load_table_slice<scalar_t>(gate, g * A * D, A * D, operand_mode, kgp + A * D);
        dkg_slab.zero_();

        for (int64_t p0 = lo; p0 < hi; p0 += kBucketTileM) {
          const int64_t nt = std::min<int64_t>(kBucketTileM, hi - p0);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            auto* dst = ckgtp + i * (2 * A);
            std::copy(ckp + m * A, ckp + (m + 1) * A, dst);
            std::copy(cgp + m * A, cgp + (m + 1) * A, dst + A);
            const auto* x_src = xp + m * D;
            auto* x_dst = xtp + i * D;
            if (operand_mode == 0) {
              std::copy(x_src, x_src + D, x_dst);
            } else {
              for (int64_t d = 0; d < D; ++d) x_dst[d] = operand_rt(x_src[d], operand_mode);
            }
          }
          auto ckg_sub = ckg_tile.narrow(0, 0, nt);
          auto x_sub = x_tile.narrow(0, 0, nt);
          auto gx_sub = gx_tile.narrow(0, 0, nt);
          at::addmm_out(dkg_slab, dkg_slab, ckg_sub.transpose(0, 1), x_sub, /*beta=*/1, /*alpha=*/1);
          at::mm_out(gx_sub, ckg_sub, kg_slab);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[p0 + i];
            std::copy(gxtp + i * D, gxtp + (i + 1) * D, dxp + m * D);
          }
        }
        gk.narrow(0, g * A, A).copy_(dkg_slab.narrow(0, 0, A));
        ggate.narrow(0, g * A, A).copy_(dkg_slab.narrow(0, A, A));
      }
    });
  });

  return {gx, gk, ggate, gb, gr, gv, gg, gp};
}

std::vector<Tensor> grouped_gated_online_backward(
    Tensor x, Tensor key, Tensor gate, Tensor logit, Tensor value, Tensor gain,
    Tensor indices, Tensor us, Tensor gs, Tensor acts, Tensor old, Tensor states,
    Tensor gout, Tensor ek, Tensor eg, Tensor eb, Tensor er, bool sparse,
    int64_t operand_mode, int64_t unit_width, int64_t act_mode,
    Tensor unique_bases, bool compact) {
  same_storage_contract(x, {us, gs, acts, old, states, gout, ek, eg, eb, er});
  check_cpu_floating_table(key);
  check_cpu_floating_table(gate);
  check_cpu_floating_table(logit);
  check_cpu_floating_table(value);
  check_cpu_floating_table(gain);
  check_indices(indices);
  if (compact) check_indices(unique_bases);
  const auto B = x.size(0), T = x.size(1), D = x.size(2), C = key.size(0), S = value.size(1),
             A = acts.size(2);
  const int64_t out_rows = compact ? unique_bases.size(0) * A : C;
  auto gk = at::zeros({out_rows, D}, x.options());
  auto ggate = at::zeros({out_rows, D}, x.options());
  auto gb = at::zeros({out_rows}, x.options());
  auto gr = at::zeros({out_rows}, x.options());
  auto gv = at::zeros({out_rows, S}, x.options());
  auto gg = at::zeros({}, x.options());
  if (B == 0 || T == 0) {
    return {at::zeros_like(x), gk, ggate, gb, gr, gv, gg};
  }
  auto gx = at::empty_like(x);
  const auto sched = build_bucket_schedule(indices, B, T, A, C, sparse, unit_width);
  const int64_t n_nonempty = static_cast<int64_t>(sched.nonempty.size());

  std::vector<int64_t> bucket_out_row(sched.G, -1);
  if (compact) {
    const int64_t A_unit = A / unit_width;
    const auto* ubp = unique_bases.data_ptr<int64_t>();
    for (int64_t u = 0; u < unique_bases.size(0); ++u) {
      const int64_t g = ubp[u] / A_unit;
      TORCH_CHECK(g >= 0 && g < sched.G, "Compact unique_bases out of range");
      bucket_out_row[g] = u * A;
    }
  } else {
    for (int64_t g = 0; g < sched.G; ++g) bucket_out_row[g] = g * A;
  }

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "capacity_grouped_gated_online_backward_cpu", [&] {
    const auto* xp = x.data_ptr<scalar_t>();
    const auto* up = us.data_ptr<scalar_t>();
    const auto* g_pre = gs.data_ptr<scalar_t>();
    const auto* ap = acts.data_ptr<scalar_t>();
    const auto* op = old.data_ptr<scalar_t>();
    const auto* sp = states.data_ptr<scalar_t>();
    const auto* dyp = gout.data_ptr<scalar_t>();
    auto* dxp = gx.data_ptr<scalar_t>();
    auto* ekp = ek.data_ptr<scalar_t>();
    auto* egp = eg.data_ptr<scalar_t>();
    auto* ebp = eb.data_ptr<scalar_t>();
    auto* erp = er.data_ptr<scalar_t>();
    auto* gbp = gb.data_ptr<scalar_t>();
    auto* grp_ptr = gr.data_ptr<scalar_t>();
    const scalar_t g_scale = scalar_item_as<scalar_t>(gain);

    std::vector<scalar_t> gg_partials(n_nonempty, 0);

    run_parallel_buckets(n_nonempty, [&](int64_t bi0, int64_t bi1) {
      auto val_g = at::empty({A, S}, x.options());
      auto kg_slab = at::empty({2 * A, D}, x.options());
      auto* vgp = val_g.data_ptr<scalar_t>();
      auto* kgp = kg_slab.data_ptr<scalar_t>();
      std::vector<scalar_t> logit_tmp(A), rho_g(A);
      std::vector<scalar_t> q_acc(A), m_acc(A), sb_acc(A), sr_acc(A);

      for (int64_t bi = bi0; bi < bi1; ++bi) {
        const int64_t g = sched.nonempty[bi];
        const int64_t out_r0 = bucket_out_row[g];
        TORCH_CHECK(out_r0 >= 0, "Routed bucket missing from compact row map");
        const int64_t lo = sched.off[g], hi = sched.off[g + 1];
        const int64_t n_g = hi - lo;

        load_table_slice<scalar_t>(value, g * A * S, A * S, operand_mode, vgp);
        load_table_slice<scalar_t>(key, g * A * D, A * D, operand_mode, kgp);
        load_table_slice<scalar_t>(gate, g * A * D, A * D, operand_mode, kgp + A * D);
        load_table_slice<scalar_t>(logit, g * A, A, 0, logit_tmp.data());
        for (int64_t a = 0; a < A; ++a) {
          rho_g[a] =
              static_cast<scalar_t>(1) / (static_cast<scalar_t>(1) + std::exp(-logit_tmp[a]));
        }

        auto gv_g = gv.narrow(0, out_r0, A);
        auto gk_g = gk.narrow(0, out_r0, A);
        auto ggate_g = ggate.narrow(0, out_r0, A);
        auto val_gt = val_g.transpose(0, 1);

        auto u_bkt = at::empty({n_g, A}, x.options());
        auto wkg_bkt = at::empty({n_g, 2 * A}, x.options());
        auto cikg_bkt = at::empty({n_g, 2 * A}, x.options());
        auto eskg_bkt = at::empty({n_g, 2 * A}, x.options());
        auto* ubp = u_bkt.data_ptr<scalar_t>();
        auto* wkgp = wkg_bkt.data_ptr<scalar_t>();
        auto* cikgp = cikg_bkt.data_ptr<scalar_t>();
        auto* eskgp = eskg_bkt.data_ptr<scalar_t>();

        auto dy_tile = at::empty({std::min<int64_t>(n_g, kBucketTileM), S}, x.options());
        auto st_tile = at::empty({std::min<int64_t>(n_g, kBucketTileM), A}, x.options());
        auto* dytp = dy_tile.data_ptr<scalar_t>();
        auto* sttp = st_tile.data_ptr<scalar_t>();
        scalar_t gg_acc = 0;

        for (int64_t rel0 = 0; rel0 < n_g; rel0 += kBucketTileM) {
          const int64_t nt = std::min<int64_t>(kBucketTileM, n_g - rel0);
          for (int64_t i = 0; i < nt; ++i) {
            const int64_t m = sched.perm[lo + rel0 + i];
            const auto* dy_src = dyp + m * S;
            const auto* st_src = sp + m * A;
            auto* dy_dst = dytp + i * S;
            auto* st_dst = sttp + i * A;
            if (operand_mode == 0) {
              std::copy(dy_src, dy_src + S, dy_dst);
              std::copy(st_src, st_src + A, st_dst);
            } else {
              for (int64_t s = 0; s < S; ++s) dy_dst[s] = operand_rt(dy_src[s], operand_mode);
              for (int64_t a = 0; a < A; ++a) st_dst[a] = operand_rt(st_src[a], operand_mode);
            }
          }
          auto dy_sub = dy_tile.narrow(0, 0, nt);
          auto st_sub = st_tile.narrow(0, 0, nt);
          auto u_sub = u_bkt.narrow(0, rel0, nt);
          at::mm_out(u_sub, dy_sub, val_gt);
          at::addmm_out(gv_g, gv_g, st_sub.transpose(0, 1), dy_sub, /*beta=*/1, /*alpha=*/g_scale);
          const auto* u_ptr = u_sub.data_ptr<scalar_t>();
          for (int64_t i = 0; i < nt * A; ++i) gg_acc += sttp[i] * u_ptr[i];
        }
        gg_partials[bi] = gg_acc;

        auto x_seg_buf = at::empty({std::min<int64_t>(n_g, kBucketTileM), D}, x.options());
        auto gx_tile = at::empty({std::min<int64_t>(n_g, kBucketTileM), D}, x.options());
        auto* xsp = x_seg_buf.data_ptr<scalar_t>();
        auto* gxtp = gx_tile.data_ptr<scalar_t>();

        int64_t pos = 0;
        while (pos < n_g) {
          const int64_t b = sched.perm[lo + pos] / T;
          int64_t seg_end = pos + 1;
          while (seg_end < n_g && (sched.perm[lo + seg_end] / T) == b) ++seg_end;

          std::fill(q_acc.begin(), q_acc.end(), static_cast<scalar_t>(0));
          std::fill(m_acc.begin(), m_acc.end(), static_cast<scalar_t>(1));
          std::fill(sb_acc.begin(), sb_acc.end(), static_cast<scalar_t>(0));
          std::fill(sr_acc.begin(), sr_acc.end(), static_cast<scalar_t>(0));

          for (int64_t idx = seg_end - 1; idx >= pos; --idx) {
            const int64_t m = sched.perm[lo + idx];
            const int64_t q_base = m * A;
            const auto* u_row = ubp + idx * A;
            auto* wk_row = wkgp + idx * (2 * A);
            auto* wg_row = wk_row + A;
            auto* cik_row = cikgp + idx * (2 * A);
            auto* cig_row = cik_row + A;
            auto* esk_row = eskgp + idx * (2 * A);
            auto* esg_row = esk_row + A;
            for (int64_t a = 0; a < A; ++a) {
              const scalar_t rho = rho_g[a];
              scalar_t a_val, du, dg_d;
              gated_act_and_deriv(up[q_base + a], g_pre[q_base + a], act_mode, a_val, du, dg_d);
              const scalar_t sk = (static_cast<scalar_t>(1) - rho) * du;
              const scalar_t sg = (static_cast<scalar_t>(1) - rho) * dg_d;
              const scalar_t h =
                  rho * (static_cast<scalar_t>(1) - rho) * (op[q_base + a] - ap[q_base + a]);
              const scalar_t gz = g_scale * u_row[a];
              const scalar_t total = gz + q_acc[a];
              q_acc[a] = total * rho;
              wk_row[a] = total * sk;
              wg_row[a] = total * sg;
              cik_row[a] = gz * sk;
              cig_row[a] = gz * sg;
              gbp[out_r0 + a] += total * sk;
              grp_ptr[out_r0 + a] += total * h;
              const scalar_t mv = m_acc[a];
              esk_row[a] = mv * sk;
              esg_row[a] = mv * sg;
              sb_acc[a] += mv * sk;
              sr_acc[a] += mv * h;
              m_acc[a] = mv * rho;
            }
          }

          const int64_t br_base = b * C + g * A;
          auto* gk_gp = gk_g.data_ptr<scalar_t>();
          auto* ggate_gp = ggate_g.data_ptr<scalar_t>();
          for (int64_t a = 0; a < A; ++a) {
            const scalar_t qa = q_acc[a];
            gbp[out_r0 + a] += qa * ebp[br_base + a];
            grp_ptr[out_r0 + a] += qa * erp[br_base + a];
            auto* ek_row = ekp + (br_base + a) * D;
            auto* eg_row = egp + (br_base + a) * D;
            auto* gk_row = gk_gp + a * D;
            auto* ggate_row = ggate_gp + a * D;
            const scalar_t ma = m_acc[a];
            for (int64_t d = 0; d < D; ++d) {
              gk_row[d] += qa * ek_row[d];
              ggate_row[d] += qa * eg_row[d];
              ek_row[d] *= ma;
              eg_row[d] *= ma;
            }
            ebp[br_base + a] = ma * ebp[br_base + a] + sb_acc[a];
            erp[br_base + a] = ma * erp[br_base + a] + sr_acc[a];
          }

          auto ek_bg = ek.select(0, b).narrow(0, g * A, A);
          auto eg_bg = eg.select(0, b).narrow(0, g * A, A);
          for (int64_t s0 = pos; s0 < seg_end; s0 += kBucketTileM) {
            const int64_t nt = std::min<int64_t>(kBucketTileM, seg_end - s0);
            for (int64_t i = 0; i < nt; ++i) {
              const int64_t m = sched.perm[lo + s0 + i];
              const auto* x_src = xp + m * D;
              auto* x_dst = xsp + i * D;
              if (operand_mode == 0) {
                std::copy(x_src, x_src + D, x_dst);
              } else {
                for (int64_t d = 0; d < D; ++d) x_dst[d] = operand_rt(x_src[d], operand_mode);
              }
            }
            auto x_sub = x_seg_buf.narrow(0, 0, nt);
            auto wkg_sub = wkg_bkt.narrow(0, s0, nt);
            auto eskg_sub = eskg_bkt.narrow(0, s0, nt);
            auto cikg_sub = cikg_bkt.narrow(0, s0, nt);
            auto gx_sub = gx_tile.narrow(0, 0, nt);
            at::addmm_out(gk_g, gk_g, wkg_sub.narrow(1, 0, A).transpose(0, 1), x_sub, 1, 1);
            at::addmm_out(ggate_g, ggate_g, wkg_sub.narrow(1, A, A).transpose(0, 1), x_sub, 1, 1);
            at::addmm_out(ek_bg, ek_bg, eskg_sub.narrow(1, 0, A).transpose(0, 1), x_sub, 1, 1);
            at::addmm_out(eg_bg, eg_bg, eskg_sub.narrow(1, A, A).transpose(0, 1), x_sub, 1, 1);
            at::mm_out(gx_sub, cikg_sub, kg_slab);
            for (int64_t i = 0; i < nt; ++i) {
              const int64_t m = sched.perm[lo + s0 + i];
              std::copy(gxtp + i * D, gxtp + (i + 1) * D, dxp + m * D);
            }
          }
          pos = seg_end;
        }
      }
    });

    scalar_t gg_total = 0;
    for (int64_t bi = 0; bi < n_nonempty; ++bi) gg_total += gg_partials[bi];
    *gg.data_ptr<scalar_t>() = gg_total;
  });

  return {gx, gk, ggate, gb, gr, gv, gg};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("address", &address);
  m.def("forward", &forward);
  m.def("backward", &backward);
  m.def("gated_forward", &gated_forward);
  m.def("gated_backward", &gated_backward);
  m.def("grouped_forward", &grouped_forward);
  m.def("grouped_backward", &grouped_backward);
  m.def("grouped_online_backward", &grouped_online_backward);
  m.def("grouped_gated_forward", &grouped_gated_forward);
  m.def("grouped_gated_backward", &grouped_gated_backward);
  m.def("grouped_gated_online_backward", &grouped_gated_online_backward);
}
