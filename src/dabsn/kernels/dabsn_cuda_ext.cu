// Weight-stationary cooperative persistent DABSN core & SMEM chunk-parallel LONG backward.
//
// Built lazily via torch.utils.cpp_extension on CUDA hosts with nvcc.
// Every math expression matches core_persistent.py (_fwd_math / _bwd_local)
// and long_fused.py (_long_bwd_kernel) line-for-line in FP32.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cooperative_groups.h>
#include <mma.h>
#include "core_gemv.cu"
#include "core_mma.cu"
#include "read_flash_cuda.cu"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <type_traits>
#include <vector>

namespace cg = cooperative_groups;

namespace {

__device__ __forceinline__ float fast_tanh(float x) {
  // Matches Triton 2 * sigmoid(2*x) - 1 with IEEE expf
  const float s = 1.0f / (1.0f + __expf(-2.0f * x));
  return 2.0f * s - 1.0f;
}

__device__ __forceinline__ float exact_tanh_long(float x) {
  const float e = __expf(-2.0f * fabsf(x));
  const float y = (1.0f - e) / (1.0f + e);
  return x >= 0.0f ? y : -y;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_softplus(float x) {
  return x > 20.0f ? x : logf(1.0f + __expf(x));
}

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ float to_f32<at::Half>(at::Half v) { return static_cast<float>(v); }
template <>
__device__ __forceinline__ float to_f32<at::BFloat16>(at::BFloat16 v) { return static_cast<float>(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ at::Half from_f32<at::Half>(float v) { return static_cast<at::Half>(v); }
template <>
__device__ __forceinline__ at::BFloat16 from_f32<at::BFloat16>(float v) { return static_cast<at::BFloat16>(v); }

template <typename T>
__device__ __forceinline__ void st_stream(T* ptr, T val) {
#if __CUDA_ARCH__ >= 700
  if constexpr (sizeof(T) == 4) {
    __stcs(reinterpret_cast<unsigned int*>(ptr), *reinterpret_cast<const unsigned int*>(&val));
  } else if constexpr (sizeof(T) == 2) {
    __stcs(reinterpret_cast<unsigned short*>(ptr), *reinterpret_cast<const unsigned short*>(&val));
  } else {
    *ptr = val;
  }
#else
  *ptr = val;
#endif
}

template <typename T>
__device__ __forceinline__ T ld_stream(const T* ptr) {
#if __CUDA_ARCH__ >= 700
  if constexpr (sizeof(T) == 4) {
    unsigned int bits = __ldcs(reinterpret_cast<const unsigned int*>(ptr));
    return *reinterpret_cast<const T*>(&bits);
  } else if constexpr (sizeof(T) == 2) {
    unsigned short bits = __ldcs(reinterpret_cast<const unsigned short*>(ptr));
    return *reinterpret_cast<const T*>(&bits);
  } else {
    return *ptr;
  }
#else
  return *ptr;
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

constexpr int WS_WARPS = 8;
constexpr int WS_MMA_TILE = 16;
constexpr size_t WS_MMA_SCRATCH =
    2 * WS_WARPS * 32 * sizeof(float4) + 31;

template <typename T>
__device__ __forceinline__ bool ws_tensor_product(
    const T* input, const T* pinned, const T* weights, float* output, void* scratch,
    int batch, int inner, int pinned_inner, int output_cols, int first_row,
    int second_row, bool enabled) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same_v<T, at::Half> || std::is_same_v<T, at::BFloat16>) {
    if (enabled) {
      constexpr bool IS_BF = std::is_same_v<T, at::BFloat16>;
      const int warp = threadIdx.x >> 5;
      const int lane = threadIdx.x & 31;
      const int group_id = lane >> 2;
      const int pair = lane & 3;
      const int tiles = output_cols / WS_MMA_TILE;
      const int shards = WS_WARPS / tiles;
      const int tile = warp % tiles;
      const int tile_col = tile * WS_MMA_TILE;
      const int shard = warp / tiles;
      const int half = output_cols / 2;
      const int r0_local = tile_col + group_id;
      const int r1_local = r0_local + 8;
      const int gr0 = (second_row < 0 || r0_local < half) ? (first_row + r0_local)
                                                           : (second_row + r0_local - half);
      const int gr1 = (second_row < 0 || r1_local < half) ? (first_row + r1_local)
                                                           : (second_row + r1_local - half);
      const unsigned* x_u = reinterpret_cast<const unsigned*>(input);
      const int x_stride = inner >> 1;
      const int b0 = group_id < batch ? group_id : 0;
      const int b1 = (8 + group_id) < batch ? (8 + group_id) : 0;
      const bool two_groups = batch > 8;

      float4 c0 = {0.0f, 0.0f, 0.0f, 0.0f};
      float4 c1 = {0.0f, 0.0f, 0.0f, 0.0f};

      for (int k = shard * WS_MMA_TILE; k < inner; k += shards * WS_MMA_TILE) {
        const unsigned* w0_ptr;
        const unsigned* w1_ptr;
        if (k < pinned_inner) {
          w0_ptr = reinterpret_cast<const unsigned*>(
              pinned + static_cast<int64_t>(r0_local) * pinned_inner + k);
          w1_ptr = reinterpret_cast<const unsigned*>(
              pinned + static_cast<int64_t>(r1_local) * pinned_inner + k);
        } else {
          w0_ptr = reinterpret_cast<const unsigned*>(
              weights + static_cast<int64_t>(gr0) * inner + k);
          w1_ptr = reinterpret_cast<const unsigned*>(
              weights + static_cast<int64_t>(gr1) * inner + k);
        }
        const unsigned a0 = w0_ptr[pair];
        const unsigned a1 = w1_ptr[pair];
        const unsigned a2 = w0_ptr[pair + 4];
        const unsigned a3 = w1_ptr[pair + 4];

        const int j = (k >> 1) + pair;
        const unsigned* v0_ptr = x_u + static_cast<int64_t>(b0) * x_stride + j;
        const unsigned v0 = v0_ptr[0], v1 = v0_ptr[4];
        #define WS_MMA(TYPE, C) asm volatile( \
          "mma.sync.aligned.m16n8k16.row.col.f32." TYPE "." TYPE ".f32 " \
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
          : "+f"(C.x), "+f"(C.y), "+f"(C.z), "+f"(C.w) \
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(v0), "r"(v1))
        if constexpr (IS_BF) { WS_MMA("bf16", c0); } else { WS_MMA("f16", c0); }
        #undef WS_MMA

        if (two_groups) {
          const unsigned* v1_ptr = x_u + static_cast<int64_t>(b1) * x_stride + j;
          const unsigned u0 = v1_ptr[0], u1 = v1_ptr[4];
          #define WS_MMA2(TYPE, C) asm volatile( \
            "mma.sync.aligned.m16n8k16.row.col.f32." TYPE "." TYPE ".f32 " \
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
            : "+f"(C.x), "+f"(C.y), "+f"(C.z), "+f"(C.w) \
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(u0), "r"(u1))
          if constexpr (IS_BF) { WS_MMA2("bf16", c1); } else { WS_MMA2("f16", c1); }
          #undef WS_MMA2
        }
      }

      const uintptr_t anchored = (reinterpret_cast<uintptr_t>(scratch) + 15u) & ~uintptr_t(15u);
      auto* partials = reinterpret_cast<float4*>(anchored);
      partials[(tile * shards + shard) * 32 + lane] = c0;
      if (two_groups) {
        partials[(WS_WARPS + tile * shards + shard) * 32 + lane] = c1;
      }
      __syncthreads();

      const int out_g = warp / tiles;
      const int out_t = warp % tiles;
      if (out_g == 0 || (out_g == 1 && two_groups)) {
        const float4* base = partials + (out_g * WS_WARPS + out_t * shards) * 32;
        float4 sum = base[lane];
        #pragma unroll
        for (int s = 1; s < shards; ++s) {
          const float4 p = base[s * 32 + lane];
          sum.x += p.x;
          sum.y += p.y;
          sum.z += p.z;
          sum.w += p.w;
        }
        const int r0 = out_t * WS_MMA_TILE + group_id;
        const int r1 = r0 + 8;
        const int col0 = 8 * out_g + pair * 2;
        if (col0 < batch) {
          output[col0 * output_cols + r0] = sum.x;
          output[col0 * output_cols + r1] = sum.z;
        }
        if (col0 + 1 < batch) {
          output[(col0 + 1) * output_cols + r0] = sum.y;
          output[(col0 + 1) * output_cols + r1] = sum.w;
        }
      }
      return true;
    }
  }
#endif
  return false;
}

template <typename T, int MAX_B>
__device__ __forceinline__ void ws_scalar_product(
    const T* input, const T* pinned, const T* weights, float* output,
    int batch, int inner, int pinned_inner, int output_cols, int first_row, int second_row) {
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  for (int n = warp; n < output_cols; n += WS_WARPS) {
    float acc[MAX_B] = {};
    const T* local_row = pinned + n * pinned_inner;
    int k = lane;
    for (; k < pinned_inner; k += 32) {
      const float w = to_f32(local_row[k]);
      #pragma unroll
      for (int m = 0; m < MAX_B; ++m) {
        if (m < batch) acc[m] += to_f32(input[static_cast<int64_t>(m) * inner + k]) * w;
      }
    }
    if (pinned_inner < inner) {
      const int half = output_cols / 2;
      const int row = second_row < 0 || n < half ? first_row + n : second_row + n - half;
      const T* global_row = weights + static_cast<int64_t>(row) * inner;
      for (; k < inner; k += 32) {
        const float w = to_f32(__ldg(global_row + k));
        #pragma unroll
        for (int m = 0; m < MAX_B; ++m) {
          if (m < batch) acc[m] += to_f32(input[static_cast<int64_t>(m) * inner + k]) * w;
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < MAX_B; ++m) {
      if (m < batch) {
        const float sum = warp_sum(acc[m]);
        if (lane == 0) output[m * output_cols + n] = sum;
      }
    }
  }
}

// ============================================================================
// 1. Weight-Stationary Cooperative Persistent Core Forward
//    Grid: P = cdiv(H, BN) blocks, 256 threads (8 warps) per block.
//    B <= 16, BN <= 32.
//    Dynamic SMEM layout:
//      op_t smem_w[2 * BN * K_smem];  // Ug [BN, K_smem] then A [BN, K_smem]
//      float smem_prod[B * 2 * BN];   // [b, u_out] recurrent products
// ============================================================================
template <typename op_t, typename tape_t, int MAX_B, int MAX_BN, bool EXTRA>
__global__ __launch_bounds__(256) void core_ws_fwd_kernel(
    const tape_t* __restrict__ Wx,
    const tape_t* __restrict__ Wgx,
    const op_t* __restrict__ W,          // [2*H, H] row-major: [Ug; A]
    const float* __restrict__ Params,    // [19, H]
    const float* __restrict__ B0,
    const float* __restrict__ E0,
    const float* __restrict__ C0,
    op_t* __restrict__ YBuf,             // [2, B, H]
    tape_t* __restrict__ U,              // [B, T, 2*H]
    tape_t* __restrict__ Nov,
    tape_t* __restrict__ Plas,
    tape_t* __restrict__ Expr,
    tape_t* __restrict__ Write,
    tape_t* __restrict__ ETape,
    tape_t* __restrict__ CTape,
    tape_t* __restrict__ GTape,
    float* __restrict__ FB,
    float* __restrict__ FE,
    float* __restrict__ FC,
    float* __restrict__ BPrev,
    float* __restrict__ CPrev,
    float* __restrict__ GPre,
    float* __restrict__ NEff,
    float* __restrict__ WCost,
    float* __restrict__ Recov,
    int B, int T, int H, int BN, int K_smem,
    int64_t wx_st_b, int64_t wx_st_t,
    int64_t wgx_st_b, int64_t wgx_st_t, bool tensor_cores) {

  cg::grid_group grid = cg::this_grid();
  extern __shared__ __align__(32) char raw_smem[];
  op_t* smem_w = reinterpret_cast<op_t*>(raw_smem);
  const size_t w_bytes = ((static_cast<size_t>(2 * BN * K_smem) * sizeof(op_t)) + 15u) & ~size_t(15u);
  float* smem_prod = reinterpret_cast<float*>(raw_smem + w_bytes);
  float* smem_state = smem_prod + MAX_B * 2 * MAX_BN; // [3 * MAX_B * MAX_BN]: b, e, c

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int n0 = bid * BN;
  const int bn = min(BN, max(0, H - n0));

  // Pin [2 * bn, K_smem] of [Ug; A] into shared memory ONCE for all T steps!
  for (int idx = tid; idx < 2 * bn * K_smem; idx += 256) {
    const int r = idx / K_smem;
    const int k = idx % K_smem;
    const int global_row = (r < bn) ? (n0 + r) : (H + n0 + (r - bn));
    smem_w[idx] = W[static_cast<int64_t>(global_row) * H + k];
  }

  // Load per-unit parameters into shared memory [21 * MAX_BN]
  float* smem_par = smem_state + 3 * MAX_B * MAX_BN;
  if (tid < bn) {
    const int col = n0 + tid;
    const float lk = Params[1 * H + col];
    const float lr = Params[2 * H + col];
    const float loglam = Params[17 * H + col];
    smem_par[0 * MAX_BN + tid] = Params[0 * H + col];                  // beta
    smem_par[1 * MAX_BN + tid] = fast_softplus(lk);                    // kappa
    smem_par[2 * MAX_BN + tid] = fast_sigmoid(lr);                     // recover
    for (int p = 3; p <= 12; ++p) {
      smem_par[p * MAX_BN + tid] = Params[p * H + col];
    }
    smem_par[13 * MAX_BN + tid] = fast_sigmoid(Params[13 * H + col]);  // decay
    smem_par[14 * MAX_BN + tid] = Params[14 * H + col];                // kc
    smem_par[15 * MAX_BN + tid] = Params[15 * H + col];                // rc
    smem_par[16 * MAX_BN + tid] = fast_sigmoid(Params[16 * H + col]);  // alpha
    smem_par[17 * MAX_BN + tid] = fast_softplus(loglam);               // lam
    smem_par[18 * MAX_BN + tid] = fast_sigmoid(Params[18 * H + col]);  // suppress
  }

  // Initialize state and write YBuf[0]
  for (int idx = tid; idx < B * bn; idx += 256) {
    const int m = idx / bn;
    const int u = idx % bn;
    const int col = n0 + u;
    const float b_init = B0[static_cast<int64_t>(m) * H + col];
    const float e_init = E0[static_cast<int64_t>(m) * H + col];
    const float c_init = C0[static_cast<int64_t>(m) * H + col];
    smem_state[0 * MAX_B * MAX_BN + idx] = b_init;
    smem_state[1 * MAX_B * MAX_BN + idx] = e_init;
    smem_state[2 * MAX_B * MAX_BN + idx] = c_init;
    const float wx0 = to_f32(Wx[static_cast<int64_t>(m) * wx_st_b + col]);
    YBuf[static_cast<int64_t>(m) * H + col] = from_f32<op_t>(fast_tanh(wx0 + b_init));
  }
  __syncthreads();
  grid.sync();

  for (int t = 0; t < T; ++t) {
    const op_t* y_cur = YBuf + static_cast<int64_t>(t & 1) * B * H;
    op_t* y_nxt = YBuf + static_cast<int64_t>((t + 1) & 1) * B * H;

    if (!ws_tensor_product(y_cur, smem_w, W, smem_prod, smem_par + 21 * MAX_BN,
                           B, H, K_smem, 2 * bn, n0, H + n0, tensor_cores)) {
      ws_scalar_product<op_t, MAX_B>(y_cur, smem_w, W, smem_prod, B, H, K_smem,
                                     2 * bn, n0, H + n0);
    }
    __syncthreads();

    // Pointwise recurrence + streaming tape stores for [B, bn]
    for (int idx = tid; idx < B * bn; idx += 256) {
      const int m = idx / bn;
      const int u = idx % bn;
      const int col = n0 + u;
      const int64_t tidx = (static_cast<int64_t>(m) * T + t) * H + col;
      const int64_t uidx = (static_cast<int64_t>(m) * T + t) * (2 * H) + col;

      const float b = smem_state[0 * MAX_B * MAX_BN + idx];
      const float e = smem_state[1 * MAX_B * MAX_BN + idx];
      const float c_prev = smem_state[2 * MAX_B * MAX_BN + idx];
      const float wx = to_f32(ld_stream(Wx + static_cast<int64_t>(m) * wx_st_b + static_cast<int64_t>(t) * wx_st_t + col));
      const float wgx = to_f32(ld_stream(Wgx + static_cast<int64_t>(m) * wgx_st_b + static_cast<int64_t>(t) * wgx_st_t + col));
      const float y = fast_tanh(wx + b);
      const float acc_g = smem_prod[m * (2 * bn) + u];
      const float expression = smem_prod[m * (2 * bn) + bn + u];

      const float beta = smem_par[0 * MAX_BN + u];
      const float kappa = smem_par[1 * MAX_BN + u];
      const float recover = smem_par[2 * MAX_BN + u];
      const float ks = smem_par[3 * MAX_BN + u];
      const float ky = smem_par[4 * MAX_BN + u];
      const float kb = smem_par[5 * MAX_BN + u];
      const float kn = smem_par[6 * MAX_BN + u];
      const float kbias = smem_par[7 * MAX_BN + u];
      const float rs = smem_par[8 * MAX_BN + u];
      const float ry = smem_par[9 * MAX_BN + u];
      const float rb = smem_par[10 * MAX_BN + u];
      const float rn = smem_par[11 * MAX_BN + u];
      const float rbias = smem_par[12 * MAX_BN + u];
      const float decay = smem_par[13 * MAX_BN + u];
      const float kc = smem_par[14 * MAX_BN + u];
      const float rc = smem_par[15 * MAX_BN + u];
      const float alpha = smem_par[16 * MAX_BN + u];
      const float lam = smem_par[17 * MAX_BN + u];
      const float suppress = smem_par[18 * MAX_BN + u];

      const float gate = fminf(fmaxf(wgx + acc_g + 3.0f, 0.0f), 6.0f) / 6.0f;
      const float novelty = fast_tanh(fabsf(expression - b));
      const float c_new = decay * c_prev + (1.0f - decay) * (novelty * (1.0f - e));
      const float neff = novelty * (1.0f - suppress * c_new);
      const float tb = fast_tanh(b);
      const float k_sig = ks * gate + ky * y + kb * tb + kn * neff + kbias + kc * c_new;
      const float r_sig = rs * gate + ry * y + rb * tb + rn * neff + rbias + rc * c_new;
      const float write_cost = kappa * __expf(0.5f * fast_tanh(k_sig));
      const float recovery = fminf(fmaxf(recover * __expf(0.5f * fast_tanh(r_sig)), 0.0f), 1.0f);
      const float plast = gate * e;
      const float write = plast * expression;
      const float nb = (1.0f - alpha) * b + beta + lam * write;
      const float ne = fminf(fmaxf(e + recovery * (1.0f - e) - write_cost * plast, 0.0f), 1.0f);

      st_stream(U + uidx, from_f32<tape_t>(y));
      st_stream(U + uidx + H, from_f32<tape_t>(nb));
      st_stream(Nov + tidx, from_f32<tape_t>(novelty));
      st_stream(Plas + tidx, from_f32<tape_t>(plast));
      st_stream(Expr + tidx, from_f32<tape_t>(expression));
      st_stream(Write + tidx, from_f32<tape_t>(write));
      st_stream(ETape + tidx, from_f32<tape_t>(e));
      st_stream(CTape + tidx, from_f32<tape_t>(c_new));
      st_stream(GTape + tidx, from_f32<tape_t>(gate));
      if constexpr (EXTRA) {
        st_stream(BPrev + tidx, b);
        st_stream(CPrev + tidx, c_prev);
        st_stream(GPre + tidx, gate * 6.0f - 3.0f);
        st_stream(NEff + tidx, neff);
        st_stream(WCost + tidx, write_cost);
        st_stream(Recov + tidx, recovery);
      }

      smem_state[0 * MAX_B * MAX_BN + idx] = nb;
      smem_state[1 * MAX_B * MAX_BN + idx] = ne;
      smem_state[2 * MAX_B * MAX_BN + idx] = c_new;

      if (t + 1 < T) {
        const float wx_n = to_f32(ld_stream(Wx + static_cast<int64_t>(m) * wx_st_b + static_cast<int64_t>(t + 1) * wx_st_t + col));
        y_nxt[static_cast<int64_t>(m) * H + col] = from_f32<op_t>(fast_tanh(wx_n + nb));
      }
    }
    if (t + 1 < T) {
      grid.sync();
    } else {
      __syncthreads();
    }
  }

  for (int idx = tid; idx < B * bn; idx += 256) {
    const int m = idx / bn;
    const int u = idx % bn;
    const int col = n0 + u;
    FB[static_cast<int64_t>(m) * H + col] = smem_state[0 * MAX_B * MAX_BN + idx];
    FE[static_cast<int64_t>(m) * H + col] = smem_state[1 * MAX_B * MAX_BN + idx];
    FC[static_cast<int64_t>(m) * H + col] = smem_state[2 * MAX_B * MAX_BN + idx];
  }
}

// ============================================================================
// 2. Weight-Stationary Cooperative Persistent Core Backward
//    Wt is [H, 2*H] row-major ([Ug; A]^T). Each block pins [bn, K_smem_2h] in SMEM!
// ============================================================================
template <typename op_t, typename tape_t, typename out_t, int MAX_B, int MAX_BN>
__global__ __launch_bounds__(256) void core_ws_bwd_kernel(
    const tape_t* __restrict__ U,
    const tape_t* __restrict__ ETape,
    const tape_t* __restrict__ CTape,
    const tape_t* __restrict__ GTape,
    const tape_t* __restrict__ Plas,
    const tape_t* __restrict__ Expr,
    const float* __restrict__ B0,
    const float* __restrict__ C0,
    const float* __restrict__ GU,      // nullptr or [B, T, 2*H] fp32
    const float* __restrict__ GNov,    // nullptr or [B, T, H] fp32
    const float* __restrict__ GP,
    const float* __restrict__ GAy,
    const float* __restrict__ GWr,
    const float* __restrict__ GEo,
    const float* __restrict__ GCo,
    const op_t* __restrict__ Wt,       // [H, 2*H] row-major
    const float* __restrict__ Params,  // [19, H]
    float* __restrict__ GB,
    float* __restrict__ GE,
    float* __restrict__ GC,
    op_t* __restrict__ DBuf,           // [2, B, 2*H]
    out_t* __restrict__ GWx,           // [B, T, H]
    out_t* __restrict__ GUA,           // [B, T, 2*H]: [gWgx | day]
    float* __restrict__ PAcc,          // [16, H]
    float* __restrict__ SPart,         // [P, 3]
    int B, int T, int H, int BN, int K_smem_2h, bool tensor_cores) {

  cg::grid_group grid = cg::this_grid();
  extern __shared__ __align__(32) char raw_smem[];
  op_t* smem_wt = reinterpret_cast<op_t*>(raw_smem);
  const size_t wt_bytes = ((static_cast<size_t>(BN * K_smem_2h) * sizeof(op_t)) + 15u) & ~size_t(15u);
  float* smem_adj = reinterpret_cast<float*>(raw_smem + wt_bytes);          // [MAX_B * MAX_BN]
  float* smem_carry = smem_adj + MAX_B * MAX_BN;                            // [5 * MAX_B * MAX_BN]: gb, ge, gc, gyp, gbp
  float* smem_pacc = smem_carry + 5 * MAX_B * MAX_BN;                       // [16 * MAX_BN]
  float* smem_par = smem_pacc + 16 * MAX_BN;                                // [21 * MAX_BN]
  float* smem_scal = smem_par + 21 * MAX_BN;                                // [256 * 3] -> warp reduced

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int n0 = bid * BN;
  const int bn = min(BN, max(0, H - n0));
  const int H2 = 2 * H;

  for (int idx = tid; idx < bn * K_smem_2h; idx += 256) {
    const int u = idx / K_smem_2h;
    const int k = idx % K_smem_2h;
    smem_wt[idx] = Wt[static_cast<int64_t>(n0 + u) * H2 + k];
  }

  if (tid < bn) {
    const int col = n0 + tid;
    const float lk = Params[1 * H + col];
    const float lr = Params[2 * H + col];
    const float loglam = Params[17 * H + col];
    smem_par[0 * MAX_BN + tid] = Params[0 * H + col];
    smem_par[1 * MAX_BN + tid] = fast_softplus(lk);
    smem_par[2 * MAX_BN + tid] = fast_sigmoid(lr);
    for (int p = 3; p <= 12; ++p) smem_par[p * MAX_BN + tid] = Params[p * H + col];
    smem_par[13 * MAX_BN + tid] = fast_sigmoid(Params[13 * H + col]);
    smem_par[14 * MAX_BN + tid] = Params[14 * H + col];
    smem_par[15 * MAX_BN + tid] = Params[15 * H + col];
    smem_par[16 * MAX_BN + tid] = fast_sigmoid(Params[16 * H + col]);
    smem_par[17 * MAX_BN + tid] = fast_softplus(loglam);
    smem_par[18 * MAX_BN + tid] = fast_sigmoid(loglam);
    smem_par[19 * MAX_BN + tid] = fast_sigmoid(Params[18 * H + col]);
    smem_par[20 * MAX_BN + tid] = fast_sigmoid(lk);
  }
  for (int idx = tid; idx < 16 * MAX_BN; idx += 256) smem_pacc[idx] = 0.0f;
  for (int idx = tid; idx < B * bn; idx += 256) {
    const int m = idx / bn;
    const int col = n0 + (idx % bn);
    smem_carry[0 * MAX_B * MAX_BN + idx] = GB[static_cast<int64_t>(m) * H + col];
    smem_carry[1 * MAX_B * MAX_BN + idx] = GE[static_cast<int64_t>(m) * H + col];
    smem_carry[2 * MAX_B * MAX_BN + idx] = GC[static_cast<int64_t>(m) * H + col];
  }
  float loc_s0 = 0.0f, loc_s1 = 0.0f, loc_s2 = 0.0f;
  // All 8 warps execute reverse pointwise math in parallel: warp w owns rows m = w, w+8, ...
  // and keeps per-channel parameter accumulators in registers across all T steps.
  float p_m[16];
  #pragma unroll
  for (int p = 0; p < 16; ++p) p_m[p] = 0.0f;
  __syncthreads();

  for (int step_i = 0; step_i < T; ++step_i) {
    const int t = T - 1 - step_i;
    op_t* d_cur = DBuf + static_cast<int64_t>(t & 1) * B * H2;

    if (lane < bn) {
      const int u = lane;
      const int col = n0 + u;
      const float kappa = smem_par[1 * MAX_BN + u];
      const float recover = smem_par[2 * MAX_BN + u];
      const float ks = smem_par[3 * MAX_BN + u];
      const float ky = smem_par[4 * MAX_BN + u];
      const float kb = smem_par[5 * MAX_BN + u];
      const float kn = smem_par[6 * MAX_BN + u];
      const float kbias = smem_par[7 * MAX_BN + u];
      const float rs = smem_par[8 * MAX_BN + u];
      const float ry = smem_par[9 * MAX_BN + u];
      const float rb = smem_par[10 * MAX_BN + u];
      const float rn = smem_par[11 * MAX_BN + u];
      const float rbias = smem_par[12 * MAX_BN + u];
      const float decay = smem_par[13 * MAX_BN + u];
      const float kc = smem_par[14 * MAX_BN + u];
      const float rc = smem_par[15 * MAX_BN + u];
      const float alpha = smem_par[16 * MAX_BN + u];
      const float lam = smem_par[17 * MAX_BN + u];
      const float sig_lam = smem_par[18 * MAX_BN + u];
      const float suppress = smem_par[19 * MAX_BN + u];
      const float sig_lk = smem_par[20 * MAX_BN + u];

      for (int m = warp_id; m < B; m += WS_WARPS) {
        const int idx = m * bn + u;
        const int64_t tidx = (static_cast<int64_t>(m) * T + t) * H + col;
        const int64_t uidx = (static_cast<int64_t>(m) * T + t) * H2 + col;
        const int64_t sidx = static_cast<int64_t>(m) * H + col;

        const float y = to_f32(ld_stream(U + uidx));
        const float b_prev = (t > 0) ? to_f32(ld_stream(U + uidx - H)) : B0[sidx];
        const float c_prev = (t > 0) ? to_f32(ld_stream(CTape + tidx - H)) : C0[sidx];
        const float e_prev = to_f32(ld_stream(ETape + tidx));
        const float gate = to_f32(ld_stream(GTape + tidx));
        const float p = to_f32(ld_stream(Plas + tidx));
        const float ay = to_f32(ld_stream(Expr + tidx));
        const float c_t = to_f32(ld_stream(CTape + tidx));

        const float gy0 = GU ? GU[uidx] : 0.0f;
        const float gbo = GU ? GU[uidx + H] : 0.0f;
        const float gnov0 = GNov ? GNov[tidx] : 0.0f;
        const float gp0 = GP ? GP[tidx] : 0.0f;
        const float gay0 = GAy ? GAy[tidx] : 0.0f;
        const float gwrite = GWr ? GWr[tidx] : 0.0f;
        const float ge_out = GEo ? GEo[tidx] : 0.0f;
        const float gco = GCo ? GCo[tidx] : 0.0f;

        const float gb_new = gbo + smem_carry[0 * MAX_B * MAX_BN + idx];
        const float gen = smem_carry[1 * MAX_B * MAX_BN + idx];
        const float gc_new = smem_carry[2 * MAX_B * MAX_BN + idx] + gco;

        const float diff = ay - b_prev;
        const float nov = fast_tanh(fabsf(diff));
        const float tanh_b = fast_tanh(b_prev);
        const float neff = nov * (1.0f - suppress * c_t);
        const float k_sig = ks * gate + ky * y + kb * tanh_b + kn * neff + kbias + kc * c_t;
        const float r_sig = rs * gate + ry * y + rb * tanh_b + rn * neff + rbias + rc * c_t;
        const float tanh_k = fast_tanh(k_sig);
        const float tanh_r = fast_tanh(r_sig);
        const float exp_k = __expf(0.5f * tanh_k);
        const float exp_r = __expf(0.5f * tanh_r);
        const float write_cost = kappa * exp_k;
        const float recovery_pre = recover * exp_r;
        const float recovery = fminf(fmaxf(recovery_pre, 0.0f), 1.0f);
        const float rc_grad = (recovery_pre >= 0.0f && recovery_pre <= 1.0f) ? 1.0f : 0.0f;
        const float energy_pre = e_prev + recovery * (1.0f - e_prev) - write_cost * p;
        const float ge_pre = gen * ((energy_pre >= 0.0f && energy_pre <= 1.0f) ? 1.0f : 0.0f);
        const float g_bprev_state = gb_new * (1.0f - alpha);
        const float g_eprev_state = ge_pre * (1.0f - recovery);
        float gp = gp0 + gb_new * lam * ay - ge_pre * write_cost;
        const float gay = gay0 + gb_new * lam * p;
        const float g_write_cost = -ge_pre * p;
        const float g_recovery = ge_pre * (1.0f - e_prev);
        const float d_expr_main = gay + gwrite * p;
        gp = gp + gwrite * ay;
        const float g_k = g_write_cost * write_cost * 0.5f * (1.0f - tanh_k * tanh_k);
        const float g_rpre = g_recovery * rc_grad;
        const float g_r = g_rpre * recovery_pre * 0.5f * (1.0f - tanh_r * tanh_r);
        const float g_gate_energy = g_k * ks + g_r * rs;
        const float gy_energy = g_k * ky + g_r * ry;
        const float gb_energy = (g_k * kb + g_r * rb) * (1.0f - tanh_b * tanh_b);
        const float gnov_eff = g_k * kn + g_r * rn;
        const float gc_energy = g_k * kc + g_r * rc;
        const float gate_open = (gate > 0.0f && gate < 1.0f) ? 1.0f : 0.0f;
        const float dgate_pre = (gp * e_prev + g_gate_energy) * (gate_open / 6.0f);
        const float ge_gate = gp * gate;
        const float stress = nov * (1.0f - e_prev);
        const float c_new = decay * c_prev + (1.0f - decay) * stress;
        const float g_c_new = gc_new + gc_energy - gnov_eff * nov * suppress;
        const float g_stress = g_c_new * (1.0f - decay);
        const float g_nov = gnov_eff * (1.0f - suppress * c_new) + g_stress * (1.0f - e_prev);
        const float g_e_prev_cort = -g_stress * nov;
        const float sgn = diff > 0.0f ? 1.0f : (diff < 0.0f ? -1.0f : 0.0f);
        const float d_nov = (gnov0 + g_nov) * (1.0f - nov * nov) * sgn;
        const float d_expr = d_expr_main + d_nov;

        const int64_t didx = static_cast<int64_t>(m) * H2 + col;
        d_cur[didx] = from_f32<op_t>(dgate_pre);
        d_cur[didx + H] = from_f32<op_t>(d_expr);
        st_stream(GUA + uidx, from_f32<out_t>(dgate_pre));
        st_stream(GUA + uidx + H, from_f32<out_t>(d_expr));

        smem_carry[3 * MAX_B * MAX_BN + idx] = gy0 + gy_energy;                 // gyp
        smem_carry[4 * MAX_B * MAX_BN + idx] = g_bprev_state + gb_energy - d_nov; // gbp
        smem_carry[1 * MAX_B * MAX_BN + idx] = g_eprev_state + ge_gate + g_e_prev_cort + ge_out;
        smem_carry[2 * MAX_B * MAX_BN + idx] = g_c_new * decay;

        p_m[0] += gb_new;
        p_m[1] += g_write_cost * exp_k * sig_lk;
        p_m[2] += g_rpre * exp_r * recover * (1.0f - recover);
        p_m[3] += g_k * gate;
        p_m[4] += g_k * y;
        p_m[5] += g_k * tanh_b;
        p_m[6] += g_k * neff;
        p_m[7] += g_k;
        p_m[8] += g_r * gate;
        p_m[9] += g_r * y;
        p_m[10] += g_r * tanh_b;
        p_m[11] += g_r * neff;
        p_m[12] += g_r;
        p_m[13] += g_c_new * (c_prev - stress) * decay * (1.0f - decay);
        p_m[14] += g_k * c_t;
        p_m[15] += g_r * c_t;

        loc_s0 += gb_new * (-b_prev) * alpha * (1.0f - alpha);
        loc_s1 += gb_new * (p * ay) * sig_lam;
        loc_s2 += gnov_eff * nov * (-c_new) * suppress * (1.0f - suppress);
      }
    }

    grid.sync();

    // 8 warps compute adj = DBuf[t & 1] @ Wt[:, n0:n0+bn] using SMEM Wt!
    if (!ws_tensor_product(d_cur, smem_wt, Wt, smem_adj, smem_scal + 24,
                           B, H2, K_smem_2h, bn, n0, -1, tensor_cores)) {
      ws_scalar_product<op_t, MAX_B>(d_cur, smem_wt, Wt, smem_adj, B, H2, K_smem_2h,
                                     bn, n0, -1);
    }
    __syncthreads();

    for (int idx = tid; idx < B * bn; idx += 256) {
      const int m = idx / bn;
      const int u = idx % bn;
      const int col = n0 + u;
      const int64_t tidx = (static_cast<int64_t>(m) * T + t) * H + col;
      const int64_t uidx = (static_cast<int64_t>(m) * T + t) * H2 + col;
      const float y_t = to_f32(ld_stream(U + uidx));
      const float gpre = (smem_carry[3 * MAX_B * MAX_BN + idx] + smem_adj[idx]) * (1.0f - y_t * y_t);
      smem_carry[0 * MAX_B * MAX_BN + idx] = smem_carry[4 * MAX_B * MAX_BN + idx] + gpre;
      st_stream(GWx + tidx, from_f32<out_t>(gpre));
    }
    __syncthreads();
  }

  for (int idx = tid; idx < B * bn; idx += 256) {
    const int m = idx / bn;
    const int col = n0 + (idx % bn);
    GB[static_cast<int64_t>(m) * H + col] = smem_carry[0 * MAX_B * MAX_BN + idx];
    GE[static_cast<int64_t>(m) * H + col] = smem_carry[1 * MAX_B * MAX_BN + idx];
    GC[static_cast<int64_t>(m) * H + col] = smem_carry[2 * MAX_B * MAX_BN + idx];
  }
  __syncthreads();
  // Deterministic 8-warp reduction of p_m[0..15] reusing smem_carry (now free).
  for (int p = 0; p < 16; ++p) {
    if (lane < bn) {
      smem_carry[warp_id * MAX_BN + lane] = p_m[p];
    }
    __syncthreads();
    if (warp_id == 0 && lane < bn) {
      float sum_p = 0.0f;
      #pragma unroll
      for (int w = 0; w < WS_WARPS; ++w) {
        sum_p += smem_carry[w * MAX_BN + lane];
      }
      PAcc[p * H + n0 + lane] = sum_p;
    }
    __syncthreads();
  }
  // Deterministic scalar reduction across tid 0..bn-1 (only threads < bn accumulated loc_s*)
  loc_s0 = warp_sum(loc_s0);
  loc_s1 = warp_sum(loc_s1);
  loc_s2 = warp_sum(loc_s2);
  if (lane == 0) {
    smem_scal[warp_id * 3 + 0] = loc_s0;
    smem_scal[warp_id * 3 + 1] = loc_s1;
    smem_scal[warp_id * 3 + 2] = loc_s2;
  }
  __syncthreads();
  if (tid == 0) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int w = 0; w < 8; ++w) {
      s0 += smem_scal[w * 3 + 0];
      s1 += smem_scal[w * 3 + 1];
      s2 += smem_scal[w * 3 + 2];
    }
    SPart[bid * 3 + 0] = s0;
    SPart[bid * 3 + 1] = s1;
    SPart[bid * 3 + 2] = s2;
  }
}

// ============================================================================
// 3. SMEM Chunk-Parallel LONG Backward (CL = 64, BH = 32 -> 24 KB SMEM/warp!)
//    Zero global transient [B, T, H] buffers!
//    - Kernel A: (B * nh * C) warps compute 9-float 3x3 affine map (M, d) per chunk
//                recomputing (lp, ep, rp) purely inside 24 KB shared memory!
//    - Kernel B: (B * nh) warps propagate (cL, cr, ce) across C chunks in reverse!
//    - Kernel C: (B * nh * C) warps recompute (lp, ep, rp) in 24 KB SMEM and write
//                exact (dw, dp, dpar)!
// ============================================================================
constexpr int LONG_CL = 64;
constexpr int LONG_BH = 32;

template <typename w_t, typename p_t, typename go_t>
__global__ __launch_bounds__(32) void long_bwd_local_cuda_kernel(
    const w_t* __restrict__ W,
    const p_t* __restrict__ P,
    const float* __restrict__ CKPT,   // [B, C, 3, H]
    const go_t* __restrict__ GOUT,    // [B, T, H]
    const float* __restrict__ LR,
    const float* __restrict__ LE,
    const float* __restrict__ LD,
    const float* __restrict__ LS,
    float* __restrict__ M_OUT,        // [B, C, 9, H]
    int T, int H, int C,
    int64_t sw_b, int64_t sw_t, int64_t sw_h,
    int64_t sp_b, int64_t sp_t, int64_t sp_h,
    int64_t sg_b, int64_t sg_t, int64_t sg_h) {

  __shared__ float smem_lp[LONG_CL][LONG_BH];
  __shared__ float smem_ep[LONG_CL][LONG_BH];
  __shared__ float smem_rp[LONG_CL][LONG_BH];

  const int pid = blockIdx.x;
  const int lane = threadIdx.x;
  const int nh = (H + LONG_BH - 1) / LONG_BH;
  const int c = pid % C;
  const int hb = (pid / C) % nh;
  const int b = pid / (C * nh);
  const int h = hb * LONG_BH + lane;
  const bool hm = h < H;

  const float R = fast_sigmoid(LR[0]);
  const float ae = fast_sigmoid(LE[0]);
  const float ar = fast_sigmoid(LD[0]);
  const float S = fast_sigmoid(LS[0]);

  const int64_t ck_base = ((static_cast<int64_t>(b) * C + c) * 3) * H + h;
  float L = hm ? CKPT[ck_base + 0 * H] : 0.0f;
  float e = hm ? CKPT[ck_base + 1 * H] : 0.0f;
  float r = hm ? CKPT[ck_base + 2 * H] : 0.0f;

  const int t0 = c * LONG_CL;
  const int len = min(LONG_CL, max(0, T - t0));
  const w_t* wb = W + b * sw_b + (hm ? h * sw_h : 0);
  const p_t* pb = P + b * sp_b + (hm ? h * sp_h : 0);
  const go_t* gob = GOUT + b * sg_b + (hm ? h * sg_h : 0);

  for (int s = 0; s < len; ++s) {
    smem_lp[s][lane] = L;
    smem_ep[s][lane] = e;
    smem_rp[s][lane] = r;
    const float w = hm ? to_f32(wb[(t0 + s) * sw_t]) : 0.0f;
    const float p = hm ? to_f32(pb[(t0 + s) * sp_t]) : 0.0f;
    const float pe = exact_tanh_long(fabsf(w - e));
    e = ae * e + (1.0f - ae) * w;
    r = ar * r + (1.0f - ar) * (1.0f - pe);
    const float eff = R + (1.0f - R) * S * r;
    L = eff * L + (1.0f - eff) * (p * pe * w);
  }

  float M00 = 1.0f, M10 = 0.0f, M11 = 1.0f, M20 = 0.0f, M21 = 0.0f, M22 = 1.0f;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;

  for (int s = len - 1; s >= 0; --s) {
    const float w = hm ? to_f32(wb[(t0 + s) * sw_t]) : 0.0f;
    const float p = hm ? to_f32(pb[(t0 + s) * sp_t]) : 0.0f;
    const float go = hm ? to_f32(gob[(t0 + s) * sg_t]) : 0.0f;
    const float lp = smem_lp[s][lane];
    const float ep = smem_ep[s][lane];
    const float rp = smem_rp[s][lane];

    const float diff = w - ep;
    const float pe = exact_tanh_long(fabsf(diff));
    const float rt = ar * rp + (1.0f - ar) * (1.0f - pe);
    const float eff = R + (1.0f - R) * S * rt;
    const float u = p * pe * w;
    const float sgn = diff > 0.0f ? 1.0f : (diff < 0.0f ? -1.0f : 0.0f);
    const float alpha_d = (1.0f - pe * pe) * sgn;
    const float k_lr = (1.0f - R) * S * (lp - u);
    const float k_pe_L = (1.0f - eff) * p * w - (1.0f - ar) * k_lr;

    const float m00 = eff;
    const float m10 = ar * k_lr;
    const float m11 = ar;
    const float m20 = -alpha_d * k_pe_L;
    const float m21 = alpha_d * (1.0f - ar);
    const float m22 = ae;

    const float b0 = m00 * go;
    const float b1 = m10 * go;
    const float b2 = m20 * go;

    const float nM00 = m00 * M00;
    const float nd0 = m00 * d0 + b0;

    const float nM10 = m10 * M00 + m11 * M10;
    const float nM11 = m11 * M11;
    const float nd1 = m10 * d0 + m11 * d1 + b1;

    const float nM20 = m20 * M00 + m21 * M10 + m22 * M20;
    const float nM21 = m21 * M11 + m22 * M21;
    const float nM22 = m22 * M22;
    const float nd2 = m20 * d0 + m21 * d1 + m22 * d2 + b2;

    M00 = nM00; M10 = nM10; M11 = nM11; M20 = nM20; M21 = nM21; M22 = nM22;
    d0 = nd0; d1 = nd1; d2 = nd2;
  }

  if (hm) {
    float* mo = M_OUT + ((static_cast<int64_t>(b) * C + c) * 9) * H + h;
    mo[0 * H] = M00; mo[1 * H] = M10; mo[2 * H] = M11;
    mo[3 * H] = M20; mo[4 * H] = M21; mo[5 * H] = M22;
    mo[6 * H] = d0;  mo[7 * H] = d1;  mo[8 * H] = d2;
  }
}

__global__ __launch_bounds__(32) void long_bwd_carry_cuda_kernel(
    const float* __restrict__ M_IN,   // [B, C, 9, H]
    const float* __restrict__ GLF,
    const float* __restrict__ GEF,
    const float* __restrict__ GRF,
    float* __restrict__ CEND,         // [B, C, 3, H]
    float* __restrict__ DL0,
    float* __restrict__ DE0,
    float* __restrict__ DR0,
    int H, int C, bool has_init, bool has_final) {

  const int pid = blockIdx.x;
  const int lane = threadIdx.x;
  const int nh = (H + LONG_BH - 1) / LONG_BH;
  const int hb = pid % nh;
  const int b = pid / nh;
  const int h = hb * LONG_BH + lane;
  if (h >= H) return;

  float cL = has_final ? GLF[static_cast<int64_t>(b) * H + h] : 0.0f;
  float cr = has_final ? GRF[static_cast<int64_t>(b) * H + h] : 0.0f;
  float ce = has_final ? GEF[static_cast<int64_t>(b) * H + h] : 0.0f;

  for (int c = C - 1; c >= 0; --c) {
    float* ce_out = CEND + ((static_cast<int64_t>(b) * C + c) * 3) * H + h;
    ce_out[0 * H] = cL;
    ce_out[1 * H] = cr;
    ce_out[2 * H] = ce;

    const float* mi = M_IN + ((static_cast<int64_t>(b) * C + c) * 9) * H + h;
    const float M00 = mi[0 * H], M10 = mi[1 * H], M11 = mi[2 * H];
    const float M20 = mi[3 * H], M21 = mi[4 * H], M22 = mi[5 * H];
    const float d0 = mi[6 * H], d1 = mi[7 * H], d2 = mi[8 * H];

    const float ncL = M00 * cL + d0;
    const float ncr = M10 * cL + M11 * cr + d1;
    const float nce = M20 * cL + M21 * cr + M22 * ce + d2;
    cL = ncL; cr = ncr; ce = nce;
  }

  if (has_init) {
    DL0[static_cast<int64_t>(b) * H + h] = cL;
    DR0[static_cast<int64_t>(b) * H + h] = cr;
    DE0[static_cast<int64_t>(b) * H + h] = ce;
  }
}

template <typename w_t, typename p_t, typename go_t>
__global__ __launch_bounds__(32) void long_bwd_apply_cuda_kernel(
    const w_t* __restrict__ W,
    const p_t* __restrict__ P,
    const float* __restrict__ CKPT,   // [B, C, 3, H]
    const float* __restrict__ CEND,   // [B, C, 3, H]
    const go_t* __restrict__ GOUT,
    const float* __restrict__ LR,
    const float* __restrict__ LE,
    const float* __restrict__ LD,
    const float* __restrict__ LS,
    w_t* __restrict__ DW,
    p_t* __restrict__ DP,
    float* __restrict__ DPAR,         // [B * nh * C, 4]
    int T, int H, int C,
    int64_t sw_b, int64_t sw_t, int64_t sw_h,
    int64_t sp_b, int64_t sp_t, int64_t sp_h,
    int64_t sg_b, int64_t sg_t, int64_t sg_h) {

  __shared__ float smem_lp[LONG_CL][LONG_BH];
  __shared__ float smem_ep[LONG_CL][LONG_BH];
  __shared__ float smem_rp[LONG_CL][LONG_BH];

  const int pid = blockIdx.x;
  const int lane = threadIdx.x;
  const int nh = (H + LONG_BH - 1) / LONG_BH;
  const int c = pid % C;
  const int hb = (pid / C) % nh;
  const int b = pid / (C * nh);
  const int h = hb * LONG_BH + lane;
  const bool hm = h < H;

  const float R = fast_sigmoid(LR[0]);
  const float ae = fast_sigmoid(LE[0]);
  const float ar = fast_sigmoid(LD[0]);
  const float S = fast_sigmoid(LS[0]);

  const int64_t ck_base = ((static_cast<int64_t>(b) * C + c) * 3) * H + h;
  float L = hm ? CKPT[ck_base + 0 * H] : 0.0f;
  float e = hm ? CKPT[ck_base + 1 * H] : 0.0f;
  float r = hm ? CKPT[ck_base + 2 * H] : 0.0f;

  const int t0 = c * LONG_CL;
  const int len = min(LONG_CL, max(0, T - t0));
  const w_t* wb = W + b * sw_b + (hm ? h * sw_h : 0);
  const p_t* pb = P + b * sp_b + (hm ? h * sp_h : 0);
  const go_t* gob = GOUT + b * sg_b + (hm ? h * sg_h : 0);

  for (int s = 0; s < len; ++s) {
    smem_lp[s][lane] = L;
    smem_ep[s][lane] = e;
    smem_rp[s][lane] = r;
    const float w = hm ? to_f32(wb[(t0 + s) * sw_t]) : 0.0f;
    const float p = hm ? to_f32(pb[(t0 + s) * sp_t]) : 0.0f;
    const float pe = exact_tanh_long(fabsf(w - e));
    e = ae * e + (1.0f - ae) * w;
    r = ar * r + (1.0f - ar) * (1.0f - pe);
    const float eff = R + (1.0f - R) * S * r;
    L = eff * L + (1.0f - eff) * (p * pe * w);
  }

  float cL = hm ? CEND[ck_base + 0 * H] : 0.0f;
  float cr = hm ? CEND[ck_base + 1 * H] : 0.0f;
  float ce = hm ? CEND[ck_base + 2 * H] : 0.0f;
  float gR = 0.0f, gS = 0.0f, gar = 0.0f, gae = 0.0f;

  const int64_t ob_base = static_cast<int64_t>(b) * T * H + h;
  for (int s = len - 1; s >= 0; --s) {
    const int t = t0 + s;
    const float w = hm ? to_f32(wb[t * sw_t]) : 0.0f;
    const float p = hm ? to_f32(pb[t * sp_t]) : 0.0f;
    const float go = hm ? to_f32(gob[t * sg_t]) : 0.0f;
    const float lp = smem_lp[s][lane];
    const float ep = smem_ep[s][lane];
    const float rp = smem_rp[s][lane];

    const float d = w - ep;
    const float pe = exact_tanh_long(fabsf(d));
    const float rt = ar * rp + (1.0f - ar) * (1.0f - pe);
    const float eff = R + (1.0f - R) * S * rt;
    const float u = p * pe * w;
    const float lam = go + cL;
    const float g_eff = lam * (lp - u);
    const float g_u = lam * (1.0f - eff);
    cL = lam * eff;
    gR += g_eff * (1.0f - S * rt);
    gS += g_eff * (1.0f - R) * rt;
    const float lr_v = cr + g_eff * (1.0f - R) * S;
    gar += lr_v * (rp - (1.0f - pe));
    cr = lr_v * ar;
    const float g_pe = g_u * p * w - lr_v * (1.0f - ar);
    const float sgn = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
    const float g_d = g_pe * (1.0f - pe * pe) * sgn;
    gae += ce * (ep - w);
    if (hm) {
      DP[ob_base + static_cast<int64_t>(t) * H] = from_f32<p_t>(g_u * pe * w);
      DW[ob_base + static_cast<int64_t>(t) * H] = from_f32<w_t>(g_u * p * pe + ce * (1.0f - ae) + g_d);
    }
    ce = ce * ae - g_d;
  }

  gR = warp_sum(hm ? gR : 0.0f);
  gae = warp_sum(hm ? gae : 0.0f);
  gar = warp_sum(hm ? gar : 0.0f);
  gS = warp_sum(hm ? gS : 0.0f);
  if (lane == 0) {
    DPAR[pid * 4 + 0] = gR * R * (1.0f - R);
    DPAR[pid * 4 + 1] = gae * ae * (1.0f - ae);
    DPAR[pid * 4 + 2] = gar * ar * (1.0f - ar);
    DPAR[pid * 4 + 3] = gS * S * (1.0f - S);
  }
}

int max_optin_smem(int device) {
  int val = 49152;
  cudaDeviceGetAttribute(&val, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  return val;
}

int num_sms(int device) {
  int val = 1;
  cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, device);
  return val;
}

template <typename KernelT>
bool choose_ws_geometry(KernelT kernel, int device, int H, size_t fixed_smem,
                        size_t elem_bytes, int rows_per_bn, int k_full,
                        int& out_bn, int& out_p, int& out_k_smem, size_t& out_smem,
                        bool tensor_cores) {
  const int sms = num_sms(device);
  const int max_smem = max_optin_smem(device);
  int smem_per_sm = max_smem;
  cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device);
  int coop = 0;
  cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device);
  if (!coop) return false;

  for (int bn_cand : {8, 16, 32}) {
    if (tensor_cores && (rows_per_bn * bn_cand) % WS_MMA_TILE != 0) continue;
    const int p = (H + bn_cand - 1) / bn_cand;
    if (tensor_cores && H % bn_cand != 0) continue;
    if (p > sms * 2) continue;
    const int blocks_per_sm = (p + sms - 1) / sms;
    const int shared_limit = std::min(max_smem, smem_per_sm / blocks_per_sm);
    if (shared_limit <= static_cast<int>(fixed_smem + 256)) continue;
    const size_t budget = static_cast<size_t>(shared_limit) - fixed_smem - 64;
    const size_t k_align = tensor_cores ? WS_MMA_TILE : 8;
    const size_t capacity = budget / (static_cast<size_t>(rows_per_bn * bn_cand) * elem_bytes);
    const int k_cap = static_cast<int>(capacity / k_align * k_align);
    const int k_smem = std::min(k_full, std::max(0, k_cap));
    const size_t w_bytes = ((static_cast<size_t>(rows_per_bn * bn_cand * k_smem) * elem_bytes) + 15u) & ~size_t(15u);
    const size_t total_smem = w_bytes + fixed_smem;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(total_smem)) != cudaSuccess) {
      cudaGetLastError();
      continue;
    }
    int bpsm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, kernel, 256, total_smem) != cudaSuccess) {
      cudaGetLastError();
      continue;
    }
    if (bpsm * sms >= p) {
      out_bn = bn_cand;
      out_p = p;
      out_k_smem = k_smem;
      out_smem = total_smem;
      return true;
    }
  }
  return false;
}

std::string_view ws_tensor_cores_setting() {
  const char* setting = std::getenv("DABSN_CORE_WS_TENSOR_CORES");
  return setting ? std::string_view(setting) : std::string_view{"1"};
}

bool ws_tensor_cores_eligible(int device, int batch, int hidden, at::ScalarType dtype) {
  if (batch < 1
      || hidden % WS_MMA_TILE != 0 || (dtype != at::kHalf && dtype != at::kBFloat16)) {
    return false;
  }
  int major = 0;
  return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess
      && major >= 8;
}

template <typename KernelT>
bool choose_ws_product(KernelT kernel, int device, int b, int h, at::ScalarType dtype,
                       size_t fixed_smem, size_t elem_bytes, int weight_rows, int inner,
                       int& bn, int& blocks, int& pinned_inner, size_t& smem, bool& tensor_cores) {
  const auto setting = ws_tensor_cores_setting();
  tensor_cores = (setting == "1" || setting == "required")
      && ws_tensor_cores_eligible(device, b, h, dtype)
      && choose_ws_geometry(kernel, device, h, fixed_smem + WS_MMA_SCRATCH, elem_bytes,
                            weight_rows, inner, bn, blocks, pinned_inner, smem, true);
  if (setting == "required") return tensor_cores;
  return tensor_cores || choose_ws_geometry(kernel, device, h, fixed_smem, elem_bytes, weight_rows,
                                             inner, bn, blocks, pinned_inner, smem, false);
}

}  // namespace

bool core_ws_supported_cuda(int64_t B, int64_t H, torch::ScalarType op_dtype, int64_t device_idx) {
  if (B < 1 || B > 16 || H < 16) return false;
  if (op_dtype != torch::kBFloat16 && op_dtype != torch::kHalf && op_dtype != torch::kFloat32) {
    return false;
  }
  int coop = 0;
  cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, static_cast<int>(device_idx));
  if (!coop) return false;
  const int sms = num_sms(static_cast<int>(device_idx));
  return ((H + 31) / 32) <= 2 * sms;
}

bool launch_core_ws_fwd_cuda(
    torch::Tensor Wx, torch::Tensor Wgx, torch::Tensor recurrent, torch::Tensor packed,
    torch::Tensor b0, torch::Tensor e0, torch::Tensor c0, torch::Tensor ybuf,
    torch::Tensor U, std::vector<torch::Tensor> tapes, std::vector<torch::Tensor> finals,
    std::vector<torch::Tensor> extras, bool online_extras) {

  c10::cuda::CUDAGuard device_guard(Wx.device());
  const int dev = Wx.get_device();
  const int B = static_cast<int>(Wx.size(0));
  const int T = static_cast<int>(Wx.size(1));
  const int H = static_cast<int>(Wx.size(2));
  if (B < 1 || B > 16) return false;

  int64_t wx_st_b = Wx.stride(0), wx_st_t = Wx.stride(1);
  int64_t wgx_st_b = Wgx.stride(0), wgx_st_t = Wgx.stride(1);

  bool launched = false;
  auto dispatch = [&](auto op_tag, auto tape_tag, auto extra_tag) {
    using op_t = decltype(op_tag);
    using tape_t = decltype(tape_tag);
    constexpr bool EXTRA = decltype(extra_tag)::value;
    constexpr int MAX_B = 16;
    constexpr int MAX_BN = 32;
    auto kernel = core_ws_fwd_kernel<op_t, tape_t, MAX_B, MAX_BN, EXTRA>;
    const size_t fixed_smem = sizeof(float) * (MAX_B * 2 * MAX_BN + 3 * MAX_B * MAX_BN + 21 * MAX_BN);
    int BN = 0, P = 0, K_smem = 0;
    size_t smem = 0;
    bool tensor_cores = false;
    if (!choose_ws_product(kernel, dev, B, H, recurrent.scalar_type(), fixed_smem, sizeof(op_t),
                           2, H, BN, P, K_smem, smem, tensor_cores)) {
      return;
    }

    const tape_t* wx_p = Wx.data_ptr<tape_t>();
    const tape_t* wgx_p = Wgx.data_ptr<tape_t>();
    const op_t* w_p = recurrent.data_ptr<op_t>();
    const float* par_p = packed.data_ptr<float>();
    const float* b0_p = b0.data_ptr<float>();
    const float* e0_p = e0.data_ptr<float>();
    const float* c0_p = c0.data_ptr<float>();
    op_t* ybuf_p = ybuf.data_ptr<op_t>();
    tape_t* u_p = U.data_ptr<tape_t>();
    tape_t* nov_p = tapes[0].data_ptr<tape_t>();
    tape_t* plas_p = tapes[1].data_ptr<tape_t>();
    tape_t* expr_p = tapes[2].data_ptr<tape_t>();
    tape_t* wr_p = tapes[3].data_ptr<tape_t>();
    tape_t* et_p = tapes[4].data_ptr<tape_t>();
    tape_t* ct_p = tapes[5].data_ptr<tape_t>();
    tape_t* gt_p = tapes[6].data_ptr<tape_t>();
    float* fb_p = finals[0].data_ptr<float>();
    float* fe_p = finals[1].data_ptr<float>();
    float* fc_p = finals[2].data_ptr<float>();
    float* bp_p = EXTRA ? extras[0].data_ptr<float>() : nullptr;
    float* cp_p = EXTRA ? extras[1].data_ptr<float>() : nullptr;
    float* gp_p = EXTRA ? extras[2].data_ptr<float>() : nullptr;
    float* ne_p = EXTRA ? extras[3].data_ptr<float>() : nullptr;
    float* wc_p = EXTRA ? extras[4].data_ptr<float>() : nullptr;
    float* rc_p = EXTRA ? extras[5].data_ptr<float>() : nullptr;

    int b_arg = B, t_arg = T, h_arg = H, bn_arg = BN, ks_arg = K_smem;
    void* args[] = {
        &wx_p, &wgx_p, &w_p, &par_p, &b0_p, &e0_p, &c0_p, &ybuf_p,
        &u_p, &nov_p, &plas_p, &expr_p, &wr_p, &et_p, &ct_p, &gt_p,
        &fb_p, &fe_p, &fc_p, &bp_p, &cp_p, &gp_p, &ne_p, &wc_p, &rc_p,
        &b_arg, &t_arg, &h_arg, &bn_arg, &ks_arg,
        &wx_st_b, &wx_st_t, &wgx_st_b, &wgx_st_t, &tensor_cores};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    if (cudaLaunchCooperativeKernel(reinterpret_cast<void*>(kernel), dim3(P), dim3(256),
                                    args, smem, stream) == cudaSuccess) {
      launched = true;
    } else {
      cudaGetLastError();
    }
  };

  auto by_extra = [&](auto op_tag, auto tape_tag) {
    if (online_extras) dispatch(op_tag, tape_tag, std::true_type{});
    else dispatch(op_tag, tape_tag, std::false_type{});
  };
  auto by_tape = [&](auto op_tag) {
    if (U.scalar_type() == torch::kBFloat16) by_extra(op_tag, at::BFloat16{});
    else if (U.scalar_type() == torch::kHalf) by_extra(op_tag, at::Half{});
    else if (U.scalar_type() == torch::kFloat32) by_extra(op_tag, float{});
  };
  if (recurrent.scalar_type() == torch::kBFloat16) by_tape(at::BFloat16{});
  else if (recurrent.scalar_type() == torch::kHalf) by_tape(at::Half{});
  else if (recurrent.scalar_type() == torch::kFloat32) by_tape(float{});
  return launched;
}

bool launch_core_ws_bwd_cuda(
    torch::Tensor U, torch::Tensor e_tape, torch::Tensor c_tape, torch::Tensor s_tape,
    torch::Tensor plasticity, torch::Tensor expression,
    torch::Tensor initial_b, torch::Tensor initial_c,
    std::vector<torch::Tensor> grads_f32, std::vector<bool> flags,
    torch::Tensor recurrent_t, torch::Tensor packed,
    torch::Tensor gb, torch::Tensor ge, torch::Tensor gc,
    torch::Tensor dbuf, torch::Tensor gWx, torch::Tensor gua,
    torch::Tensor pacc, torch::Tensor ssum_out) {

  c10::cuda::CUDAGuard device_guard(U.device());
  const int dev = U.get_device();
  const int B = static_cast<int>(plasticity.size(0));
  const int T = static_cast<int>(plasticity.size(1));
  const int H = static_cast<int>(plasticity.size(2));
  if (B < 1 || B > 16) return false;

  bool launched = false;
  auto dispatch = [&](auto op_tag, auto tape_tag, auto out_tag) {
    using op_t = decltype(op_tag);
    using tape_t = decltype(tape_tag);
    using out_t = decltype(out_tag);
    constexpr int MAX_B = 16;
    constexpr int MAX_BN = 32;
    auto kernel = core_ws_bwd_kernel<op_t, tape_t, out_t, MAX_B, MAX_BN>;
    const size_t fixed_smem = sizeof(float) * (MAX_B * MAX_BN + 5 * MAX_B * MAX_BN + 16 * MAX_BN + 21 * MAX_BN + 24);
    int BN = 0, P = 0, K_smem_2h = 0;
    size_t smem = 0;
    bool tensor_cores = false;
    if (!choose_ws_product(kernel, dev, B, H, recurrent_t.scalar_type(), fixed_smem, sizeof(op_t),
                           1, 2 * H, BN, P, K_smem_2h, smem, tensor_cores)) {
      return;
    }

    auto spart = torch::zeros({P, 3}, U.options().dtype(torch::kFloat32));
    const tape_t* u_p = U.data_ptr<tape_t>();
    const tape_t* et_p = e_tape.data_ptr<tape_t>();
    const tape_t* ct_p = c_tape.data_ptr<tape_t>();
    const tape_t* st_p = s_tape.data_ptr<tape_t>();
    const tape_t* pl_p = plasticity.data_ptr<tape_t>();
    const tape_t* ex_p = expression.data_ptr<tape_t>();
    const float* b0_p = initial_b.data_ptr<float>();
    const float* c0_p = initial_c.data_ptr<float>();
    const float* gu_p = flags[0] ? grads_f32[0].data_ptr<float>() : nullptr;
    const float* gn_p = flags[1] ? grads_f32[1].data_ptr<float>() : nullptr;
    const float* gp_p = flags[2] ? grads_f32[2].data_ptr<float>() : nullptr;
    const float* gay_p = flags[3] ? grads_f32[3].data_ptr<float>() : nullptr;
    const float* gwr_p = flags[4] ? grads_f32[4].data_ptr<float>() : nullptr;
    const float* geo_p = flags[5] ? grads_f32[5].data_ptr<float>() : nullptr;
    const float* gco_p = flags[6] ? grads_f32[6].data_ptr<float>() : nullptr;
    const op_t* wt_p = recurrent_t.data_ptr<op_t>();
    const float* par_p = packed.data_ptr<float>();
    float* gb_p = gb.data_ptr<float>();
    float* ge_p = ge.data_ptr<float>();
    float* gc_p = gc.data_ptr<float>();
    op_t* dbuf_p = dbuf.data_ptr<op_t>();
    out_t* gwx_p = gWx.data_ptr<out_t>();
    out_t* gua_p = gua.data_ptr<out_t>();
    float* pacc_p = pacc.data_ptr<float>();
    float* sp_p = spart.data_ptr<float>();

    int b_arg = B, t_arg = T, h_arg = H, bn_arg = BN, ks_arg = K_smem_2h;
    void* args[] = {
        &u_p, &et_p, &ct_p, &st_p, &pl_p, &ex_p, &b0_p, &c0_p,
        &gu_p, &gn_p, &gp_p, &gay_p, &gwr_p, &geo_p, &gco_p,
        &wt_p, &par_p, &gb_p, &ge_p, &gc_p, &dbuf_p, &gwx_p, &gua_p,
        &pacc_p, &sp_p, &b_arg, &t_arg, &h_arg, &bn_arg, &ks_arg, &tensor_cores};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    if (cudaLaunchCooperativeKernel(reinterpret_cast<void*>(kernel), dim3(P), dim3(256),
                                    args, smem, stream) == cudaSuccess) {
      ssum_out.copy_(spart.sum(0));
      launched = true;
    } else {
      cudaGetLastError();
    }
  };

  auto by_out = [&](auto op_tag, auto tape_tag) {
    if (gWx.scalar_type() == torch::kBFloat16) dispatch(op_tag, tape_tag, at::BFloat16{});
    else if (gWx.scalar_type() == torch::kHalf) dispatch(op_tag, tape_tag, at::Half{});
    else if (gWx.scalar_type() == torch::kFloat32) dispatch(op_tag, tape_tag, float{});
  };
  auto by_tape = [&](auto op_tag) {
    if (U.scalar_type() == torch::kBFloat16) by_out(op_tag, at::BFloat16{});
    else if (U.scalar_type() == torch::kHalf) by_out(op_tag, at::Half{});
    else if (U.scalar_type() == torch::kFloat32) by_out(op_tag, float{});
  };
  if (recurrent_t.scalar_type() == torch::kBFloat16) by_tape(at::BFloat16{});
  else if (recurrent_t.scalar_type() == torch::kHalf) by_tape(at::Half{});
  else if (recurrent_t.scalar_type() == torch::kFloat32) by_tape(float{});
  return launched;
}

std::vector<torch::Tensor> dabsn_long_bwd_cuda(
    torch::Tensor w, torch::Tensor p, torch::Tensor ckpt, torch::Tensor gout,
    torch::Tensor lr, torch::Tensor le, torch::Tensor ld, torch::Tensor ls,
    c10::optional<torch::Tensor> glf, c10::optional<torch::Tensor> gef,
    c10::optional<torch::Tensor> grf, bool has_init) {

  c10::cuda::CUDAGuard device_guard(w.device());
  const int dev = w.get_device();
  const int B = static_cast<int>(w.size(0));
  const int T = static_cast<int>(w.size(1));
  const int H = static_cast<int>(w.size(2));
  const int C = static_cast<int>(ckpt.size(1));
  const int nh = std::max(1, (H + LONG_BH - 1) / LONG_BH);

  auto f_opts = w.options().dtype(torch::kFloat32);
  auto dw = torch::empty({B, T, H}, w.options());
  auto dp = torch::empty({B, T, H}, p.options());
  auto dl0 = torch::empty(has_init ? at::IntArrayRef({B, H}) : at::IntArrayRef({0}), f_opts);
  auto de0 = torch::empty(has_init ? at::IntArrayRef({B, H}) : at::IntArrayRef({0}), f_opts);
  auto dr0 = torch::empty(has_init ? at::IntArrayRef({B, H}) : at::IntArrayRef({0}), f_opts);
  if (B == 0 || T == 0 || H == 0) {
    if (has_init && glf.has_value()) {
      dl0.copy_(*glf); de0.copy_(*gef); dr0.copy_(*grf);
    } else if (has_init) {
      dl0.zero_(); de0.zero_(); dr0.zero_();
    }
    return {dw, dp, dl0, de0, dr0, torch::zeros({4}, f_opts)};
  }

  auto m_buf = torch::empty({B, C, 9, H}, f_opts);
  auto cend = torch::empty({B, C, 3, H}, f_opts);
  auto dpar = torch::empty({B * nh * C, 4}, f_opts);

  auto lr_f = lr.to(torch::kFloat32).reshape({1}).contiguous();
  auto le_f = le.to(torch::kFloat32).reshape({1}).contiguous();
  auto ld_f = ld.to(torch::kFloat32).reshape({1}).contiguous();
  auto ls_f = ls.to(torch::kFloat32).reshape({1}).contiguous();
  ckpt = ckpt.contiguous();

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  const bool has_final = glf.has_value();

  auto launch_typed = [&](auto w_tag, auto p_tag, auto go_tag) {
    using w_t = decltype(w_tag);
    using p_t = decltype(p_tag);
    using go_t = decltype(go_tag);
    long_bwd_local_cuda_kernel<w_t, p_t, go_t><<<B * nh * C, 32, 0, stream>>>(
        w.data_ptr<w_t>(), p.data_ptr<p_t>(), ckpt.data_ptr<float>(), gout.data_ptr<go_t>(),
        lr_f.data_ptr<float>(), le_f.data_ptr<float>(), ld_f.data_ptr<float>(), ls_f.data_ptr<float>(),
        m_buf.data_ptr<float>(), T, H, C,
        w.stride(0), w.stride(1), w.stride(2),
        p.stride(0), p.stride(1), p.stride(2),
        gout.stride(0), gout.stride(1), gout.stride(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    long_bwd_carry_cuda_kernel<<<B * nh, 32, 0, stream>>>(
        m_buf.data_ptr<float>(),
        has_final ? glf->data_ptr<float>() : nullptr,
        has_final ? gef->data_ptr<float>() : nullptr,
        has_final ? grf->data_ptr<float>() : nullptr,
        cend.data_ptr<float>(),
        has_init ? dl0.data_ptr<float>() : nullptr,
        has_init ? de0.data_ptr<float>() : nullptr,
        has_init ? dr0.data_ptr<float>() : nullptr,
        H, C, has_init, has_final);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    long_bwd_apply_cuda_kernel<w_t, p_t, go_t><<<B * nh * C, 32, 0, stream>>>(
        w.data_ptr<w_t>(), p.data_ptr<p_t>(), ckpt.data_ptr<float>(), cend.data_ptr<float>(),
        gout.data_ptr<go_t>(),
        lr_f.data_ptr<float>(), le_f.data_ptr<float>(), ld_f.data_ptr<float>(), ls_f.data_ptr<float>(),
        dw.data_ptr<w_t>(), dp.data_ptr<p_t>(), dpar.data_ptr<float>(),
        T, H, C,
        w.stride(0), w.stride(1), w.stride(2),
        p.stride(0), p.stride(1), p.stride(2),
        gout.stride(0), gout.stride(1), gout.stride(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };

  auto by_go = [&](auto w_tag, auto p_tag) {
    if (gout.scalar_type() == torch::kBFloat16) launch_typed(w_tag, p_tag, at::BFloat16{});
    else if (gout.scalar_type() == torch::kHalf) launch_typed(w_tag, p_tag, at::Half{});
    else launch_typed(w_tag, p_tag, float{});
  };
  auto by_p = [&](auto w_tag) {
    if (p.scalar_type() == torch::kBFloat16) by_go(w_tag, at::BFloat16{});
    else if (p.scalar_type() == torch::kHalf) by_go(w_tag, at::Half{});
    else by_go(w_tag, float{});
  };
  if (gout.scalar_type() != torch::kBFloat16 && gout.scalar_type() != torch::kHalf &&
      gout.scalar_type() != torch::kFloat32) {
    gout = gout.to(torch::kFloat32);
  }
  if (w.scalar_type() == torch::kBFloat16) by_p(at::BFloat16{});
  else if (w.scalar_type() == torch::kHalf) by_p(at::Half{});
  else by_p(float{});

  auto dpar_sum = dpar.reshape({B * nh, C, 4}).sum(at::IntArrayRef({0, 1}));
  return {dw, dp, dl0, de0, dr0, dpar_sum};
}

static bool bmm16_cublas_cuda(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor out,
    bool accumulate,
    double alpha) {
  if (!a.is_cuda() || a.device() != b.device() || a.device() != out.device()) return false;
  if (a.dim() != 3 || b.dim() != 3 || out.dim() != 3) return false;
  if (out.scalar_type() != torch::kFloat32 || !out.is_contiguous()) return false;
  if (a.scalar_type() != b.scalar_type()) return false;

  cudaDataType_t ab_type;
  if (a.scalar_type() == torch::kBFloat16) {
    ab_type = CUDA_R_16BF;
  } else if (a.scalar_type() == torch::kHalf) {
    ab_type = CUDA_R_16F;
  } else {
    return false;
  }

  const int64_t batch = a.size(0);
  const int64_t M = a.size(1);
  const int64_t K = a.size(2);
  const int64_t N = b.size(2);
  if (b.size(0) != batch || b.size(1) != K || out.size(0) != batch || out.size(1) != M || out.size(2) != N) {
    return false;
  }
  if (batch == 0 || M == 0 || N == 0) return true;
  if (K == 0) {
    if (!accumulate) out.zero_();
    return true;
  }

  const int64_t sab = a.stride(0), sam = a.stride(1), sak = a.stride(2);
  const int64_t sbb = b.stride(0), sbk = b.stride(1), sbn = b.stride(2);

  cublasOperation_t opA, opB;
  int64_t lda, ldb;
  if (sak == 1 && (M == 1 || sam >= K)) {
    opA = CUBLAS_OP_N;
    lda = (M == 1) ? std::max<int64_t>(1, K) : sam;
  } else if (sam == 1 && (K == 1 || sak >= M)) {
    opA = CUBLAS_OP_T;
    lda = (K == 1) ? std::max<int64_t>(1, M) : sak;
  } else {
    return false;
  }

  if (sbn == 1 && (K == 1 || sbk >= N)) {
    opB = CUBLAS_OP_N;
    ldb = (K == 1) ? std::max<int64_t>(1, N) : sbk;
  } else if (sbk == 1 && (N == 1 || sbn >= K)) {
    opB = CUBLAS_OP_T;
    ldb = (N == 1) ? std::max<int64_t>(1, K) : sbn;
  } else {
    return false;
  }

  const int64_t ldc = std::max<int64_t>(1, N);
  const int64_t strideC = M * N;
  const float alpha_f = static_cast<float>(alpha);
  const float beta_f = accumulate ? 1.0f : 0.0f;

  c10::cuda::CUDAGuard guard(a.device());
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  cublasStatus_t st = cublasGemmStridedBatchedEx(
      handle,
      opB,
      opA,
      static_cast<int>(N),
      static_cast<int>(M),
      static_cast<int>(K),
      &alpha_f,
      b.data_ptr(),
      ab_type,
      static_cast<int>(ldb),
      static_cast<long long>(sbb),
      a.data_ptr(),
      ab_type,
      static_cast<int>(lda),
      static_cast<long long>(sab),
      &beta_f,
      out.data_ptr<float>(),
      CUDA_R_32F,
      static_cast<int>(ldc),
      static_cast<long long>(strideC),
      static_cast<int>(batch),
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st == CUBLAS_STATUS_SUCCESS;
}

namespace {

template <typename operand_t>
__global__ void prepare_read_query_rows_kernel(
    const float* __restrict__ query, operand_t* __restrict__ operands,
    float* __restrict__ inverse, float* __restrict__ coefficient,
    int64_t T, int64_t H, int64_t stride_b, int64_t stride_t, int64_t stride_h) {
  constexpr int warps = 8;
  __shared__ float norm_partials[warps];
  const int64_t row = blockIdx.x;
  const int64_t input_offset = (row / T) * stride_b + (row % T) * stride_t;
  const int64_t output_offset = row * H;
  float sum = 0.0f;
  for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
    const float value = query[input_offset + h * stride_h];
    operands[output_offset + h] = from_f32<operand_t>(value);
    sum = fmaf(value, value, sum);
  }
  sum = warp_sum(sum);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) norm_partials[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    const float squared = warp_sum(lane < warps ? norm_partials[lane] : 0.0f);
    if (lane == 0) {
      const float norm = sqrtf(squared);
      constexpr float floor = 1.0e-12f;
      const float inv = __fdiv_rn(1.0f, norm < floor ? floor : norm);
      inverse[row] = inv;
      coefficient[row] = norm >= floor ? inv * inv : 0.0f;
    }
  }
}

template <size_t Rank>
using ReadRows = torch::PackedTensorAccessor64<float, Rank, torch::RestrictPtrTraits>;

__global__ void read_query_vjp_kernel(
    ReadRows<3> product, ReadRows<3> query, ReadRows<2> inverse, ReadRows<2> coefficient,
    ReadRows<2> score_sum, const float* __restrict__ scale_ptr, ReadRows<3> out) {
  const int64_t row = blockIdx.x;
  const int64_t b = row / out.size(1);
  const int64_t t = row % out.size(1);
  const float scale = scale_ptr[0];
  const float product_scale = inverse[b][t] * scale;
  const float query_scale = (coefficient[b][t] * score_sum[b][t]) * -scale;
  for (int64_t h = threadIdx.x; h < out.size(2); h += blockDim.x) {
    out[b][t][h] = fmaf(query[b][t][h], query_scale, product[b][t][h] * product_scale);
  }
}

}  // namespace

static std::vector<torch::Tensor> prepare_read_query_rows_cuda(
    const torch::Tensor& query, torch::ScalarType dtype) {
  if (!query.is_cuda() || query.dim() != 3 || query.scalar_type() != torch::kFloat32
      || (dtype != torch::kBFloat16 && dtype != torch::kHalf)) {
    return {};
  }
  const auto B = query.size(0);
  const auto T = query.size(1);
  const auto H = query.size(2);
  if (B == 0 || T == 0 || H == 0 || B * T > std::numeric_limits<int>::max()) return {};
  const c10::cuda::CUDAGuard guard(query.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(query.get_device());
  auto operands = torch::empty({B, T, H}, query.options().dtype(dtype));
  auto inverse = torch::empty({B, T}, query.options());
  auto coefficient = torch::empty_like(inverse);
  const auto strides = query.strides();
  auto run = [&](auto tag) {
    using operand_t = decltype(tag);
    prepare_read_query_rows_kernel<operand_t><<<static_cast<unsigned int>(B * T), 256, 0, stream>>>(
        query.data_ptr<float>(), operands.data_ptr<operand_t>(), inverse.data_ptr<float>(),
        coefficient.data_ptr<float>(), T, H, strides[0], strides[1], strides[2]);
  };
  if (dtype == torch::kBFloat16) run(at::BFloat16{});
  else run(at::Half{});
  return {operands, inverse, coefficient};
}

static bool read_query_vjp_cuda(
    const torch::Tensor& product, const torch::Tensor& query, const torch::Tensor& inverse,
    const torch::Tensor& coefficient, const torch::Tensor& score_sum, const torch::Tensor& scale,
    const torch::Tensor& out) {
  if (!query.is_cuda() || query.dim() != 3) return false;
  for (const auto* tensor : {&product, &query, &inverse, &coefficient, &score_sum, &scale, &out}) {
    if (tensor->device() != query.device() || tensor->scalar_type() != torch::kFloat32) return false;
  }
  const auto B = query.size(0);
  const auto T = query.size(1);
  const auto H = query.size(2);
  const auto rows = query.sizes().slice(0, 2);
  if (product.sizes() != query.sizes() || out.sizes() != query.sizes()
      || inverse.sizes() != rows || coefficient.sizes() != rows || score_sum.sizes() != rows
      || scale.numel() == 0 || B * T > std::numeric_limits<int>::max()) return false;
  if (B == 0 || T == 0 || H == 0) return true;
  const c10::cuda::CUDAGuard guard(query.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(query.get_device());
  read_query_vjp_kernel<<<static_cast<unsigned int>(B * T), 256, 0, stream>>>(
      product.packed_accessor64<float, 3, torch::RestrictPtrTraits>(),
      query.packed_accessor64<float, 3, torch::RestrictPtrTraits>(),
      inverse.packed_accessor64<float, 2, torch::RestrictPtrTraits>(),
      coefficient.packed_accessor64<float, 2, torch::RestrictPtrTraits>(),
      score_sum.packed_accessor64<float, 2, torch::RestrictPtrTraits>(), scale.data_ptr<float>(),
      out.packed_accessor64<float, 3, torch::RestrictPtrTraits>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}

// ============================================================================
// Native C++ stepwise Core forward and reverse.
// Keeps the timestep GEMM and recurrence epilogue on the active CUDA stream.
// Streaming tape accesses preserve L2 space for the recurrent operands.
// Direct pointers serve eager execution and pointer tables serve graph replay.
// ============================================================================
namespace {

constexpr int STEP_BM = 32;
constexpr int STEP_BN = 64;
constexpr int STEP_PARAMETER_ROWS = 21;

__global__ void prepare_step_core_params_kernel(
    const float* __restrict__ raw, float* __restrict__ prepared, int H) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= H) return;
  const float lk = raw[H + h];
  const float loglam = raw[17 * H + h];
  prepared[h] = raw[h];
  prepared[H + h] = fast_softplus(lk);
  prepared[2 * H + h] = fast_sigmoid(raw[2 * H + h]);
  #pragma unroll
  for (int i = 3; i <= 12; ++i) {
    prepared[i * H + h] = raw[i * H + h];
  }
  prepared[13 * H + h] = fast_sigmoid(raw[13 * H + h]);
  prepared[14 * H + h] = raw[14 * H + h];
  prepared[15 * H + h] = raw[15 * H + h];
  prepared[16 * H + h] = fast_sigmoid(raw[16 * H + h]);
  prepared[17 * H + h] = fast_softplus(loglam);
  prepared[18 * H + h] = fast_sigmoid(raw[18 * H + h]);
  prepared[19 * H + h] = fast_sigmoid(loglam);
  prepared[20 * H + h] = fast_sigmoid(lk);
}

torch::Tensor prepare_step_core_params(const torch::Tensor& raw, int H, cudaStream_t stream) {
  auto prepared = torch::empty({STEP_PARAMETER_ROWS, H}, raw.options());
  constexpr int threads = 128;
  prepare_step_core_params_kernel<<<(H + threads - 1) / threads, threads, 0, stream>>>(
      raw.data_ptr<float>(), prepared.data_ptr<float>(), H);
  return prepared;
}

template <int Rows>
__device__ __forceinline__ void load_step_core_params(
    const float* __restrict__ params, float (&tile)[Rows][STEP_BN], int h0, int H) {
  for (int i = threadIdx.x; i < Rows * STEP_BN; i += blockDim.x) {
    const int r = i / STEP_BN;
    const int h = i % STEP_BN;
    if (h0 + h < H) {
      tile[r][h] = params[r * H + h0 + h];
    }
  }
}

inline int dtype_code_of(torch::ScalarType st) {
  if (st == torch::kFloat32) return 0;
  if (st == torch::kBFloat16) return 1;
  if (st == torch::kHalf) return 2;
  return -1;
}

__device__ __forceinline__ float load_any_stream(const void* ptr, int code, int64_t idx) {
  if (!ptr) return 0.0f;
  if (code == 0) return ld_stream(reinterpret_cast<const float*>(ptr) + idx);
  if (code == 1) return to_f32(ld_stream(reinterpret_cast<const at::BFloat16*>(ptr) + idx));
  return to_f32(ld_stream(reinterpret_cast<const at::Half*>(ptr) + idx));
}

__device__ __forceinline__ void store_any_stream(void* ptr, int code, int64_t idx, float val) {
  if (code == 0) {
    st_stream(reinterpret_cast<float*>(ptr) + idx, val);
  } else if (code == 1) {
    st_stream(reinterpret_cast<at::BFloat16*>(ptr) + idx, from_f32<at::BFloat16>(val));
  } else {
    st_stream(reinterpret_cast<at::Half*>(ptr) + idx, from_f32<at::Half>(val));
  }
}

template <typename op_t>
__global__ __launch_bounds__(256) void core_step_fwd_init_cuda_kernel(
    const void* __restrict__ Wx,
    const float* __restrict__ B0,
    op_t* __restrict__ Y0,
    int B, int H, int64_t wx_st_b, int wx_code) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= static_cast<int64_t>(B) * H) return;
  const int m = static_cast<int>(idx / H);
  const int col = static_cast<int>(idx % H);
  const float wx0 = load_any_stream(Wx, wx_code, static_cast<int64_t>(m) * wx_st_b + col);
  Y0[idx] = from_f32<op_t>(fast_tanh(wx0 + B0[idx]));
}

template <typename op_t, bool EXTRA, bool USE_TAB>
__global__ __launch_bounds__(256) void core_step_fwd_cuda_kernel(
    const int64_t* __restrict__ Tab,
    const int32_t* __restrict__ StepBase,
    const float* __restrict__ G,
    const void* __restrict__ Wx_p,
    const void* __restrict__ Wgx_p,
    const float* __restrict__ Params,
    float* __restrict__ Bst,
    float* __restrict__ Est,
    float* __restrict__ Cst,
    op_t* __restrict__ YNext,
    void* __restrict__ U_p,
    void* __restrict__ Nov_p,
    void* __restrict__ Plas_p,
    void* __restrict__ Expr_p,
    void* __restrict__ Write_p,
    void* __restrict__ ETape_p,
    void* __restrict__ CTape_p,
    void* __restrict__ GTape_p,
    float* __restrict__ BPrev_p,
    float* __restrict__ CPrev_p,
    float* __restrict__ GPre_p,
    float* __restrict__ NEff_p,
    float* __restrict__ WCost_p,
    float* __restrict__ Recov_p,
    int B, int T, int H, int t_arg,
    int64_t wx_st, int64_t wgx_st,
    int in_code, int tape_code, int rows) {

  __shared__ float smem_par[19][STEP_BN];

  const int pm = blockIdx.x;
  const int pn = blockIdx.y;
  const int tid = threadIdx.x;
  const int u = tid & 63;
  const int mr = tid >> 6;  // 0..3
  const int col = pn * STEP_BN + u;
  const bool cmask = col < H;

  load_step_core_params(Params, smem_par, pn * STEP_BN, H);
  __syncthreads();
  if (!cmask) return;

  const int t = USE_TAB ? (t_arg + StepBase[0]) : t_arg;
  const void* Wx = USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[0])) : Wx_p;
  const void* Wgx = USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[1])) : Wgx_p;
  void* U = USE_TAB ? reinterpret_cast<void*>(static_cast<uintptr_t>(Tab[2])) : U_p;
  void* Nov = USE_TAB ? reinterpret_cast<void*>(static_cast<uintptr_t>(Tab[3])) : Nov_p;
  void* Plas = USE_TAB ? reinterpret_cast<void*>(static_cast<uintptr_t>(Tab[4])) : Plas_p;
  void* Expr = USE_TAB ? reinterpret_cast<void*>(static_cast<uintptr_t>(Tab[5])) : Expr_p;
  void* Write = USE_TAB ? reinterpret_cast<void*>(static_cast<uintptr_t>(Tab[6])) : Write_p;
  void* ETape = USE_TAB ? reinterpret_cast<void*>(static_cast<uintptr_t>(Tab[7])) : ETape_p;
  void* CTape = USE_TAB ? reinterpret_cast<void*>(static_cast<uintptr_t>(Tab[8])) : CTape_p;
  void* GTape = USE_TAB ? reinterpret_cast<void*>(static_cast<uintptr_t>(Tab[9])) : GTape_p;
  float* BPrev = EXTRA ? (USE_TAB ? reinterpret_cast<float*>(static_cast<uintptr_t>(Tab[10])) : BPrev_p) : nullptr;
  float* CPrev = EXTRA ? (USE_TAB ? reinterpret_cast<float*>(static_cast<uintptr_t>(Tab[11])) : CPrev_p) : nullptr;
  float* GPre = EXTRA ? (USE_TAB ? reinterpret_cast<float*>(static_cast<uintptr_t>(Tab[12])) : GPre_p) : nullptr;
  float* NEff = EXTRA ? (USE_TAB ? reinterpret_cast<float*>(static_cast<uintptr_t>(Tab[13])) : NEff_p) : nullptr;
  float* WCost = EXTRA ? (USE_TAB ? reinterpret_cast<float*>(static_cast<uintptr_t>(Tab[14])) : WCost_p) : nullptr;
  float* Recov = EXTRA ? (USE_TAB ? reinterpret_cast<float*>(static_cast<uintptr_t>(Tab[15])) : Recov_p) : nullptr;

  const float beta = smem_par[0][u];
  const float kappa = smem_par[1][u];
  const float recover = smem_par[2][u];
  const float ks = smem_par[3][u];
  const float ky = smem_par[4][u];
  const float kb = smem_par[5][u];
  const float kn = smem_par[6][u];
  const float kbias = smem_par[7][u];
  const float rs = smem_par[8][u];
  const float ry = smem_par[9][u];
  const float rb = smem_par[10][u];
  const float rn = smem_par[11][u];
  const float rbias = smem_par[12][u];
  const float decay = smem_par[13][u];
  const float kc = smem_par[14][u];
  const float rc = smem_par[15][u];
  const float alpha = smem_par[16][u];
  const float lam = smem_par[17][u];
  const float suppress = smem_par[18][u];

  const int m_end = min(B, (pm + 1) * rows);
  for (int base_m = pm * rows; base_m < m_end; base_m += 4) {
    const int m = base_m + mr;
    if (m >= m_end) continue;

    const int64_t sidx = static_cast<int64_t>(m) * H + col;
    const int64_t row_t = static_cast<int64_t>(m) * T + t;
    const int64_t tidx = row_t * H + col;
    const int64_t uidx = row_t * (2 * H) + col;
    const int64_t gidx = static_cast<int64_t>(m) * (2 * H) + col;

    const float acc_g = G[gidx];
    const float expression = G[gidx + H];
    const float b = Bst[sidx];
    const float e = Est[sidx];
    const float c_prev = Cst[sidx];
    const float wx = load_any_stream(Wx, in_code, row_t * wx_st + col);
    const float wgx = load_any_stream(Wgx, in_code, row_t * wgx_st + col);
    const float y = fast_tanh(wx + b);

    const float gate = fminf(fmaxf(wgx + acc_g + 3.0f, 0.0f), 6.0f) / 6.0f;
    const float novelty = fast_tanh(fabsf(expression - b));
    const float c_new = decay * c_prev + (1.0f - decay) * (novelty * (1.0f - e));
    const float neff = novelty * (1.0f - suppress * c_new);
    const float tb = fast_tanh(b);
    const float k_sig = ks * gate + ky * y + kb * tb + kn * neff + kbias + kc * c_new;
    const float r_sig = rs * gate + ry * y + rb * tb + rn * neff + rbias + rc * c_new;
    const float write_cost = kappa * __expf(0.5f * fast_tanh(k_sig));
    const float recovery = fminf(fmaxf(recover * __expf(0.5f * fast_tanh(r_sig)), 0.0f), 1.0f);
    const float plast = gate * e;
    const float write = plast * expression;
    const float nb = (1.0f - alpha) * b + beta + lam * write;
    const float ne = fminf(fmaxf(e + recovery * (1.0f - e) - write_cost * plast, 0.0f), 1.0f);

    store_any_stream(U, tape_code, uidx, y);
    store_any_stream(U, tape_code, uidx + H, nb);
    store_any_stream(Nov, tape_code, tidx, novelty);
    store_any_stream(Plas, tape_code, tidx, plast);
    store_any_stream(Expr, tape_code, tidx, expression);
    store_any_stream(Write, tape_code, tidx, write);
    store_any_stream(ETape, tape_code, tidx, e);
    store_any_stream(CTape, tape_code, tidx, c_new);
    store_any_stream(GTape, tape_code, tidx, gate);
    if constexpr (EXTRA) {
      st_stream(BPrev + tidx, b);
      st_stream(CPrev + tidx, c_prev);
      st_stream(GPre + tidx, gate * 6.0f - 3.0f);
      st_stream(NEff + tidx, neff);
      st_stream(WCost + tidx, write_cost);
      st_stream(Recov + tidx, recovery);
    }
    Bst[sidx] = nb;
    Est[sidx] = ne;
    Cst[sidx] = c_new;
    if (t + 1 < T) {
      const float wx1 = load_any_stream(Wx, in_code, (row_t + 1) * wx_st + col);
      YNext[sidx] = from_f32<op_t>(fast_tanh(wx1 + nb));
    }
  }
}

struct GradCodes7 {
  int c[7];
};

template <typename op_t, bool FINISH, bool USE_TAB>
__global__ __launch_bounds__(256) void core_step_bwd_cuda_kernel(
    const int64_t* __restrict__ Tab,
    const int32_t* __restrict__ StepBase,
    const void* __restrict__ U_p,
    const void* __restrict__ ETape_p,
    const void* __restrict__ CTape_p,
    const void* __restrict__ GTape_p,
    const void* __restrict__ Plas_p,
    const void* __restrict__ Expr_p,
    const float* __restrict__ B0_p,
    const float* __restrict__ C0_p,
    const void* __restrict__ GU_p,
    const void* __restrict__ GNov_p,
    const void* __restrict__ GP_p,
    const void* __restrict__ GAy_p,
    const void* __restrict__ GWr_p,
    const void* __restrict__ GEo_p,
    const void* __restrict__ GCo_p,
    const float* __restrict__ Params,
    float* __restrict__ GB,
    float* __restrict__ GE,
    float* __restrict__ GC,
    float* __restrict__ GYP,
    float* __restrict__ GBP,
    const float* __restrict__ Adj,
    op_t* __restrict__ DOut,
    void* __restrict__ GWx_p,
    void* __restrict__ GWgx_p,
    void* __restrict__ Day_p,
    float* __restrict__ PPart,
    float* __restrict__ SPart,
    int B, int T, int H, int i_arg, int nu, int64_t gua_st,
    int tape_code, int out_code, GradCodes7 gcodes, int rows) {

  __shared__ float smem_par[STEP_PARAMETER_ROWS][STEP_BN];
  __shared__ float smem_p[16][3][STEP_BN];
  __shared__ float smem_s[8][3];

  const int pm = blockIdx.x;
  const int pn = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int u = tid & 63;
  const int mr = tid >> 6;  // 0..3
  const int col = pn * STEP_BN + u;
  const bool cmask = col < H;

  load_step_core_params(Params, smem_par, pn * STEP_BN, H);
  __syncthreads();

  const int step_i = USE_TAB ? (i_arg + StepBase[0]) : i_arg;
  const int t = T - 1 - step_i;

  const void* U = USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[0])) : U_p;
  const void* ETape = USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[1])) : ETape_p;
  const void* CTape = USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[2])) : CTape_p;
  const void* GTape = USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[3])) : GTape_p;
  const void* Plas = USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[4])) : Plas_p;
  const void* Expr = USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[5])) : Expr_p;
  const float* B0 = USE_TAB ? reinterpret_cast<const float*>(static_cast<uintptr_t>(Tab[6])) : B0_p;
  const float* C0 = USE_TAB ? reinterpret_cast<const float*>(static_cast<uintptr_t>(Tab[7])) : C0_p;
  const void* GU = (gcodes.c[0] >= 0) ? (USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[8])) : GU_p) : nullptr;
  const void* GNov = (gcodes.c[1] >= 0) ? (USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[9])) : GNov_p) : nullptr;
  const void* GP = (gcodes.c[2] >= 0) ? (USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[10])) : GP_p) : nullptr;
  const void* GAy = (gcodes.c[3] >= 0) ? (USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[11])) : GAy_p) : nullptr;
  const void* GWr = (gcodes.c[4] >= 0) ? (USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[12])) : GWr_p) : nullptr;
  const void* GEo = (gcodes.c[5] >= 0) ? (USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[13])) : GEo_p) : nullptr;
  const void* GCo = (gcodes.c[6] >= 0) ? (USE_TAB ? reinterpret_cast<const void*>(static_cast<uintptr_t>(Tab[14])) : GCo_p) : nullptr;
  void* GWx = USE_TAB ? reinterpret_cast<void*>(static_cast<uintptr_t>(Tab[15])) : GWx_p;
  void* GWgx = USE_TAB ? reinterpret_cast<void*>(static_cast<uintptr_t>(Tab[16])) : GWgx_p;
  void* Day = USE_TAB ? reinterpret_cast<void*>(static_cast<uintptr_t>(Tab[17])) : Day_p;

  float p_acc[16];
  #pragma unroll
  for (int p = 0; p < 16; ++p) p_acc[p] = 0.0f;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;

  if (cmask) {
    const float kappa = smem_par[1][u];
    const float recover = smem_par[2][u];
    const float ks = smem_par[3][u];
    const float ky = smem_par[4][u];
    const float kb = smem_par[5][u];
    const float kn = smem_par[6][u];
    const float kbias = smem_par[7][u];
    const float rs = smem_par[8][u];
    const float ry = smem_par[9][u];
    const float rb = smem_par[10][u];
    const float rn = smem_par[11][u];
    const float rbias = smem_par[12][u];
    const float decay = smem_par[13][u];
    const float kc = smem_par[14][u];
    const float rc = smem_par[15][u];
    const float alpha = smem_par[16][u];
    const float lam = smem_par[17][u];
    const float sig_lam = smem_par[19][u];
    const float suppress = smem_par[18][u];
    const float sig_lk = smem_par[20][u];
    const int H2 = 2 * H;

    const int m_end = min(B, (pm + 1) * rows);
    for (int base_m = pm * rows; base_m < m_end; base_m += 4) {
      const int m = base_m + mr;
      if (m >= m_end) continue;

      const int64_t sidx = static_cast<int64_t>(m) * H + col;
      const int64_t row_t = static_cast<int64_t>(m) * T + t;
      const int64_t tidx = row_t * H + col;
      const int64_t uidx = row_t * H2 + col;

      float gb;
      if constexpr (FINISH) {
        const float y1 = load_any_stream(U, tape_code, (row_t + 1) * H2 + col);
        const float gpre = (GYP[sidx] + Adj[sidx]) * (1.0f - y1 * y1);
        gb = GBP[sidx] + gpre;
        store_any_stream(GWx, out_code, (row_t + 1) * H + col, gpre);
      } else {
        gb = GB[sidx];
      }
      const float ge_in = GE[sidx];
      const float gc_in = GC[sidx];

      const float y = load_any_stream(U, tape_code, uidx);
      const float b_prev = (t > 0) ? load_any_stream(U, tape_code, uidx - H) : B0[sidx];
      const float c_prev = (t > 0) ? load_any_stream(CTape, tape_code, tidx - H) : C0[sidx];
      const float e_prev = load_any_stream(ETape, tape_code, tidx);
      const float gate = load_any_stream(GTape, tape_code, tidx);
      const float p = load_any_stream(Plas, tape_code, tidx);
      const float ay = load_any_stream(Expr, tape_code, tidx);
      const float c_t = load_any_stream(CTape, tape_code, tidx);

      const float gy0 = GU ? load_any_stream(GU, gcodes.c[0], uidx) : 0.0f;
      const float gbo = GU ? load_any_stream(GU, gcodes.c[0], uidx + H) : 0.0f;
      const float gnov0 = GNov ? load_any_stream(GNov, gcodes.c[1], tidx) : 0.0f;
      const float gp0 = GP ? load_any_stream(GP, gcodes.c[2], tidx) : 0.0f;
      const float gay0 = GAy ? load_any_stream(GAy, gcodes.c[3], tidx) : 0.0f;
      const float gwrite = GWr ? load_any_stream(GWr, gcodes.c[4], tidx) : 0.0f;
      const float ge_out = GEo ? load_any_stream(GEo, gcodes.c[5], tidx) : 0.0f;
      const float gco = GCo ? load_any_stream(GCo, gcodes.c[6], tidx) : 0.0f;

      const float gb_new = gbo + gb;
      const float gen = ge_in;
      const float gc_new = gc_in + gco;

      const float diff = ay - b_prev;
      const float nov = fast_tanh(fabsf(diff));
      const float tanh_b = fast_tanh(b_prev);
      const float neff = nov * (1.0f - suppress * c_t);
      const float k_sig = ks * gate + ky * y + kb * tanh_b + kn * neff + kbias + kc * c_t;
      const float r_sig = rs * gate + ry * y + rb * tanh_b + rn * neff + rbias + rc * c_t;
      const float tanh_k = fast_tanh(k_sig);
      const float tanh_r = fast_tanh(r_sig);
      const float exp_k = __expf(0.5f * tanh_k);
      const float exp_r = __expf(0.5f * tanh_r);
      const float write_cost = kappa * exp_k;
      const float recovery_pre = recover * exp_r;
      const float recovery = fminf(fmaxf(recovery_pre, 0.0f), 1.0f);
      const float rc_grad = (recovery_pre >= 0.0f && recovery_pre <= 1.0f) ? 1.0f : 0.0f;
      const float energy_pre = e_prev + recovery * (1.0f - e_prev) - write_cost * p;
      const float ge_pre = gen * ((energy_pre >= 0.0f && energy_pre <= 1.0f) ? 1.0f : 0.0f);
      const float g_bprev_state = gb_new * (1.0f - alpha);
      const float g_eprev_state = ge_pre * (1.0f - recovery);
      float gp = gp0 + gb_new * lam * ay - ge_pre * write_cost;
      const float gay = gay0 + gb_new * lam * p;
      const float g_write_cost = -ge_pre * p;
      const float g_recovery = ge_pre * (1.0f - e_prev);
      const float d_expr_main = gay + gwrite * p;
      gp = gp + gwrite * ay;
      const float g_k = g_write_cost * write_cost * 0.5f * (1.0f - tanh_k * tanh_k);
      const float g_rpre = g_recovery * rc_grad;
      const float g_r = g_rpre * recovery_pre * 0.5f * (1.0f - tanh_r * tanh_r);
      const float g_gate_energy = g_k * ks + g_r * rs;
      const float gy_energy = g_k * ky + g_r * ry;
      const float gb_energy = (g_k * kb + g_r * rb) * (1.0f - tanh_b * tanh_b);
      const float gnov_eff = g_k * kn + g_r * rn;
      const float gc_energy = g_k * kc + g_r * rc;
      const float gate_open = (gate > 0.0f && gate < 1.0f) ? 1.0f : 0.0f;
      const float dgate_pre = (gp * e_prev + g_gate_energy) * (gate_open / 6.0f);
      const float ge_gate = gp * gate;
      const float stress = nov * (1.0f - e_prev);
      const float c_new = decay * c_prev + (1.0f - decay) * stress;
      const float g_c_new = gc_new + gc_energy - gnov_eff * nov * suppress;
      const float g_stress = g_c_new * (1.0f - decay);
      const float g_nov = gnov_eff * (1.0f - suppress * c_new) + g_stress * (1.0f - e_prev);
      const float g_e_prev_cort = -g_stress * nov;
      const float sgn = diff > 0.0f ? 1.0f : (diff < 0.0f ? -1.0f : 0.0f);
      const float d_nov = (gnov0 + g_nov) * (1.0f - nov * nov) * sgn;
      const float d_expr = d_expr_main + d_nov;

      const int64_t gidx = row_t * gua_st + col;
      const int64_t didx = static_cast<int64_t>(m) * H2 + col;
      DOut[didx] = from_f32<op_t>(dgate_pre);
      DOut[didx + H] = from_f32<op_t>(d_expr);
      store_any_stream(GWgx, out_code, gidx, dgate_pre);
      store_any_stream(Day, out_code, gidx, d_expr);
      GYP[sidx] = gy0 + gy_energy;
      GBP[sidx] = g_bprev_state + gb_energy - d_nov;
      GE[sidx] = g_eprev_state + ge_gate + g_e_prev_cort + ge_out;
      GC[sidx] = g_c_new * decay;

      p_acc[0] += gb_new;
      p_acc[1] += g_write_cost * exp_k * sig_lk;
      p_acc[2] += g_rpre * exp_r * recover * (1.0f - recover);
      p_acc[3] += g_k * gate;
      p_acc[4] += g_k * y;
      p_acc[5] += g_k * tanh_b;
      p_acc[6] += g_k * neff;
      p_acc[7] += g_k;
      p_acc[8] += g_r * gate;
      p_acc[9] += g_r * y;
      p_acc[10] += g_r * tanh_b;
      p_acc[11] += g_r * neff;
      p_acc[12] += g_r;
      p_acc[13] += g_c_new * (c_prev - stress) * decay * (1.0f - decay);
      p_acc[14] += g_k * c_t;
      p_acc[15] += g_r * c_t;

      s0 += gb_new * (-b_prev) * alpha * (1.0f - alpha);
      s1 += gb_new * (p * ay) * sig_lam;
      s2 += gnov_eff * nov * (-c_new) * suppress * (1.0f - suppress);
    }
  }

  if (mr > 0) {
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
      smem_p[p][mr - 1][u] = p_acc[p];
    }
  }

  // Deterministic warp + block reduction of s0, s1, s2 so only tid == 0 touches SPart.
  s0 = warp_sum(s0);
  s1 = warp_sum(s1);
  s2 = warp_sum(s2);
  if (lane == 0) {
    smem_s[warp_id][0] = s0;
    smem_s[warp_id][1] = s1;
    smem_s[warp_id][2] = s2;
  }
  __syncthreads();
  if (mr == 0 && cmask) {
    float* ppart_base = PPart + static_cast<int64_t>(pm) * 16 * H + col;
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
      const float sum_p = p_acc[p] + smem_p[p][0][u] + smem_p[p][1][u] + smem_p[p][2][u];
      ppart_base[p * H] += sum_p;
    }
  }
  if (tid == 0) {
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      tot0 += smem_s[w][0];
      tot1 += smem_s[w][1];
      tot2 += smem_s[w][2];
    }
    float* sp = SPart + (pm * nu + pn) * 3;
    sp[0] += tot0;
    sp[1] += tot1;
    sp[2] += tot2;
  }
}

__global__ __launch_bounds__(256) void core_step_bwd_finish0_cuda_kernel(
    const void* __restrict__ U,
    const float* __restrict__ GYP,
    const float* __restrict__ GBP,
    const float* __restrict__ Adj,
    float* __restrict__ GB,
    void* __restrict__ GWx,
    int B, int T, int H, int tape_code, int out_code) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= static_cast<int64_t>(B) * H) return;
  const int m = static_cast<int>(idx / H);
  const int col = static_cast<int>(idx % H);
  const float y0 = load_any_stream(U, tape_code, static_cast<int64_t>(m) * T * (2 * H) + col);
  const float gpre = (GYP[idx] + Adj[idx]) * (1.0f - y0 * y0);
  GB[idx] = GBP[idx] + gpre;
  store_any_stream(GWx, out_code, static_cast<int64_t>(m) * T * H + col, gpre);
}

inline bool cublas_step_gemm_f32(
    cublasHandle_t handle,
    cublasOperation_t opA,
    cublasOperation_t opB,
    int M_cm, int N_cm, int K_cm,
    const void* A, int lda,
    const void* B, int ldb,
    float* C, int ldc,
    torch::ScalarType op_dtype,
    bool allow_tf32,
    int sm_major) {
  const float one = 1.0f;
  const float zero = 0.0f;
  cudaDataType_t ab_type;
  cublasComputeType_t compute_type;
  cublasGemmAlgo_t algo;
  if (op_dtype == torch::kBFloat16) {
    ab_type = CUDA_R_16BF;
    compute_type = CUBLAS_COMPUTE_32F;
    algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  } else if (op_dtype == torch::kHalf) {
    ab_type = CUDA_R_16F;
    compute_type = CUBLAS_COMPUTE_32F;
    algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  } else if (op_dtype == torch::kFloat32) {
    ab_type = CUDA_R_32F;
    if (allow_tf32 && sm_major >= 8) {
      compute_type = CUBLAS_COMPUTE_32F_FAST_TF32;
      algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    } else {
#ifdef CUBLAS_COMPUTE_32F_PEDANTIC
      compute_type = CUBLAS_COMPUTE_32F_PEDANTIC;
#else
      compute_type = CUBLAS_COMPUTE_32F;
#endif
      algo = CUBLAS_GEMM_DEFAULT;
    }
  } else {
    return false;
  }
  return cublasGemmEx(
             handle, opA, opB, M_cm, N_cm, K_cm,
             &one, A, ab_type, lda, B, ab_type, ldb,
             &zero, C, CUDA_R_32F, ldc,
             compute_type, algo) == CUBLAS_STATUS_SUCCESS;
}

}  // namespace

// Non-BLAS weights are always [outputs, inputs], including in reverse.
// 1 = GEMV, 2 = pipelined FP32 GEMV, 4/8/16 = packed MMA warp count.
static bool step_product(int mode, const void* x, const void* w, float* out,
                         int b, int k, int n, torch::ScalarType dtype, cudaStream_t stream) {
  if (dtype == torch::kFloat32 && (mode == 1 || mode == 2))
    return launch_recurrent_fp32(static_cast<const float*>(x), static_cast<const float*>(w),
                                 out, b, k, n, stream, mode == 2) == 0;
  if (dtype != torch::kHalf && dtype != torch::kBFloat16) return false;
  if (mode == 1)
    return dtype == torch::kHalf
        ? dabsn_gemv::launch16<__half2>(x, w, out, b, k, n, stream) == 0
        : dabsn_gemv::launch16<__nv_bfloat162>(x, w, out, b, k, n, stream) == 0;
  return dabsn_mma::launch(static_cast<const unsigned*>(x), static_cast<const unsigned*>(w),
                            out, b, k, n, mode, dtype == torch::kBFloat16, stream) == 0;
}

static bool launch_core_stepwise_fwd_tab_cuda(
    torch::Tensor tab, torch::Tensor step_base, torch::Tensor g,
    torch::Tensor packed, std::vector<torch::Tensor> st,
    std::vector<torch::Tensor> ybuf, torch::Tensor recurrent,
    int64_t B_i, int64_t T_i, int64_t H_i, int64_t count_i,
    int64_t wx_st, int64_t wgx_st,
    torch::ScalarType in_dtype, torch::ScalarType tape_dtype,
    bool online_extras, bool allow_tf32, int product, int rows) {
  if (rows != 4 && rows != 8 && rows != 16 && rows != STEP_BM) return false;
  const int B = static_cast<int>(B_i);
  const int T = static_cast<int>(T_i);
  const int H = static_cast<int>(H_i);
  const int count = static_cast<int>(count_i);
  if (B <= 0 || T <= 0 || H <= 0 || count <= 0) return true;
  const int in_code = dtype_code_of(in_dtype);
  const int tape_code = dtype_code_of(tape_dtype);
  const auto op_dtype = recurrent.scalar_type();
  if (in_code < 0 || tape_code < 0 || !recurrent.is_contiguous()) return false;

  c10::cuda::CUDAGuard guard(recurrent.device());
  const int dev = recurrent.get_device();
  int sm_major = 8;
  cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  dim3 grid((B + rows - 1) / rows, (H + STEP_BN - 1) / STEP_BN);

  bool ok = true;
  auto run_typed = [&](auto op_tag, auto extra_tag) {
    using op_t = decltype(op_tag);
    constexpr bool EXTRA = decltype(extra_tag)::value;
    const int64_t* tab_p = tab.data_ptr<int64_t>();
    const int32_t* sb_p = step_base.data_ptr<int32_t>();
    float* g_p = g.data_ptr<float>();
    const auto prepared = prepare_step_core_params(packed, H, stream);
    const float* par_p = prepared.data_ptr<float>();
    float* bst_p = st[0].data_ptr<float>();
    float* est_p = st[1].data_ptr<float>();
    float* cst_p = st[2].data_ptr<float>();
    const void* w_p = recurrent.data_ptr();
    for (int s = 0; s < count; ++s) {
      const op_t* y_in = ybuf[s & 1].data_ptr<op_t>();
      op_t* y_out = ybuf[(s + 1) & 1].data_ptr<op_t>();
      // g [B, 2*H] = y_in [B, H] @ recurrent^T [H, 2*H]
      if (product) {
        if (!step_product(product, y_in, w_p, g_p, B, H, 2 * H, op_dtype, stream)) {
          ok = false;
          return;
        }
      } else if (!cublas_step_gemm_f32(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                2 * H, B, H, w_p, H, y_in, H, g_p, 2 * H,
                                op_dtype, allow_tf32, sm_major)) {
        ok = false;
        return;
      }
      core_step_fwd_cuda_kernel<op_t, EXTRA, true><<<grid, 256, 0, stream>>>(
          tab_p, sb_p, g_p, nullptr, nullptr, par_p, bst_p, est_p, cst_p, y_out,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          B, T, H, s, wx_st, wgx_st, in_code, tape_code, rows);
    }
  };
  auto by_extra = [&](auto op_tag) {
    if (online_extras) run_typed(op_tag, std::true_type{});
    else run_typed(op_tag, std::false_type{});
  };
  if (op_dtype == torch::kBFloat16) by_extra(at::BFloat16{});
  else if (op_dtype == torch::kHalf) by_extra(at::Half{});
  else if (op_dtype == torch::kFloat32) by_extra(float{});
  else return false;
  return ok;
}

static bool launch_core_stepwise_fwd_cuda(
    torch::Tensor Wx, torch::Tensor Wgx, int64_t wx_st, int64_t wgx_st,
    torch::Tensor recurrent, torch::Tensor packed,
    torch::Tensor b0, torch::Tensor e0, torch::Tensor c0,
    torch::Tensor U, std::vector<torch::Tensor> tapes,
    std::vector<torch::Tensor> finals, std::vector<torch::Tensor> extras,
    bool online_extras, bool allow_tf32) {
  const int B = static_cast<int>(Wx.size(0));
  const int T = static_cast<int>(Wx.size(1));
  const int H = static_cast<int>(Wx.size(2));
  if (B <= 0 || T <= 0 || H <= 0) {
    if (B > 0 && H > 0) {
      finals[0].copy_(b0); finals[1].copy_(e0); finals[2].copy_(c0);
    }
    return true;
  }
  if (Wgx.scalar_type() != Wx.scalar_type()) {
    Wgx = Wgx.to(Wx.scalar_type()).contiguous();
    wgx_st = H;
  }
  const int in_code = dtype_code_of(Wx.scalar_type());
  const int tape_code = dtype_code_of(U.scalar_type());
  const auto op_dtype = recurrent.scalar_type();
  if (in_code < 0 || tape_code < 0) return false;
  if (!recurrent.is_contiguous()) recurrent = recurrent.contiguous();

  c10::cuda::CUDAGuard guard(Wx.device());
  const int dev = Wx.get_device();
  int sm_major = 8;
  cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

  finals[0].copy_(b0);
  finals[1].copy_(e0);
  finals[2].copy_(c0);
  auto ybuf0 = torch::empty({B, H}, Wx.options().dtype(op_dtype));
  auto ybuf1 = torch::empty({B, H}, Wx.options().dtype(op_dtype));
  auto g = torch::empty({B, 2 * H}, Wx.options().dtype(torch::kFloat32));

  dim3 grid((B + STEP_BM - 1) / STEP_BM, (H + STEP_BN - 1) / STEP_BN);
  const int init_blocks = static_cast<int>((static_cast<int64_t>(B) * H + 255) / 256);

  bool ok = true;
  auto run_typed = [&](auto op_tag, auto extra_tag) {
    using op_t = decltype(op_tag);
    constexpr bool EXTRA = decltype(extra_tag)::value;
    core_step_fwd_init_cuda_kernel<op_t><<<init_blocks, 256, 0, stream>>>(
        Wx.data_ptr(), finals[0].data_ptr<float>(), ybuf0.data_ptr<op_t>(),
        B, H, Wx.stride(0), in_code);
    op_t* yb[2] = {ybuf0.data_ptr<op_t>(), ybuf1.data_ptr<op_t>()};
    float* g_p = g.data_ptr<float>();
    const void* w_p = recurrent.data_ptr();
    const auto prepared = prepare_step_core_params(packed, H, stream);
    const float* par_p = prepared.data_ptr<float>();
    float* bst_p = finals[0].data_ptr<float>();
    float* est_p = finals[1].data_ptr<float>();
    float* cst_p = finals[2].data_ptr<float>();
    float* bp_p = EXTRA ? extras[0].data_ptr<float>() : nullptr;
    float* cp_p = EXTRA ? extras[1].data_ptr<float>() : nullptr;
    float* gp_p = EXTRA ? extras[2].data_ptr<float>() : nullptr;
    float* ne_p = EXTRA ? extras[3].data_ptr<float>() : nullptr;
    float* wc_p = EXTRA ? extras[4].data_ptr<float>() : nullptr;
    float* rc_p = EXTRA ? extras[5].data_ptr<float>() : nullptr;
    for (int t = 0; t < T; ++t) {
      if (!cublas_step_gemm_f32(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                2 * H, B, H, w_p, H, yb[t & 1], H, g_p, 2 * H,
                                op_dtype, allow_tf32, sm_major)) {
        ok = false;
        return;
      }
      core_step_fwd_cuda_kernel<op_t, EXTRA, false><<<grid, 256, 0, stream>>>(
          nullptr, nullptr, g_p, Wx.data_ptr(), Wgx.data_ptr(), par_p,
          bst_p, est_p, cst_p, yb[(t + 1) & 1],
          U.data_ptr(), tapes[0].data_ptr(), tapes[1].data_ptr(), tapes[2].data_ptr(),
          tapes[3].data_ptr(), tapes[4].data_ptr(), tapes[5].data_ptr(), tapes[6].data_ptr(),
          bp_p, cp_p, gp_p, ne_p, wc_p, rc_p,
          B, T, H, t, wx_st, wgx_st, in_code, tape_code, STEP_BM);
    }
  };
  auto by_extra = [&](auto op_tag) {
    if (online_extras) run_typed(op_tag, std::true_type{});
    else run_typed(op_tag, std::false_type{});
  };
  if (op_dtype == torch::kBFloat16) by_extra(at::BFloat16{});
  else if (op_dtype == torch::kHalf) by_extra(at::Half{});
  else if (op_dtype == torch::kFloat32) by_extra(float{});
  else return false;
  return ok;
}

static bool launch_core_stepwise_bwd_tab_cuda(
    torch::Tensor tab, torch::Tensor step_base, torch::Tensor packed,
    std::vector<torch::Tensor> g3, torch::Tensor gyp, torch::Tensor gbp,
    torch::Tensor adj, torch::Tensor dout, torch::Tensor ppart, torch::Tensor spart,
    torch::Tensor recurrent,
    int64_t B_i, int64_t T_i, int64_t H_i, int64_t count_i, int64_t nu_i, int64_t gua_st,
    torch::ScalarType tape_dtype, torch::ScalarType out_dtype,
    std::vector<int64_t> grad_codes, bool finish_all, bool allow_tf32, int product, int rows) {
  if (rows != 4 && rows != 8 && rows != 16 && rows != STEP_BM) return false;
  const int B = static_cast<int>(B_i);
  const int T = static_cast<int>(T_i);
  const int H = static_cast<int>(H_i);
  const int count = static_cast<int>(count_i);
  const int nu = static_cast<int>(nu_i);
  if (B <= 0 || T <= 0 || H <= 0 || count <= 0) return true;
  const int tape_code = dtype_code_of(tape_dtype);
  const int out_code = dtype_code_of(out_dtype);
  const auto op_dtype = recurrent.scalar_type();
  if (tape_code < 0 || out_code < 0 || !recurrent.is_contiguous() || grad_codes.size() != 7) {
    return false;
  }
  GradCodes7 gc;
  for (int k = 0; k < 7; ++k) gc.c[k] = static_cast<int>(grad_codes[k]);

  c10::cuda::CUDAGuard guard(recurrent.device());
  const int dev = recurrent.get_device();
  int sm_major = 8;
  cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const int blocks = (B + rows - 1) / rows;
  if (ppart.numel() < int64_t(blocks) * 16 * H || spart.numel() < int64_t(blocks) * nu * 3)
    return false;
  dim3 grid(blocks, nu);

  bool ok = true;
  auto run_typed = [&](auto op_tag, auto fin_tag) {
    using op_t = decltype(op_tag);
    constexpr bool FIN = decltype(fin_tag)::value;
    const int64_t* tab_p = tab.data_ptr<int64_t>();
    const int32_t* sb_p = step_base.data_ptr<int32_t>();
    const auto prepared = prepare_step_core_params(packed, H, stream);
    const float* par_p = prepared.data_ptr<float>();
    float* gb_p = g3[0].data_ptr<float>();
    float* ge_p = g3[1].data_ptr<float>();
    float* gc_p = g3[2].data_ptr<float>();
    float* gyp_p = gyp.data_ptr<float>();
    float* gbp_p = gbp.data_ptr<float>();
    float* adj_p = adj.data_ptr<float>();
    op_t* dout_p = dout.data_ptr<op_t>();
    float* ppart_p = ppart.data_ptr<float>();
    float* spart_p = spart.data_ptr<float>();
    const void* w_p = recurrent.data_ptr();
    for (int s = 0; s < count; ++s) {
      core_step_bwd_cuda_kernel<op_t, FIN, true><<<grid, 256, 0, stream>>>(
          tab_p, sb_p,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          par_p, gb_p, ge_p, gc_p, gyp_p, gbp_p, adj_p, dout_p,
          nullptr, nullptr, nullptr, ppart_p, spart_p,
          B, T, H, s, nu, gua_st, tape_code, out_code, gc, rows);
      // adj [B, H] = dout [B, 2*H] @ recurrent [2*H, H]
      if (product) {
        if (!step_product(product, dout_p, w_p, adj_p, B, 2 * H, H, op_dtype, stream)) {
          ok = false;
          return;
        }
      } else if (!cublas_step_gemm_f32(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                H, B, 2 * H, w_p, H, dout_p, 2 * H, adj_p, H,
                                op_dtype, allow_tf32, sm_major)) {
        ok = false;
        return;
      }
    }
  };
  auto by_fin = [&](auto op_tag) {
    if (finish_all) run_typed(op_tag, std::true_type{});
    else run_typed(op_tag, std::false_type{});
  };
  if (op_dtype == torch::kBFloat16) by_fin(at::BFloat16{});
  else if (op_dtype == torch::kHalf) by_fin(at::Half{});
  else if (op_dtype == torch::kFloat32) by_fin(float{});
  else return false;
  return ok;
}

static bool launch_core_stepwise_bwd_cuda(
    torch::Tensor U, torch::Tensor e_tape, torch::Tensor c_tape, torch::Tensor s_tape,
    torch::Tensor plasticity, torch::Tensor expression,
    torch::Tensor initial_b, torch::Tensor initial_c,
    std::vector<torch::Tensor> gptrs, std::vector<bool> flags,
    torch::Tensor recurrent, torch::Tensor packed,
    torch::Tensor gb, torch::Tensor ge, torch::Tensor gc,
    torch::Tensor gWx, torch::Tensor gWgx, torch::Tensor day,
    torch::Tensor pacc_out, torch::Tensor ssum_out,
    int64_t gua_st, bool allow_tf32) {
  const int B = static_cast<int>(plasticity.size(0));
  const int T = static_cast<int>(plasticity.size(1));
  const int H = static_cast<int>(plasticity.size(2));
  if (B <= 0 || T <= 0 || H <= 0) {
    pacc_out.zero_();
    ssum_out.zero_();
    return true;
  }
  const int tape_code = dtype_code_of(U.scalar_type());
  const int out_code = dtype_code_of(gWx.scalar_type());
  const auto op_dtype = recurrent.scalar_type();
  if (tape_code < 0 || out_code < 0 || gptrs.size() != 7 || flags.size() != 7) return false;
  if (!recurrent.is_contiguous()) recurrent = recurrent.contiguous();

  GradCodes7 gc_info;
  for (int k = 0; k < 7; ++k) {
    if (!flags[k]) {
      gc_info.c[k] = -1;
    } else {
      const int c = dtype_code_of(gptrs[k].scalar_type());
      if (c < 0) return false;
      gc_info.c[k] = c;
    }
  }

  c10::cuda::CUDAGuard guard(U.device());
  const int dev = U.get_device();
  int sm_major = 8;
  cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

  const int nb = (B + STEP_BM - 1) / STEP_BM;
  const int nu = (H + STEP_BN - 1) / STEP_BN;
  dim3 grid(nb, nu);

  auto f_opts = U.options().dtype(torch::kFloat32);
  auto gyp = torch::zeros({B, H}, f_opts);
  auto gbp = torch::zeros({B, H}, f_opts);
  auto adj = torch::zeros({B, H}, f_opts);
  auto dout = torch::empty({B, 2 * H}, U.options().dtype(op_dtype));
  auto ppart = torch::zeros({nb, 16, H}, f_opts);
  auto spart = torch::zeros({nb * nu, 3}, f_opts);

  bool ok = true;
  auto run_typed = [&](auto op_tag) {
    using op_t = decltype(op_tag);
    const void* gu_p = flags[0] ? gptrs[0].data_ptr() : nullptr;
    const void* gn_p = flags[1] ? gptrs[1].data_ptr() : nullptr;
    const void* gp_p = flags[2] ? gptrs[2].data_ptr() : nullptr;
    const void* gay_p = flags[3] ? gptrs[3].data_ptr() : nullptr;
    const void* gwr_p = flags[4] ? gptrs[4].data_ptr() : nullptr;
    const void* geo_p = flags[5] ? gptrs[5].data_ptr() : nullptr;
    const void* gco_p = flags[6] ? gptrs[6].data_ptr() : nullptr;
    const auto prepared = prepare_step_core_params(packed, H, stream);
    const float* par_p = prepared.data_ptr<float>();
    float* gb_p = gb.data_ptr<float>();
    float* ge_p = ge.data_ptr<float>();
    float* gc_p = gc.data_ptr<float>();
    float* gyp_p = gyp.data_ptr<float>();
    float* gbp_p = gbp.data_ptr<float>();
    float* adj_p = adj.data_ptr<float>();
    op_t* dout_p = dout.data_ptr<op_t>();
    float* ppart_p = ppart.data_ptr<float>();
    float* spart_p = spart.data_ptr<float>();
    const void* w_p = recurrent.data_ptr();

    for (int i = 0; i < T; ++i) {
      if (i == 0) {
        core_step_bwd_cuda_kernel<op_t, false, false><<<grid, 256, 0, stream>>>(
            nullptr, nullptr,
            U.data_ptr(), e_tape.data_ptr(), c_tape.data_ptr(), s_tape.data_ptr(),
            plasticity.data_ptr(), expression.data_ptr(),
            initial_b.data_ptr<float>(), initial_c.data_ptr<float>(),
            gu_p, gn_p, gp_p, gay_p, gwr_p, geo_p, gco_p,
            par_p, gb_p, ge_p, gc_p, gyp_p, gbp_p, adj_p, dout_p,
            gWx.data_ptr(), gWgx.data_ptr(), day.data_ptr(), ppart_p, spart_p,
            B, T, H, 0, nu, gua_st, tape_code, out_code, gc_info, STEP_BM);
      } else {
        core_step_bwd_cuda_kernel<op_t, true, false><<<grid, 256, 0, stream>>>(
            nullptr, nullptr,
            U.data_ptr(), e_tape.data_ptr(), c_tape.data_ptr(), s_tape.data_ptr(),
            plasticity.data_ptr(), expression.data_ptr(),
            initial_b.data_ptr<float>(), initial_c.data_ptr<float>(),
            gu_p, gn_p, gp_p, gay_p, gwr_p, geo_p, gco_p,
            par_p, gb_p, ge_p, gc_p, gyp_p, gbp_p, adj_p, dout_p,
            gWx.data_ptr(), gWgx.data_ptr(), day.data_ptr(), ppart_p, spart_p,
            B, T, H, i, nu, gua_st, tape_code, out_code, gc_info, STEP_BM);
      }
      if (!cublas_step_gemm_f32(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                H, B, 2 * H, w_p, H, dout_p, 2 * H, adj_p, H,
                                op_dtype, allow_tf32, sm_major)) {
        ok = false;
        return;
      }
    }
    const int fin_blocks = static_cast<int>((static_cast<int64_t>(B) * H + 255) / 256);
    core_step_bwd_finish0_cuda_kernel<<<fin_blocks, 256, 0, stream>>>(
        U.data_ptr(), gyp_p, gbp_p, adj_p, gb_p, gWx.data_ptr(),
        B, T, H, tape_code, out_code);
  };
  if (op_dtype == torch::kBFloat16) run_typed(at::BFloat16{});
  else if (op_dtype == torch::kHalf) run_typed(at::Half{});
  else if (op_dtype == torch::kFloat32) run_typed(float{});
  else return false;
  if (!ok) return false;
  pacc_out.copy_(ppart.sum(0));
  ssum_out.copy_(spart.sum(0));
  return true;
}

static bool flash3_read_supported_cuda(int64_t device_idx, bool backward) {
  const size_t req = backward ? dabsn_flash3::bwd_smem_bytes() : dabsn_flash3::fwd_smem_bytes();
  return dabsn_flash3::arch_eligible(static_cast<int>(device_idx), req);
}

static bool launch_flash3_fwd_cuda(
    torch::Tensor q, torch::Tensor qn, torch::Tensor k, torch::Tensor kn,
    torch::Tensor v, torch::Tensor vn, torch::Tensor krow, torch::Tensor nrow,
    torch::Tensor cq, torch::Tensor ck, torch::Tensor kb, torch::Tensor pos,
    torch::Tensor nhi, torch::Tensor scal, torch::Tensor out, torch::Tensor lse,
    torch::Tensor op, bool seq, bool save, bool gather, bool norm) {
  if (!q.is_cuda() || q.dim() != 3 || k.dim() != 3) return false;
  if (!q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous() || !vn.is_contiguous()
      || !out.is_contiguous() || !cq.is_contiguous() || !ck.is_contiguous()
      || !kb.is_contiguous() || !pos.is_contiguous() || !nhi.is_contiguous()) {
    return false;
  }
  const auto dt = q.scalar_type();
  if (dt != torch::kBFloat16 && dt != torch::kHalf) return false;
  if (k.scalar_type() != dt || v.scalar_type() != dt || vn.scalar_type() != dt || out.scalar_type() != dt) {
    return false;
  }
  const int dev = q.get_device();
  const size_t smem = dabsn_flash3::fwd_smem_bytes();
  if (!dabsn_flash3::arch_eligible(dev, smem)) return false;

  const int B = static_cast<int>(q.size(0));
  const int T = static_cast<int>(q.size(1));
  const int H = static_cast<int>(q.size(2));
  const int N = static_cast<int>(pos.size(1));
  const int S = static_cast<int>(k.size(1));
  if (B <= 0 || T <= 0 || N <= 0 || H <= 0) return true;

  c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  const bool same_kv = (k.data_ptr() == v.data_ptr() && k.strides() == v.strides());

  dim3 grid((T + dabsn_flash3::BM - 1) / dabsn_flash3::BM,
            (H + dabsn_flash3::BH_TILE - 1) / dabsn_flash3::BH_TILE,
            B);

  bool ok = false;
  auto dispatch = [&](auto op_tag) {
    using op_t = decltype(op_tag);
    auto kernel = dabsn_flash3::flash3_fwd_kernel<op_t>;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem)) != cudaSuccess) {
      cudaGetLastError();
      return;
    }
    kernel<<<grid, dabsn_flash3::THREADS, smem, stream>>>(
        q.data_ptr<op_t>(), norm ? qn.data_ptr<float>() : nullptr,
        k.data_ptr<op_t>(), norm ? kn.data_ptr<float>() : nullptr,
        v.data_ptr<op_t>(), vn.data_ptr<op_t>(),
        gather ? krow.data_ptr<int>() : nullptr,
        gather ? nrow.data_ptr<int>() : nullptr,
        cq.data_ptr<float>(), ck.data_ptr<float>(), kb.data_ptr<float>(),
        pos.data_ptr<int>(), nhi.data_ptr<int>(), scal.data_ptr<float>(),
        out.data_ptr<op_t>(), lse.data_ptr<float>(),
        save ? op.data_ptr<float>() : nullptr,
        T, N, S, H, seq ? 1 : 0, same_kv ? 1 : 0);
    ok = (cudaPeekAtLastError() == cudaSuccess);
    if (!ok) cudaGetLastError();
  };
  if (dt == torch::kBFloat16) dispatch(at::BFloat16{});
  else dispatch(at::Half{});
  return ok;
}

static bool launch_flash3_bwd_cuda(
    torch::Tensor do_t, torch::Tensor q, torch::Tensor qn, torch::Tensor k, torch::Tensor kn,
    torch::Tensor v, torch::Tensor vn, torch::Tensor krow, torch::Tensor nrow,
    torch::Tensor cq, torch::Tensor ck, torch::Tensor kb, torch::Tensor pos,
    torch::Tensor scal, torch::Tensor lse, torch::Tensor e, torch::Tensor rowlo,
    torch::Tensor dq, torch::Tensor dk, torch::Tensor dv, torch::Tensor dvn,
    torch::Tensor dkb, torch::Tensor dck, torch::Tensor dcq, torch::Tensor dpart,
    bool seq, bool gather, bool norm, bool partial) {
  if (!q.is_cuda() || q.dim() != 3 || k.dim() != 3) return false;
  if (!do_t.is_contiguous() || !q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous()
      || !vn.is_contiguous() || !cq.is_contiguous() || !ck.is_contiguous()
      || !kb.is_contiguous() || !pos.is_contiguous() || !lse.is_contiguous() || !e.is_contiguous()) {
    return false;
  }
  const auto dt = q.scalar_type();
  if (dt != torch::kBFloat16 && dt != torch::kHalf) return false;
  if (do_t.scalar_type() != dt || k.scalar_type() != dt || v.scalar_type() != dt || vn.scalar_type() != dt) {
    return false;
  }
  const int dev = q.get_device();
  const size_t smem = dabsn_flash3::bwd_smem_bytes();
  if (!dabsn_flash3::arch_eligible(dev, smem)) return false;

  const int B = static_cast<int>(q.size(0));
  const int T = static_cast<int>(q.size(1));
  const int H = static_cast<int>(q.size(2));
  const int N = static_cast<int>(pos.size(1));
  const int S = static_cast<int>(k.size(1));
  if (B <= 0 || T <= 0 || N <= 0 || H <= 0) return true;

  c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  dq.zero_();
  dcq.zero_();
  dpart.zero_();
  const bool same_kv = (k.data_ptr() == v.data_ptr() && k.strides() == v.strides());

  dim3 grid((N + dabsn_flash3::BN - 1) / dabsn_flash3::BN,
            (H + dabsn_flash3::BH_TILE - 1) / dabsn_flash3::BH_TILE,
            B);

  bool ok = false;
  auto dispatch = [&](auto op_tag) {
    using op_t = decltype(op_tag);
    auto kernel = dabsn_flash3::flash3_bwd_kernel<op_t>;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem)) != cudaSuccess) {
      cudaGetLastError();
      return;
    }
    kernel<<<grid, dabsn_flash3::THREADS, smem, stream>>>(
        q.data_ptr<op_t>(), norm ? qn.data_ptr<float>() : nullptr,
        k.data_ptr<op_t>(), norm ? kn.data_ptr<float>() : nullptr,
        v.data_ptr<op_t>(), vn.data_ptr<op_t>(),
        gather ? krow.data_ptr<int>() : nullptr,
        gather ? nrow.data_ptr<int>() : nullptr,
        do_t.data_ptr<op_t>(), cq.data_ptr<float>(), ck.data_ptr<float>(), kb.data_ptr<float>(),
        pos.data_ptr<int>(), scal.data_ptr<float>(), lse.data_ptr<float>(), e.data_ptr<float>(),
        partial ? rowlo.data_ptr<int>() : nullptr,
        dq.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(), dvn.data_ptr<float>(),
        dkb.data_ptr<float>(), dck.data_ptr<float>(), dcq.data_ptr<float>(), dpart.data_ptr<float>(),
        T, N, S, H, seq ? 1 : 0, same_kv ? 1 : 0);
    ok = (cudaPeekAtLastError() == cudaSuccess);
    if (!ok) cudaGetLastError();
  };
  if (dt == torch::kBFloat16) dispatch(at::BFloat16{});
  else dispatch(at::Half{});
  return ok;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("core_mma", [](torch::Tensor x, torch::Tensor w, torch::Tensor y, int warps) {
    TORCH_CHECK(x.is_cuda() && x.device() == w.device() && x.device() == y.device()
                && x.scalar_type() == w.scalar_type()
                && (x.scalar_type() == torch::kBFloat16 || x.scalar_type() == torch::kHalf)
                && x.dim() == 2 && w.dim() == 2 && y.dim() == 2
                && x.size(1) == w.size(1) && x.size(0) == y.size(0) && w.size(0) == y.size(1)
                && x.is_contiguous() && w.is_contiguous() && y.is_contiguous()
                && x.size(0) <= 65535 * 64 && w.size(0) < INT32_MAX / 8 && w.size(1) < INT32_MAX / 8
                && uintptr_t(x.data_ptr()) % 4 == 0 && uintptr_t(w.data_ptr()) % 4 == 0,
                "invalid recurrent MMA operands");
    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(x.get_device())->major >= 8,
                "recurrent MMA requires SM80 or newer");
    TORCH_CHECK(dabsn_mma::launch(static_cast<const unsigned*>(x.data_ptr()),
                static_cast<const unsigned*>(w.data_ptr()), y.data_ptr<float>(), x.size(0),
                w.size(1), w.size(0), warps, x.scalar_type() == torch::kBFloat16,
                at::cuda::getCurrentCUDAStream(x.get_device())) == 0,
                "recurrent MMA launch failed");
  });
  m.def("core_gemv", [](torch::Tensor x, torch::Tensor w, torch::Tensor y) {
    TORCH_CHECK(x.is_cuda() && x.device() == w.device() && x.device() == y.device()
                && x.scalar_type() == w.scalar_type()
                && x.dim() == 2 && w.dim() == 2 && y.dim() == 2
                && x.size(1) == w.size(1) && x.size(0) == y.size(0) && w.size(0) == y.size(1)
                && x.is_contiguous() && w.is_contiguous() && y.is_contiguous()
                && x.size(0) <= 8 && w.size(0) < INT32_MAX / 8 && w.size(1) < INT32_MAX / 8,
                "invalid recurrent GEMV operands");
    c10::cuda::CUDAGuard guard(x.device());
    if (x.scalar_type() == torch::kHalf || x.scalar_type() == torch::kBFloat16) {
      auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
      int status = x.scalar_type() == torch::kHalf
          ? dabsn_gemv::launch16<__half2>(x.data_ptr(), w.data_ptr(), y.data_ptr<float>(),
                x.size(0), w.size(1), w.size(0), stream)
          : dabsn_gemv::launch16<__nv_bfloat162>(x.data_ptr(), w.data_ptr(), y.data_ptr<float>(),
                x.size(0), w.size(1), w.size(0), stream);
      TORCH_CHECK(status == 0, "16-bit recurrent GEMV launch failed");
      return;
    }
    TORCH_CHECK(dabsn_recurrent_gemv(x.data_ptr<float>(), w.data_ptr<float>(), y.data_ptr<float>(),
                x.size(0), w.size(1), w.size(0), at::cuda::getCurrentCUDAStream(x.get_device())) == 0,
                "recurrent GEMV launch failed");
  });
  m.def("core_ws_supported_cuda", &core_ws_supported_cuda);
  m.def("launch_core_ws_fwd_cuda", &launch_core_ws_fwd_cuda);
  m.def("launch_core_ws_bwd_cuda", &launch_core_ws_bwd_cuda);
  m.def("dabsn_long_bwd_cuda", &dabsn_long_bwd_cuda);
  m.def("bmm16_cublas_cuda", &bmm16_cublas_cuda);
  m.def("launch_core_stepwise_fwd_cuda", &launch_core_stepwise_fwd_cuda);
  m.def("launch_core_stepwise_fwd_tab_cuda", &launch_core_stepwise_fwd_tab_cuda);
  m.def("launch_core_stepwise_bwd_cuda", &launch_core_stepwise_bwd_cuda);
  m.def("launch_core_stepwise_bwd_tab_cuda", &launch_core_stepwise_bwd_tab_cuda);
  m.def("prepare_read_query_rows_cuda", &prepare_read_query_rows_cuda);
  m.def("read_query_vjp_cuda", &read_query_vjp_cuda);
  m.def("flash3_read_supported_cuda", &flash3_read_supported_cuda);
  m.def("launch_flash3_fwd_cuda", &launch_flash3_fwd_cuda);
  m.def("launch_flash3_bwd_cuda", &launch_flash3_bwd_cuda);
}
