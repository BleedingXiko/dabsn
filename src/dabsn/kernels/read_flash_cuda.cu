// Native CUDA PTX Tensor Core Flash-3-Way Read (Forward + Single-Pass Backward)
// Targets sm_80+ (Ampere, Ada, Hopper, Blackwell) for BF16 & FP16 operands with
// FP32 accumulation, exact DABSN 3-way softmax (short, permanent, induction),
// zero [B, T, N] score/weight HBM materialization, and automatic runtime
// shared-memory eligibility checking.
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <cmath>
#include <type_traits>

namespace dabsn_flash3 {

constexpr int BM = 32;
constexpr int BN = 32;
constexpr int BH_TILE = 256;
constexpr int H_STRIDE = 264;   // 256 + 8 padding eliminates SMEM bank conflicts
constexpr int S_STRIDE = 36;    // 32 + 4 padding for 32x32 op_t SMEM tiles
constexpr int WARPS = 8;        // 2 warp-rows (16 each) x 4 warp-H-cols (64 each)
constexpr int THREADS = WARPS * 32;
constexpr int INVALID_POS = 1 << 30;
constexpr float NORM_EPS = 1.0e-12f;

template <typename T>
__device__ __forceinline__ unsigned pack2(float a, float b);

template <>
__device__ __forceinline__ unsigned pack2<at::BFloat16>(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const unsigned*>(&v);
}

template <>
__device__ __forceinline__ unsigned pack2<at::Half>(float a, float b) {
  __half2 v = __floats2half2_rn(a, b);
  return *reinterpret_cast<const unsigned*>(&v);
}

template <typename T>
__device__ __forceinline__ T from_f32_elem(float v);

template <>
__device__ __forceinline__ at::BFloat16 from_f32_elem<at::BFloat16>(float v) {
  return at::BFloat16(v);
}

template <>
__device__ __forceinline__ at::Half from_f32_elem<at::Half>(float v) {
  return at::Half(v);
}

template <typename T>
__device__ __forceinline__ uint16_t raw16(T v) {
  return *reinterpret_cast<const uint16_t*>(&v);
}

__device__ __forceinline__ unsigned pack_u16(uint16_t lo, uint16_t hi) {
  return static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16);
}

template <bool IS_BF>
__device__ __forceinline__ void mma_m16n8k16(
    float4& c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (IS_BF) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
#endif
}

// Cooperatively load [R, H_cur] from global tensor (row-indexed via row_idx or contiguous)
// into SMEM [R][H_STRIDE], zero-padding out-of-bounds rows and columns up to 256.
template <typename op_t>
__device__ __forceinline__ void load_tile_to_smem(
    op_t* __restrict__ dst,
    const op_t* __restrict__ src_batch,
    const int* __restrict__ row_idx,
    int row_base,
    int row_limit,
    int h0,
    int H,
    int R) {
  const int tid = threadIdx.x;
  const int h_rem = H - h0;
  const bool indexed = (row_idx != nullptr);
  const bool aligned_vec = (h0 % 8 == 0) && (H % 8 == 0) &&
                           (reinterpret_cast<uintptr_t>(src_batch) % 16 == 0);
  if (aligned_vec && h_rem >= BH_TILE) {
    // Fast path: 128-bit (8 x 16-bit) vectorized loads, 32 vectors per row.
    const int total_vecs = R * (BH_TILE / 8);
    for (int v = tid; v < total_vecs; v += THREADS) {
      const int r = v >> 5;
      const int c8 = (v & 31) << 3;
      const int logical = row_base + r;
      uint4 val = {0u, 0u, 0u, 0u};
      if (logical < row_limit) {
        const int src_row = indexed ? row_idx[r] : logical;
        val = *reinterpret_cast<const uint4*>(
            src_batch + static_cast<int64_t>(src_row) * H + h0 + c8);
      }
      *reinterpret_cast<uint4*>(dst + r * H_STRIDE + c8) = val;
    }
  } else {
    const int total = R * BH_TILE;
    for (int idx = tid; idx < total; idx += THREADS) {
      const int r = idx >> 8;
      const int c = idx & 255;
      const int logical = row_base + r;
      op_t val = from_f32_elem<op_t>(0.0f);
      if (logical < row_limit && (h0 + c) < H) {
        const int src_row = indexed ? row_idx[r] : logical;
        val = src_batch[static_cast<int64_t>(src_row) * H + h0 + c];
      }
      dst[r * H_STRIDE + c] = val;
    }
  }
}

// Compute C[32, 32] = A[32, 256] @ B[32, 256]^T using 8 warps (2 row-halves x 4 split-K slices).
// w_h == 0 keeps its partial in registers; w_h == 1..3 write into smem_red [3][32][32];
// then w_h == 0 sums all 4 partials and writes (or accumulates if ACCUM=true) into out [32][32].
template <typename op_t, bool ACCUM>
__device__ __forceinline__ void gemm_32x32_k256(
    const op_t* __restrict__ smem_a,
    const op_t* __restrict__ smem_b,
    float* __restrict__ smem_red,
    float* __restrict__ smem_out,
    int k_len) {
  constexpr bool IS_BF = std::is_same_v<op_t, at::BFloat16>;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int w_m = warp >> 2;   // 0..1 (rows 0..15 or 16..31)
  const int w_k = warp & 3;    // 0..3 (K slice 64 each)
  const int gid = lane >> 2;   // 0..7
  const int tid4 = lane & 3;   // 0..3

  const int row0 = w_m * 16 + gid;
  const int row1 = row0 + 8;
  const int k_start = w_k * 64;
  const int k_end = min(k_start + 64, k_len);

  float4 acc[4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  for (int k = k_start; k < k_end; k += 16) {
    const unsigned* a0p = reinterpret_cast<const unsigned*>(smem_a + row0 * H_STRIDE + k);
    const unsigned* a1p = reinterpret_cast<const unsigned*>(smem_a + row1 * H_STRIDE + k);
    const unsigned a0 = a0p[tid4];
    const unsigned a1 = a1p[tid4];
    const unsigned a2 = a0p[tid4 + 4];
    const unsigned a3 = a1p[tid4 + 4];
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int b_row = nb * 8 + gid;
      const unsigned* bp = reinterpret_cast<const unsigned*>(smem_b + b_row * H_STRIDE + k);
      mma_m16n8k16<IS_BF>(acc[nb], a0, a1, a2, a3, bp[tid4], bp[tid4 + 4]);
    }
  }

  if (w_k > 0) {
    float* dst = smem_red + (w_k - 1) * (BM * BN);
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int col0 = nb * 8 + 2 * tid4;
      dst[row0 * BN + col0]     = acc[nb].x;
      dst[row0 * BN + col0 + 1] = acc[nb].y;
      dst[row1 * BN + col0]     = acc[nb].z;
      dst[row1 * BN + col0 + 1] = acc[nb].w;
    }
  }
  __syncthreads();

  if (w_k == 0) {
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int col0 = nb * 8 + 2 * tid4;
      float s0 = acc[nb].x, s1 = acc[nb].y, s2 = acc[nb].z, s3 = acc[nb].w;
      #pragma unroll
      for (int s = 0; s < 3; ++s) {
        const float* src = smem_red + s * (BM * BN);
        s0 += src[row0 * BN + col0];
        s1 += src[row0 * BN + col0 + 1];
        s2 += src[row1 * BN + col0];
        s3 += src[row1 * BN + col0 + 1];
      }
      if constexpr (ACCUM) {
        smem_out[row0 * BN + col0]     += s0;
        smem_out[row0 * BN + col0 + 1] += s1;
        smem_out[row1 * BN + col0]     += s2;
        smem_out[row1 * BN + col0 + 1] += s3;
      } else {
        smem_out[row0 * BN + col0]     = s0;
        smem_out[row0 * BN + col0 + 1] = s1;
        smem_out[row1 * BN + col0]     = s2;
        smem_out[row1 * BN + col0 + 1] = s3;
      }
    }
  }
  __syncthreads();
}

// Multiply P[16, 32] (already held in registers as 4 float4 tiles matching MMA C-layout
// for rows w_m*16 + gid and +8) by V[32, 64] (slice of smem_v[32][H_STRIDE] at col h_off),
// accumulating into acc[8] (8 n8-tiles covering 64 output cols).
template <typename op_t>
__device__ __forceinline__ void mma_p16x32_v32x64(
    float4 (&acc)[8],
    const float4 (&p_tile)[4],
    const op_t* __restrict__ smem_v,
    int h_off) {
  constexpr bool IS_BF = std::is_same_v<op_t, at::BFloat16>;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  // Two K=16 steps: k_blk = 0 (cols 0..15) and k_blk = 1 (cols 16..31).
  #pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    const float4& p0 = p_tile[kb * 2 + 0];
    const float4& p1 = p_tile[kb * 2 + 1];
    const unsigned a0 = pack2<op_t>(p0.x, p0.y);
    const unsigned a1 = pack2<op_t>(p0.z, p0.w);
    const unsigned a2 = pack2<op_t>(p1.x, p1.y);
    const unsigned a3 = pack2<op_t>(p1.z, p1.w);
    const int vr0 = kb * 16 + 2 * tid4;
    const int vr1 = vr0 + 8;
    #pragma unroll
    for (int hi = 0; hi < 8; ++hi) {
      const int col = h_off + hi * 8 + gid;
      const unsigned b0 = pack_u16(
          raw16(smem_v[(vr0 + 0) * H_STRIDE + col]),
          raw16(smem_v[(vr0 + 1) * H_STRIDE + col]));
      const unsigned b1 = pack_u16(
          raw16(smem_v[(vr1 + 0) * H_STRIDE + col]),
          raw16(smem_v[(vr1 + 1) * H_STRIDE + col]));
      mma_m16n8k16<IS_BF>(acc[hi], a0, a1, a2, a3, b0, b1);
    }
  }
}

// Multiply A_smem[32][S_STRIDE] (either row-major or transposed!) by B_smem[32][H_STRIDE]
// for warp (w_m, w_h): owns 16 rows of output and 64 cols of output.
template <typename op_t, bool TRANS_A>
__device__ __forceinline__ void mma_smem32x32_b32x64(
    float4 (&acc)[8],
    const op_t* __restrict__ smem_a,
    const op_t* __restrict__ smem_b,
    int row_off,
    int h_off) {
  constexpr bool IS_BF = std::is_same_v<op_t, at::BFloat16>;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int r0 = row_off + gid;
  const int r1 = r0 + 8;

  #pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    const int k0 = kb * 16 + 2 * tid4;
    const int k1 = k0 + 8;
    unsigned a0, a1, a2, a3;
    if constexpr (!TRANS_A) {
      a0 = pack_u16(raw16(smem_a[r0 * S_STRIDE + k0]),     raw16(smem_a[r0 * S_STRIDE + k0 + 1]));
      a1 = pack_u16(raw16(smem_a[r1 * S_STRIDE + k0]),     raw16(smem_a[r1 * S_STRIDE + k0 + 1]));
      a2 = pack_u16(raw16(smem_a[r0 * S_STRIDE + k1]),     raw16(smem_a[r0 * S_STRIDE + k1 + 1]));
      a3 = pack_u16(raw16(smem_a[r1 * S_STRIDE + k1]),     raw16(smem_a[r1 * S_STRIDE + k1 + 1]));
    } else {
      a0 = pack_u16(raw16(smem_a[(k0 + 0) * S_STRIDE + r0]), raw16(smem_a[(k0 + 1) * S_STRIDE + r0]));
      a1 = pack_u16(raw16(smem_a[(k0 + 0) * S_STRIDE + r1]), raw16(smem_a[(k0 + 1) * S_STRIDE + r1]));
      a2 = pack_u16(raw16(smem_a[(k1 + 0) * S_STRIDE + r0]), raw16(smem_a[(k1 + 1) * S_STRIDE + r0]));
      a3 = pack_u16(raw16(smem_a[(k1 + 0) * S_STRIDE + r1]), raw16(smem_a[(k1 + 1) * S_STRIDE + r1]));
    }
    #pragma unroll
    for (int hi = 0; hi < 8; ++hi) {
      const int col = h_off + hi * 8 + gid;
      const unsigned b0 = pack_u16(
          raw16(smem_b[(k0 + 0) * H_STRIDE + col]),
          raw16(smem_b[(k0 + 1) * H_STRIDE + col]));
      const unsigned b1 = pack_u16(
          raw16(smem_b[(k1 + 0) * H_STRIDE + col]),
          raw16(smem_b[(k1 + 1) * H_STRIDE + col]));
      mma_m16n8k16<IS_BF>(acc[hi], a0, a1, a2, a3, b0, b1);
    }
  }
}

__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}

__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}

// ============================================================================
// 1. Native CUDA Flash-3-Way Read Forward Kernel
//    Grid: (cdiv(T, 32), cdiv(H, 256), B), Block: 256 threads (8 warps).
//    Dynamic SMEM:
//      op_t smem_q  [32][264]  = 16,896 B
//      op_t smem_v  [32][264]  = 16,896 B
//      op_t smem_vn [32][264]  = 16,896 B
//      float smem_red[3][32*32]= 12,288 B
//      float smem_raw[32*32]   =  4,096 B
//      metadata                =  ~1,024 B
//      Total ~68.2 KB (fits Ampere 99KB, Ada 100KB, Hopper/Blackwell 228KB).
// ============================================================================
template <typename op_t>
__global__ __launch_bounds__(256, 1) void flash3_fwd_kernel(
    const op_t* __restrict__ Q,
    const float* __restrict__ QN,
    const op_t* __restrict__ K,
    const float* __restrict__ KN,
    const op_t* __restrict__ V,
    const op_t* __restrict__ VN,
    const int* __restrict__ KROW,
    const int* __restrict__ NROW,
    const float* __restrict__ CQ,
    const float* __restrict__ CK,
    const float* __restrict__ KB,
    const int* __restrict__ POS,
    const int* __restrict__ NHI,
    const float* __restrict__ SCAL,
    op_t* __restrict__ OUT,
    float* __restrict__ LSE,
    float* __restrict__ OP,
    int T, int N, int S, int H,
    int seq_flag, int same_kv_flag) {
  const bool SEQ = (seq_flag != 0);
  const bool SAVE = (OP != nullptr);
  const bool GATHER = (KROW != nullptr);
  const bool NORM = (QN != nullptr);
  const bool SAME_KV = (same_kv_flag != 0);

  extern __shared__ __align__(32) char raw_smem[];
  op_t* smem_q = reinterpret_cast<op_t*>(raw_smem);
  op_t* smem_v = smem_q + BM * H_STRIDE;
  op_t* smem_vn = smem_v + BN * H_STRIDE;
  float* smem_red = reinterpret_cast<float*>(smem_vn + BN * H_STRIDE);
  float* smem_raw = smem_red + 3 * BM * BN;
  int* smem_krow = reinterpret_cast<int*>(smem_raw + BM * BN);
  int* smem_nrow = smem_krow + BN;
  int* smem_pos = smem_nrow + BN;
  float* smem_ik = reinterpret_cast<float*>(smem_pos + BN);
  float* smem_kb = smem_ik + BN;
  float* smem_ck = smem_kb + BN;          // [BN * 4]
  float* smem_iq = smem_ck + BN * 4;      // [BM]
  float* smem_cq = smem_iq + BM;          // [BM * 4]

  const int mb = blockIdx.x;
  const int hb = blockIdx.y;
  const int b = blockIdx.z;
  const int64_t b64 = b;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w_m = warp >> 2;
  const int w_h = warp & 3;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int row_base = mb * BM;
  const int h_base = hb * BH_TILE;
  const int nm = (T + BM - 1) / BM;
  const int n_hi = NHI[b * nm + mb];

  const float scale = SCAL[0];
  const float sg = SCAL[1];
  const float pg = SCAL[2];
  const float ig = SCAL[3];
  const float cg = SCAL[4];

  const op_t* q_batch = Q + b64 * T * H;
  const op_t* k_batch = K + b64 * S * H;
  const op_t* v_batch = V + b64 * S * H;
  const op_t* vn_batch = VN + b64 * S * H;

  // Load query metadata [BM] once.
  if (tid < BM) {
    const int r = row_base + tid;
    if (r < T) {
      smem_iq[tid] = NORM ? (1.0f / fmaxf(QN[b64 * T + r], NORM_EPS)) : 1.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) smem_cq[tid * 4 + j] = CQ[(b64 * T + r) * 4 + j];
    } else {
      smem_iq[tid] = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) smem_cq[tid * 4 + j] = 0.0f;
    }
  }

  const bool single_h = (H <= BH_TILE);
  if (single_h) {
    load_tile_to_smem<op_t>(smem_q, q_batch, nullptr, row_base, T, 0, H, BM);
  }
  __syncthreads();

  // Online softmax state for the two query rows owned by this thread (r0 = w_m*16+gid, r1 = r0+8).
  const int r0_loc = w_m * 16 + gid;
  const int r1_loc = r0_loc + 8;
  const int r0_glb = row_base + r0_loc;
  const int r1_glb = row_base + r1_loc;
  const int lim_a0 = SEQ ? r0_glb : (INVALID_POS - 1);
  const int lim_a1 = SEQ ? r1_glb : (INVALID_POS - 1);
  const int lim_i0 = SEQ ? r0_glb : (T - 1);
  const int lim_i1 = SEQ ? r1_glb : (T - 1);
  const float iq0 = smem_iq[r0_loc];
  const float iq1 = smem_iq[r1_loc];

  float m_s0 = -INFINITY, m_s1 = -INFINITY, l_s0 = 0.0f, l_s1 = 0.0f;
  float m_p0 = -INFINITY, m_p1 = -INFINITY, l_p0 = 0.0f, l_p1 = 0.0f;
  float m_i0 = -INFINITY, m_i1 = -INFINITY, l_i0 = 0.0f, l_i1 = 0.0f;

  float4 a_s[8] = {};
  float4 a_p[8] = {};
  float4 a_i[8] = {};

  for (int n0 = 0; n0 < n_hi; n0 += BN) {
    if (tid < BN) {
      const int c = n0 + tid;
      if (c < N) {
        const int kr = GATHER ? KROW[b64 * N + c] : c;
        const int nr = GATHER ? NROW[b64 * N + c] : c;
        smem_krow[tid] = kr;
        smem_nrow[tid] = nr;
        smem_pos[tid] = POS[b64 * N + c];
        smem_ik[tid] = NORM ? (1.0f / fmaxf(KN[b64 * S + kr], NORM_EPS)) : 1.0f;
        smem_kb[tid] = KB[b64 * S + kr];
        #pragma unroll
        for (int j = 0; j < 4; ++j) smem_ck[tid * 4 + j] = CK[(b64 * S + kr) * 4 + j];
      } else {
        smem_krow[tid] = 0;
        smem_nrow[tid] = 0;
        smem_pos[tid] = INVALID_POS;
        smem_ik[tid] = 0.0f;
        smem_kb[tid] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) smem_ck[tid * 4 + j] = 0.0f;
      }
    }
    __syncthreads();

    const int* k_idx_ptr = GATHER ? smem_krow : nullptr;
    const int* n_idx_ptr = GATHER ? smem_nrow : nullptr;
    // Compute raw = Q @ K^T into smem_raw [32][32].
    if (single_h && SAME_KV) {
      load_tile_to_smem<op_t>(smem_v,  v_batch,  k_idx_ptr, n0, N, 0, H, BN);
      load_tile_to_smem<op_t>(smem_vn, vn_batch, n_idx_ptr, n0, N, 0, H, BN);
      __syncthreads();
      gemm_32x32_k256<op_t, false>(smem_q, smem_v, smem_red, smem_raw, H);
    } else {
      for (int hk = 0; hk < H; hk += BH_TILE) {
        if (!single_h) {
          load_tile_to_smem<op_t>(smem_q, q_batch, nullptr, row_base, T, hk, H, BM);
        }
        load_tile_to_smem<op_t>(smem_v, k_batch, k_idx_ptr, n0, N, hk, H, BN);
        __syncthreads();
        const int k_len = min(BH_TILE, H - hk);
        if (hk == 0) {
          gemm_32x32_k256<op_t, false>(smem_q, smem_v, smem_red, smem_raw, k_len);
        } else {
          gemm_32x32_k256<op_t, true>(smem_q, smem_v, smem_red, smem_raw, k_len);
        }
      }
      // Load output-slice V and VN into smem_v / smem_vn.
      load_tile_to_smem<op_t>(smem_v,  v_batch,  k_idx_ptr, n0, N, h_base, H, BN);
      load_tile_to_smem<op_t>(smem_vn, vn_batch, n_idx_ptr, n0, N, h_base, H, BN);
      __syncthreads();
    }

    // Build scores s, p, i for this thread's 4 n8-tiles (8 cols/thread per row).
    float4 s_val[4], p_val[4], i_val[4];
    float ms0 = -INFINITY, ms1 = -INFINITY;
    float mp0 = -INFINITY, mp1 = -INFINITY;
    float mi0 = -INFINITY, mi1 = -INFINITY;

    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * tid4;
      const int c1 = c0 + 1;
      const int pos0 = smem_pos[c0], pos1 = smem_pos[c1];
      const float ik0 = smem_ik[c0], ik1 = smem_ik[c1];
      const float kb0 = smem_kb[c0], kb1 = smem_kb[c1];

      float cc00 = 0.0f, cc01 = 0.0f, cc10 = 0.0f, cc11 = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float q0j = smem_cq[r0_loc * 4 + j];
        const float q1j = smem_cq[r1_loc * 4 + j];
        const float k0j = smem_ck[c0 * 4 + j];
        const float k1j = smem_ck[c1 * 4 + j];
        cc00 = fmaf(q0j, k0j, cc00);
        cc01 = fmaf(q0j, k1j, cc01);
        cc10 = fmaf(q1j, k0j, cc10);
        cc11 = fmaf(q1j, k1j, cc11);
      }

      const float raw00 = smem_raw[r0_loc * BN + c0] * iq0 * ik0;
      const float raw01 = smem_raw[r0_loc * BN + c1] * iq0 * ik1;
      const float raw10 = smem_raw[r1_loc * BN + c0] * iq1 * ik0;
      const float raw11 = smem_raw[r1_loc * BN + c1] * iq1 * ik1;

      const float sc00 = raw00 * scale + kb0;
      const float sc01 = raw01 * scale + kb1;
      const float sc10 = raw10 * scale + kb0;
      const float sc11 = raw11 * scale + kb1;

      const float pc00 = sc00 + cg * cc00;
      const float pc01 = sc01 + cg * cc01;
      const float pc10 = sc10 + cg * cc10;
      const float pc11 = sc11 + cg * cc11;

      const bool a00 = (pos0 <= lim_a0) && (n0 + c0 < N);
      const bool a01 = (pos1 <= lim_a0) && (n0 + c1 < N);
      const bool a10 = (pos0 <= lim_a1) && (n0 + c0 < N);
      const bool a11 = (pos1 <= lim_a1) && (n0 + c1 < N);
      const bool ind00 = (pos0 < lim_i0) && (n0 + c0 < N);
      const bool ind01 = (pos1 < lim_i0) && (n0 + c1 < N);
      const bool ind10 = (pos0 < lim_i1) && (n0 + c0 < N);
      const bool ind11 = (pos1 < lim_i1) && (n0 + c1 < N);

      s_val[nb] = {a00 ? sc00 : -INFINITY, a01 ? sc01 : -INFINITY,
                   a10 ? sc10 : -INFINITY, a11 ? sc11 : -INFINITY};
      p_val[nb] = {a00 ? pc00 : -INFINITY, a01 ? pc01 : -INFINITY,
                   a10 ? pc10 : -INFINITY, a11 ? pc11 : -INFINITY};
      i_val[nb] = {ind00 ? sc00 : -INFINITY, ind01 ? sc01 : -INFINITY,
                   ind10 ? sc10 : -INFINITY, ind11 ? sc11 : -INFINITY};

      ms0 = fmaxf(ms0, fmaxf(s_val[nb].x, s_val[nb].y));
      ms1 = fmaxf(ms1, fmaxf(s_val[nb].z, s_val[nb].w));
      mp0 = fmaxf(mp0, fmaxf(p_val[nb].x, p_val[nb].y));
      mp1 = fmaxf(mp1, fmaxf(p_val[nb].z, p_val[nb].w));
      mi0 = fmaxf(mi0, fmaxf(i_val[nb].x, i_val[nb].y));
      mi1 = fmaxf(mi1, fmaxf(i_val[nb].z, i_val[nb].w));
    }

    // Online softmax update helper macro (2 shuffles per row!).
    #define ONLINE_UPDATE(M0, M1, L0, L1, ACC, VAL, TM0, TM1, V_SMEM) do { \
      const float nm0 = fmaxf(M0, quad_max(TM0)); \
      const float nm1 = fmaxf(M1, quad_max(TM1)); \
      const float u0 = isinf(nm0) && nm0 < 0.0f ? 0.0f : nm0; \
      const float u1 = isinf(nm1) && nm1 < 0.0f ? 0.0f : nm1; \
      const float al0 = expf(M0 - u0); \
      const float al1 = expf(M1 - u1); \
      float ls0 = 0.0f, ls1 = 0.0f; \
      float4 pr[4]; \
      for (int nb = 0; nb < 4; ++nb) { \
        pr[nb].x = expf(VAL[nb].x - u0); \
        pr[nb].y = expf(VAL[nb].y - u0); \
        pr[nb].z = expf(VAL[nb].z - u1); \
        pr[nb].w = expf(VAL[nb].w - u1); \
        ls0 += pr[nb].x + pr[nb].y; \
        ls1 += pr[nb].z + pr[nb].w; \
      } \
      L0 = L0 * al0 + quad_sum(ls0); \
      L1 = L1 * al1 + quad_sum(ls1); \
      M0 = nm0; M1 = nm1; \
      for (int hi = 0; hi < 8; ++hi) { \
        ACC[hi].x *= al0; ACC[hi].y *= al0; \
        ACC[hi].z *= al1; ACC[hi].w *= al1; \
      } \
      mma_p16x32_v32x64<op_t>(ACC, pr, V_SMEM, w_h * 64); \
    } while (false)

    ONLINE_UPDATE(m_s0, m_s1, l_s0, l_s1, a_s, s_val, ms0, ms1, smem_v);
    ONLINE_UPDATE(m_p0, m_p1, l_p0, l_p1, a_p, p_val, mp0, mp1, smem_v);
    ONLINE_UPDATE(m_i0, m_i1, l_i0, l_i1, a_i, i_val, mi0, mi1, smem_vn);
    #undef ONLINE_UPDATE
    __syncthreads();
  }

  // Finalize outputs and LSEs.
  const float inv_s0 = l_s0 > 0.0f ? (1.0f / l_s0) : 0.0f;
  const float inv_s1 = l_s1 > 0.0f ? (1.0f / l_s1) : 0.0f;
  const float inv_p0 = l_p0 > 0.0f ? (1.0f / l_p0) : 0.0f;
  const float inv_p1 = l_p1 > 0.0f ? (1.0f / l_p1) : 0.0f;
  const float inv_i0 = l_i0 > 0.0f ? (1.0f / l_i0) : 0.0f;
  const float inv_i1 = l_i1 > 0.0f ? (1.0f / l_i1) : 0.0f;

  const int64_t th_stride = static_cast<int64_t>(T) * H;
  const int h_warp = h_base + w_h * 64;
  #pragma unroll
  for (int hi = 0; hi < 8; ++hi) {
    const int c0 = h_warp + hi * 8 + 2 * tid4;
    const int c1 = c0 + 1;
    const float os00 = a_s[hi].x * inv_s0, os01 = a_s[hi].y * inv_s0;
    const float os10 = a_s[hi].z * inv_s1, os11 = a_s[hi].w * inv_s1;
    const float op00 = a_p[hi].x * inv_p0, op01 = a_p[hi].y * inv_p0;
    const float op10 = a_p[hi].z * inv_p1, op11 = a_p[hi].w * inv_p1;
    const float oi00 = a_i[hi].x * inv_i0, oi01 = a_i[hi].y * inv_i0;
    const float oi10 = a_i[hi].z * inv_i1, oi11 = a_i[hi].w * inv_i1;

    if (r0_glb < T) {
      const int64_t o_idx = (b64 * T + r0_glb) * H;
      if (c0 < H) {
        OUT[o_idx + c0] = from_f32_elem<op_t>(sg * os00 + pg * op00 + ig * oi00);
        if (SAVE) {
          const int64_t op_base = (b64 * 3 * T + r0_glb) * H + c0;
          OP[op_base] = os00;
          OP[op_base + th_stride] = op00;
          OP[op_base + 2 * th_stride] = oi00;
        }
      }
      if (c1 < H) {
        OUT[o_idx + c1] = from_f32_elem<op_t>(sg * os01 + pg * op01 + ig * oi01);
        if (SAVE) {
          const int64_t op_base = (b64 * 3 * T + r0_glb) * H + c1;
          OP[op_base] = os01;
          OP[op_base + th_stride] = op01;
          OP[op_base + 2 * th_stride] = oi01;
        }
      }
    }
    if (r1_glb < T) {
      const int64_t o_idx = (b64 * T + r1_glb) * H;
      if (c0 < H) {
        OUT[o_idx + c0] = from_f32_elem<op_t>(sg * os10 + pg * op10 + ig * oi10);
        if (SAVE) {
          const int64_t op_base = (b64 * 3 * T + r1_glb) * H + c0;
          OP[op_base] = os10;
          OP[op_base + th_stride] = op10;
          OP[op_base + 2 * th_stride] = oi10;
        }
      }
      if (c1 < H) {
        OUT[o_idx + c1] = from_f32_elem<op_t>(sg * os11 + pg * op11 + ig * oi11);
        if (SAVE) {
          const int64_t op_base = (b64 * 3 * T + r1_glb) * H + c1;
          OP[op_base] = os11;
          OP[op_base + th_stride] = op11;
          OP[op_base + 2 * th_stride] = oi11;
        }
      }
    }
  }

  if (hb == 0 && w_h == 0 && tid4 == 0) {
    const int64_t lbase = b64 * 3 * T;
    if (r0_glb < T) {
      LSE[lbase + 0 * T + r0_glb] = l_s0 > 0.0f ? (m_s0 + logf(l_s0)) : INFINITY;
      LSE[lbase + 1 * T + r0_glb] = l_p0 > 0.0f ? (m_p0 + logf(l_p0)) : INFINITY;
      LSE[lbase + 2 * T + r0_glb] = l_i0 > 0.0f ? (m_i0 + logf(l_i0)) : INFINITY;
    }
    if (r1_glb < T) {
      LSE[lbase + 0 * T + r1_glb] = l_s1 > 0.0f ? (m_s1 + logf(l_s1)) : INFINITY;
      LSE[lbase + 1 * T + r1_glb] = l_p1 > 0.0f ? (m_p1 + logf(l_p1)) : INFINITY;
      LSE[lbase + 2 * T + r1_glb] = l_i1 > 0.0f ? (m_i1 + logf(l_i1)) : INFINITY;
    }
  }
}

// ============================================================================
// 2. Native CUDA Single-Pass Flash-3-Way Read Backward Kernel
//    Grid: (cdiv(N, 32), cdiv(H, 256), B), Block: 256 threads (8 warps).
//    Computes DK, DV, DVN, DKB, DCK in registers across all query tiles AND
//    accumulates DQ, DCQ, dscale, dcg via FP32 atomicAdd in ONE O(T*N) pass
//    (7 matmuls total vs 10 in two-pass Triton, zero score/weight HBM traffic).
// ============================================================================
template <typename op_t>
__global__ __launch_bounds__(256, 1) void flash3_bwd_kernel(
    const op_t* __restrict__ Q,
    const float* __restrict__ QN,
    const op_t* __restrict__ K,
    const float* __restrict__ KN,
    const op_t* __restrict__ V,
    const op_t* __restrict__ VN,
    const int* __restrict__ KROW,
    const int* __restrict__ NROW,
    const op_t* __restrict__ DO,
    const float* __restrict__ CQ,
    const float* __restrict__ CK,
    const float* __restrict__ KB,
    const int* __restrict__ POS,
    const float* __restrict__ SCAL,
    const float* __restrict__ LSE,
    const float* __restrict__ E,
    const int* __restrict__ ROWLO,
    float* __restrict__ DQ,
    float* __restrict__ DK,
    float* __restrict__ DV,
    float* __restrict__ DVN,
    float* __restrict__ DKB,
    float* __restrict__ DCK,
    float* __restrict__ DCQ,
    float* __restrict__ DPART,   // [2]: dscale, dcg
    int T, int N, int S, int H,
    int seq_flag, int same_kv_flag) {
  const bool SEQ = (seq_flag != 0);
  const bool GATHER = (KROW != nullptr);
  const bool NORM = (QN != nullptr);
  const bool SAME_KV = (same_kv_flag != 0);
  const bool PARTIAL = (ROWLO != nullptr);

  extern __shared__ __align__(32) char raw_smem[];
  op_t* smem_v  = reinterpret_cast<op_t*>(raw_smem);
  op_t* smem_vn = smem_v  + BN * H_STRIDE;
  op_t* smem_q  = smem_vn + BN * H_STRIDE;
  op_t* smem_do = smem_q  + BM * H_STRIDE;
  float* smem_raw = reinterpret_cast<float*>(smem_do + BM * H_STRIDE);  // [32*32]
  float* smem_u   = smem_raw + BM * BN;                                 // [32*32]
  float* smem_un  = smem_u   + BM * BN;                                 // [32*32]
  // Shared scratch aliased between 3-warp split-K reduction (12,288 B) and
  // the four 32x36 op_t weight/grad tiles (9,216 B).
  float* smem_red = smem_un + BM * BN;                                  // [3*32*32]
  op_t* smem_g_iq = reinterpret_cast<op_t*>(smem_red);                  // [32*36]
  op_t* smem_g_ik = smem_g_iq + BM * S_STRIDE;                          // [32*36]
  op_t* smem_wsp  = smem_g_ik + BM * S_STRIDE;                          // [32*36]
  op_t* smem_wi   = smem_wsp  + BM * S_STRIDE;                          // [32*36]

  // Metadata after smem_red [3*32*32]:
  int* smem_krow = reinterpret_cast<int*>(smem_red + 3 * BM * BN);
  int* smem_nrow = smem_krow + BN;
  int* smem_pos  = smem_nrow + BN;
  float* smem_ik = reinterpret_cast<float*>(smem_pos + BN);
  float* smem_kb = smem_ik + BN;
  float* smem_ck = smem_kb + BN;           // [BN*4]
  float* smem_dkb = smem_ck + BN * 4;      // [BN]
  float* smem_dck = smem_dkb + BN;         // [BN*4]
  float* smem_iq = smem_dck + BN * 4;      // [BM]
  float* smem_cq = smem_iq + BM;           // [BM*4]
  float* smem_lse = smem_cq + BM * 4;      // [3*BM]
  float* smem_e   = smem_lse + 3 * BM;     // [3*BM]
  float* smem_dcq = smem_e + 3 * BM;       // [BM*4]
  float* smem_scal_part = smem_dcq + BM * 4; // [2]

  const int nb = blockIdx.x;
  const int hb = blockIdx.y;
  const int b = blockIdx.z;
  const int64_t b64 = b;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w_m = warp >> 2;
  const int w_h = warp & 3;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int col_base = nb * BN;
  const int h_base = hb * BH_TILE;
  const float scale = SCAL[0];
  const float sg = SCAL[1];
  const float pg = SCAL[2];
  const float ig = SCAL[3];
  const float cg = SCAL[4];

  const op_t* q_batch  = Q  + b64 * T * H;
  const op_t* do_batch = DO + b64 * T * H;
  const op_t* k_batch  = K  + b64 * S * H;
  const op_t* v_batch  = V  + b64 * S * H;
  const op_t* vn_batch = VN + b64 * S * H;

  // Load bank tile metadata [BN] once.
  if (tid < BN) {
    const int c = col_base + tid;
    if (c < N) {
      const int kr = GATHER ? KROW[b64 * N + c] : c;
      const int nr = GATHER ? NROW[b64 * N + c] : c;
      smem_krow[tid] = kr;
      smem_nrow[tid] = nr;
      smem_pos[tid] = POS[b64 * N + c];
      smem_ik[tid] = NORM ? (1.0f / fmaxf(KN[b64 * S + kr], NORM_EPS)) : 1.0f;
      smem_kb[tid] = KB[b64 * S + kr];
      #pragma unroll
      for (int j = 0; j < 4; ++j) smem_ck[tid * 4 + j] = CK[(b64 * S + kr) * 4 + j];
    } else {
      smem_krow[tid] = 0;
      smem_nrow[tid] = 0;
      smem_pos[tid] = INVALID_POS;
      smem_ik[tid] = 0.0f;
      smem_kb[tid] = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) smem_ck[tid * 4 + j] = 0.0f;
    }
    smem_dkb[tid] = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) smem_dck[tid * 4 + j] = 0.0f;
  }
  if (tid < 2) smem_scal_part[tid] = 0.0f;
  __syncthreads();

  // Compute m_lo and PARTIAL need flag.
  int m_lo = 0;
  if (SEQ) {
    int first = INVALID_POS;
    #pragma unroll
    for (int c = 0; c < BN; ++c) {
      if (col_base + c < N) first = min(first, smem_pos[c]);
    }
    if (first >= T) {
      m_lo = T;
    } else {
      m_lo = (max(0, first) / BM) * BM;
    }
  }
  bool need_kv_grad = true;
  if (PARTIAL) {
    const int lo = ROWLO[b];
    need_kv_grad = false;
    #pragma unroll
    for (int c = 0; c < BN; ++c) {
      if (col_base + c < N && smem_nrow[c] >= lo) need_kv_grad = true;
    }
  }

  const int* k_idx_ptr = GATHER ? smem_krow : nullptr;
  const int* n_idx_ptr = GATHER ? smem_nrow : nullptr;
  const bool single_h = (H <= BH_TILE);
  if (single_h && SAME_KV && m_lo < T) {
    load_tile_to_smem<op_t>(smem_v,  v_batch,  k_idx_ptr, col_base, N, 0, H, BN);
    load_tile_to_smem<op_t>(smem_vn, vn_batch, n_idx_ptr, col_base, N, 0, H, BN);
    __syncthreads();
  }

  float4 dk[8] = {};
  float4 dv[8] = {};
  float4 dvn[8] = {};

  for (int m0 = m_lo; m0 < T; m0 += BM) {
    // Load query metadata [BM].
    if (tid < BM) {
      const int r = m0 + tid;
      if (r < T) {
        smem_iq[tid] = NORM ? (1.0f / fmaxf(QN[b64 * T + r], NORM_EPS)) : 1.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) smem_cq[tid * 4 + j] = CQ[(b64 * T + r) * 4 + j];
        const int64_t lbase = b64 * 3 * T + r;
        smem_lse[0 * BM + tid] = LSE[lbase + 0 * T];
        smem_lse[1 * BM + tid] = LSE[lbase + 1 * T];
        smem_lse[2 * BM + tid] = LSE[lbase + 2 * T];
        smem_e[0 * BM + tid]   = E[lbase + 0 * T];
        smem_e[1 * BM + tid]   = E[lbase + 1 * T];
        smem_e[2 * BM + tid]   = E[lbase + 2 * T];
      } else {
        smem_iq[tid] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) smem_cq[tid * 4 + j] = 0.0f;
        smem_lse[0 * BM + tid] = INFINITY;
        smem_lse[1 * BM + tid] = INFINITY;
        smem_lse[2 * BM + tid] = INFINITY;
        smem_e[0 * BM + tid] = 0.0f;
        smem_e[1 * BM + tid] = 0.0f;
        smem_e[2 * BM + tid] = 0.0f;
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) smem_dcq[tid * 4 + j] = 0.0f;
    }

    // 1. Compute raw = Q @ K^T, u = DO @ V^T, un = DO @ VN^T into smem_raw, smem_u, smem_un.
    if (single_h && SAME_KV) {
      load_tile_to_smem<op_t>(smem_q,  q_batch,  nullptr, m0, T, 0, H, BM);
      load_tile_to_smem<op_t>(smem_do, do_batch, nullptr, m0, T, 0, H, BM);
      __syncthreads();
      gemm_32x32_k256<op_t, false>(smem_q,  smem_v,  smem_red, smem_raw, H);
      gemm_32x32_k256<op_t, false>(smem_do, smem_v,  smem_red, smem_u,   H);
      gemm_32x32_k256<op_t, false>(smem_do, smem_vn, smem_red, smem_un,  H);
    } else {
      for (int hk = 0; hk < H; hk += BH_TILE) {
        load_tile_to_smem<op_t>(smem_q,  q_batch,  nullptr, m0, T, hk, H, BM);
        load_tile_to_smem<op_t>(smem_do, do_batch, nullptr, m0, T, hk, H, BM);
        load_tile_to_smem<op_t>(smem_v,  k_batch,  k_idx_ptr, col_base, N, hk, H, BN);
        __syncthreads();
        const int k_len = min(BH_TILE, H - hk);
        if (hk == 0) {
          gemm_32x32_k256<op_t, false>(smem_q, smem_v, smem_red, smem_raw, k_len);
        } else {
          gemm_32x32_k256<op_t, true>(smem_q, smem_v, smem_red, smem_raw, k_len);
        }
        if (!SAME_KV) {
          load_tile_to_smem<op_t>(smem_v, v_batch, k_idx_ptr, col_base, N, hk, H, BN);
          __syncthreads();
        }
        load_tile_to_smem<op_t>(smem_vn, vn_batch, n_idx_ptr, col_base, N, hk, H, BN);
        __syncthreads();
        if (hk == 0) {
          gemm_32x32_k256<op_t, false>(smem_do, smem_v,  smem_red, smem_u,  k_len);
          gemm_32x32_k256<op_t, false>(smem_do, smem_vn, smem_red, smem_un, k_len);
        } else {
          gemm_32x32_k256<op_t, true>(smem_do, smem_v,  smem_red, smem_u,  k_len);
          gemm_32x32_k256<op_t, true>(smem_do, smem_vn, smem_red, smem_un, k_len);
        }
      }
      // Reload output-slice operands into SMEM (when single_h, smem_q/smem_do are already hk=0=h_base).
      if (!single_h) {
        load_tile_to_smem<op_t>(smem_q,  q_batch,  nullptr, m0, T, h_base, H, BM);
        load_tile_to_smem<op_t>(smem_do, do_batch, nullptr, m0, T, h_base, H, BM);
      }
      load_tile_to_smem<op_t>(smem_v, k_batch, k_idx_ptr, col_base, N, h_base, H, BN);
      __syncthreads();
    }

    // 2. Pointwise softmax backward across all 32x32 = 1024 entries (4 rows/warp;
    //    each warp owns one complete row r with lane = c = 0..31 so dcq reduces
    //    warp-locally with zero SMEM atomics!).
    float loc_dscale = 0.0f, loc_dcg = 0.0f;
    float loc_dkb = 0.0f;
    float loc_dck0 = 0.0f, loc_dck1 = 0.0f, loc_dck2 = 0.0f, loc_dck3 = 0.0f;
    for (int r = warp; r < BM; r += WARPS) {
      const int c = lane;
      const int r_glb = m0 + r;
      const int c_glb = col_base + c;
      const int idx = r * BN + c;
      const bool valid_rc = (r_glb < T) && (c_glb < N);
      float g_iq_v = 0.0f, g_ik_v = 0.0f, wsp_v = 0.0f, wi_v = 0.0f;
      float dcq0 = 0.0f, dcq1 = 0.0f, dcq2 = 0.0f, dcq3 = 0.0f;
      if (valid_rc) {
        const int pos = smem_pos[c];
        const int lim_a = SEQ ? r_glb : (INVALID_POS - 1);
        const int lim_i = SEQ ? r_glb : (T - 1);
        const bool allow = pos <= lim_a;
        const bool induct = pos < lim_i;
        if (allow || induct) {
          const float iq = smem_iq[r];
          const float ik = smem_ik[c];
          const float raw = smem_raw[idx] * iq * ik;
          const float s = raw * scale + smem_kb[c];
          float cc = 0.0f;
          #pragma unroll
          for (int j = 0; j < 4; ++j) cc = fmaf(smem_cq[r * 4 + j], smem_ck[c * 4 + j], cc);
          const float p = s + cg * cc;
          const float w_s = allow  ? expf(s - smem_lse[0 * BM + r]) : 0.0f;
          const float w_p = allow  ? expf(p - smem_lse[1 * BM + r]) : 0.0f;
          const float w_i = induct ? expf(s - smem_lse[2 * BM + r]) : 0.0f;
          const float u  = smem_u[idx];
          const float un = smem_un[idx];
          const float gp = pg * w_p * (u - smem_e[1 * BM + r]);
          const float g  = sg * w_s * (u - smem_e[0 * BM + r]) + gp
                         + ig * w_i * (un - smem_e[2 * BM + r]);
          g_iq_v = g * iq;
          g_ik_v = g * ik;
          wsp_v  = sg * w_s + pg * w_p;
          wi_v   = ig * w_i;
          if (hb == 0) {
            loc_dscale += g * raw;
            loc_dcg    += gp * cc;
            loc_dkb    += g;
            loc_dck0   += gp * smem_cq[r * 4 + 0];
            loc_dck1   += gp * smem_cq[r * 4 + 1];
            loc_dck2   += gp * smem_cq[r * 4 + 2];
            loc_dck3   += gp * smem_cq[r * 4 + 3];
            dcq0 = gp * smem_ck[c * 4 + 0];
            dcq1 = gp * smem_ck[c * 4 + 1];
            dcq2 = gp * smem_ck[c * 4 + 2];
            dcq3 = gp * smem_ck[c * 4 + 3];
          }
        }
      }
      smem_g_iq[r * S_STRIDE + c] = from_f32_elem<op_t>(g_iq_v);
      smem_g_ik[r * S_STRIDE + c] = from_f32_elem<op_t>(g_ik_v);
      smem_wsp[r * S_STRIDE + c]  = from_f32_elem<op_t>(wsp_v);
      smem_wi[r * S_STRIDE + c]   = from_f32_elem<op_t>(wi_v);
      if (hb == 0) {
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          dcq0 += __shfl_xor_sync(0xffffffffu, dcq0, mask);
          dcq1 += __shfl_xor_sync(0xffffffffu, dcq1, mask);
          dcq2 += __shfl_xor_sync(0xffffffffu, dcq2, mask);
          dcq3 += __shfl_xor_sync(0xffffffffu, dcq3, mask);
        }
        if (lane == 0) {
          smem_dcq[r * 4 + 0] = dcq0;
          smem_dcq[r * 4 + 1] = dcq1;
          smem_dcq[r * 4 + 2] = dcq2;
          smem_dcq[r * 4 + 3] = dcq3;
        }
      }
    }
    if (hb == 0) {
      if (loc_dkb != 0.0f) atomicAdd(&smem_dkb[lane], loc_dkb);
      if (loc_dck0 != 0.0f) atomicAdd(&smem_dck[lane * 4 + 0], loc_dck0);
      if (loc_dck1 != 0.0f) atomicAdd(&smem_dck[lane * 4 + 1], loc_dck1);
      if (loc_dck2 != 0.0f) atomicAdd(&smem_dck[lane * 4 + 2], loc_dck2);
      if (loc_dck3 != 0.0f) atomicAdd(&smem_dck[lane * 4 + 3], loc_dck3);
      // Warp-reduce loc_dscale and loc_dcg before one block-level SMEM atomicAdd.
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        loc_dscale += __shfl_xor_sync(0xffffffffu, loc_dscale, mask);
        loc_dcg    += __shfl_xor_sync(0xffffffffu, loc_dcg, mask);
      }
      if (lane == 0) {
        atomicAdd(&smem_scal_part[0], loc_dscale);
        atomicAdd(&smem_scal_part[1], loc_dcg);
      }
    }
    __syncthreads();

    // Flush DCQ[m0..m0+31] on hb == 0.
    if (hb == 0 && tid < BM * 4) {
      const int r = tid >> 2;
      const int j = tid & 3;
      const int r_glb = m0 + r;
      if (r_glb < T) {
        const float v = smem_dcq[tid] * cg;
        if (v != 0.0f) atomicAdd(&DCQ[(b64 * T + r_glb) * 4 + j], v);
      }
    }

    // 3. Tensor Core gradient GEMMs:
    //    - dq_tmp = smem_g_ik @ K  -> atomicAdd into DQ (ALWAYS needed!)
    //    - dk  += smem_g_iq^T @ Q  (skipped when PARTIAL && !need_kv_grad)
    //    - dv  += smem_wsp^T  @ DO
    //    - dvn += smem_wi^T   @ DO
    {
      float4 dq_tmp[8] = {};
      mma_smem32x32_b32x64<op_t, false>(dq_tmp, smem_g_ik, smem_v, w_m * 16, w_h * 64);
      const int r0_glb = m0 + w_m * 16 + gid;
      const int r1_glb = r0_glb + 8;
      const int h_warp = h_base + w_h * 64;
      #pragma unroll
      for (int hi = 0; hi < 8; ++hi) {
        const int c0 = h_warp + hi * 8 + 2 * tid4;
        const int c1 = c0 + 1;
        if (r0_glb < T) {
          const int64_t q_idx = (b64 * T + r0_glb) * H;
          if (c0 < H) atomicAdd(&DQ[q_idx + c0], dq_tmp[hi].x * scale);
          if (c1 < H) atomicAdd(&DQ[q_idx + c1], dq_tmp[hi].y * scale);
        }
        if (r1_glb < T) {
          const int64_t q_idx = (b64 * T + r1_glb) * H;
          if (c0 < H) atomicAdd(&DQ[q_idx + c0], dq_tmp[hi].z * scale);
          if (c1 < H) atomicAdd(&DQ[q_idx + c1], dq_tmp[hi].w * scale);
        }
      }
    }

    if (need_kv_grad) {
      mma_smem32x32_b32x64<op_t, true>(dk,  smem_g_iq, smem_q,  w_m * 16, w_h * 64);
      mma_smem32x32_b32x64<op_t, true>(dv,  smem_wsp,  smem_do, w_m * 16, w_h * 64);
      mma_smem32x32_b32x64<op_t, true>(dvn, smem_wi,   smem_do, w_m * 16, w_h * 64);
    }
    __syncthreads();
  }

  // Write DK, DV, DVN [B, N, H].
  const int c0_glb = col_base + w_m * 16 + gid;
  const int c1_glb = c0_glb + 8;
  const int h_warp = h_base + w_h * 64;
  #pragma unroll
  for (int hi = 0; hi < 8; ++hi) {
    const int hc0 = h_warp + hi * 8 + 2 * tid4;
    const int hc1 = hc0 + 1;
    if (c0_glb < N) {
      const int64_t k_idx = (b64 * N + c0_glb) * H;
      if (hc0 < H) {
        DK[k_idx + hc0]  = dk[hi].x * scale;
        DV[k_idx + hc0]  = dv[hi].x;
        DVN[k_idx + hc0] = dvn[hi].x;
      }
      if (hc1 < H) {
        DK[k_idx + hc1]  = dk[hi].y * scale;
        DV[k_idx + hc1]  = dv[hi].y;
        DVN[k_idx + hc1] = dvn[hi].y;
      }
    }
    if (c1_glb < N) {
      const int64_t k_idx = (b64 * N + c1_glb) * H;
      if (hc0 < H) {
        DK[k_idx + hc0]  = dk[hi].z * scale;
        DV[k_idx + hc0]  = dv[hi].z;
        DVN[k_idx + hc0] = dvn[hi].z;
      }
      if (hc1 < H) {
        DK[k_idx + hc1]  = dk[hi].w * scale;
        DV[k_idx + hc1]  = dv[hi].w;
        DVN[k_idx + hc1] = dvn[hi].w;
      }
    }
  }

  if (hb == 0) {
    if (tid < BN) {
      const int c = col_base + tid;
      if (c < N) {
        DKB[b64 * N + c] = smem_dkb[tid];
        #pragma unroll
        for (int j = 0; j < 4; ++j) DCK[(b64 * N + c) * 4 + j] = smem_dck[tid * 4 + j] * cg;
      }
    }
    if (tid == 0) {
      atomicAdd(&DPART[0], smem_scal_part[0]);
      atomicAdd(&DPART[1], smem_scal_part[1]);
    }
  }
}

inline size_t fwd_smem_bytes() {
  size_t off = 0;
  off += (BM + BN + BN) * H_STRIDE * sizeof(uint16_t);    // smem_q, smem_v, smem_vn
  off += (3 + 1) * BM * BN * sizeof(float);               // smem_red, smem_raw
  off += 3 * BN * sizeof(int);                            // krow, nrow, pos
  off += (2 * BN + 4 * BN + BM + 4 * BM) * sizeof(float); // ik, kb, ck, iq, cq
  return (off + 255u) & ~size_t(255u);
}

inline size_t bwd_smem_bytes() {
  size_t off = 0;
  off += (BN + BN + BM + BM) * H_STRIDE * sizeof(uint16_t); // v, vn, q, do
  off += (3 + 3) * BM * BN * sizeof(float);                 // raw, u, un, red (aliases g/w)
  off += 3 * BN * sizeof(int);                              // krow, nrow, pos
  off += (2 * BN + 4 * BN + BN + 4 * BN + BM + 4 * BM + 6 * BM + 4 * BM + 2) * sizeof(float);
  return (off + 255u) & ~size_t(255u);
}

inline bool arch_eligible(int device, size_t req_smem) {
  int major = 0, max_smem = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess || major < 8) {
    return false;
  }
  if (cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
    return false;
  }
  return static_cast<size_t>(max_smem) >= req_smem;
}

}  // namespace dabsn_flash3
