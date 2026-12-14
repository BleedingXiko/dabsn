#include <cuda_runtime.h>
#include <stdint.h>

namespace dabsn_mma {
// One block per 16*NTILES recurrent outputs. Each warp owns interleaved K tiles.
// A = [16,K] rows of weights (packed per 16x16 tile), B = [K,8] transposed input,
// C = [16,8] FP32 accumulator.
//
// Multi-output tiling (NTILES=2 -> 32 outputs/block) halves input X loads from
// L2/DRAM by reusing each loaded X fragment across two 16-row weight tiles.
// GROUPS up to 8 covers up to B=64 in a single Y-block, eliminating redundant
// full-weight reads across Y-blocks at medium/large training batches.
template <int WARPS, bool BF, int GROUPS, int NTILES = 1>
__global__ void small_mma(const unsigned* __restrict__ x,
                          const unsigned* __restrict__ w,
                          float* __restrict__ y,
                          int batch, int k, int n) {
#if __CUDA_ARCH__ >= 800
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group_id = lane >> 2;
  const int pair = lane & 3;
  const int first = blockIdx.y * (8 * GROUPS);
  const int stride = k / 2;
  const int k_tiles = k / 16;
  const auto* vectors = reinterpret_cast<const uint4*>(w);

  float4 accum[NTILES][GROUPS] = {};

  for (int j = warp * 8 + pair; j < stride; j += 8 * WARPS) {
    const int kt = j >> 3;
    // Load input X fragments for all GROUPS once and reuse across NTILES.
    unsigned vx0[GROUPS];
    unsigned vx1[GROUPS];
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
      const int b = first + 8 * g + group_id;
      const unsigned* v = x + int64_t(b < batch ? b : 0) * stride + j;
      vx0[g] = v[0];
      vx1[g] = v[4];
    }

    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      const int64_t n_tile_idx = int64_t(blockIdx.x) * NTILES + nt;
      const uint4 a = vectors[(n_tile_idx * k_tiles + kt) * 32 + lane];
      const unsigned a0 = a.x, a1 = a.y, a2 = a.z, a3 = a.w;

      #pragma unroll
      for (int g = 0; g < GROUPS; ++g) {
        float4& c = accum[nt][g];
        #define MMA(T) asm volatile( \
          "mma.sync.aligned.m16n8k16.row.col.f32." T "." T ".f32 " \
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
          : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w) \
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(vx0[g]), "r"(vx1[g]))
        if constexpr (BF) { MMA("bf16"); } else { MMA("f16"); }
        #undef MMA
      }
    }
  }

  // Reduce WARPS partials in shared memory, one NTILE at a time to keep SMEM small.
  __shared__ float4 partial[GROUPS][WARPS][32];
  #pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
      partial[g][warp][lane] = accum[nt][g];
    }
    __syncthreads();
    const int row = (blockIdx.x * NTILES + nt) * 16 + group_id;
    // Handle both GROUPS <= WARPS and GROUPS > WARPS cleanly.
    for (int g = warp; g < GROUPS; g += WARPS) {
      float4 sum = partial[g][0][lane];
      #pragma unroll
      for (int i = 1; i < WARPS; ++i) {
        const float4 p = partial[g][i][lane];
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
      }
      const int64_t col = first + 8 * g + pair * 2;
      if (col < batch) {
        y[col * n + row] = sum.x;
        y[col * n + row + 8] = sum.z;
      }
      if (col + 1 < batch) {
        y[(col + 1) * n + row] = sum.y;
        y[(col + 1) * n + row + 8] = sum.w;
      }
    }
    if constexpr (NTILES > 1) {
      if (nt + 1 < NTILES) __syncthreads();
    }
  }
#endif
}

// Mode encoding:
//   4, 8, 16       -> NTILES=1, max GROUPS=4 (original proven schedules)
//   104, 108       -> NTILES=1, GROUPS=8 when b > 32 (single Y-block up to B=64)
//   204, 208       -> NTILES=2 (32 outputs/block), GROUPS up to 4 (halves X traffic)
//   214, 218       -> NTILES=2 (32 outputs/block), GROUPS=8 when b > 32 (halves X and W traffic)
inline int launch(const unsigned* x, const unsigned* w, float* y, int b, int k, int n,
                  int mode, int bf, cudaStream_t s) {
  if (k <= 0 || n <= 0 || b < 1 || b > 65535 * 64 || k % 16 || n % 16 || uintptr_t(w) % 16)
    return -1;
  #define TILE(W, G, NT) do { \
    dim3 grid(n / (16 * NT), (b + 8 * G - 1) / (8 * G)); \
    if (bf) small_mma<W, true, G, NT><<<grid, W * 32, 0, s>>>(x, w, y, b, k, n); \
    else small_mma<W, false, G, NT><<<grid, W * 32, 0, s>>>(x, w, y, b, k, n); \
  } while (false)

  #define RUN1(W) case W: \
    if (b <= 8) TILE(W, 1, 1); else if (b <= 16) TILE(W, 2, 1); else TILE(W, 4, 1); break
  #define RUN1_G8(W) case (100 + W): \
    if (b <= 8) TILE(W, 1, 1); else if (b <= 16) TILE(W, 2, 1); \
    else if (b <= 32) TILE(W, 4, 1); else TILE(W, 8, 1); break
  #define RUN2(W) case (200 + W): \
    if (n % 32 != 0) return -1; \
    if (b <= 8) TILE(W, 1, 2); else if (b <= 16) TILE(W, 2, 2); else TILE(W, 4, 2); break
  #define RUN2_G8(W) case (210 + W): \
    if (n % 32 != 0) return -1; \
    if (b <= 8) TILE(W, 1, 2); else if (b <= 16) TILE(W, 2, 2); \
    else if (b <= 32) TILE(W, 4, 2); else TILE(W, 8, 2); break

  switch (mode) {
    RUN1(4); RUN1(8); RUN1(16);
    RUN1_G8(4); RUN1_G8(8);
    RUN2(4); RUN2(8);
    RUN2_G8(4); RUN2_G8(8);
    default: return -1;
  }
  #undef RUN2_G8
  #undef RUN2
  #undef RUN1_G8
  #undef RUN1
  #undef TILE
  return int(cudaPeekAtLastError());
}

}  // namespace dabsn_mma
