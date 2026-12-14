// FP32 small-batch recurrent product Y[B,K] @ W[N,K].T.
// One warp owns one output channel. Each weight vector feeds all lanes
// of the batch, with no inter-warp reduction or global scratch.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace dabsn_gemv {
// Packed 16-bit operands, independent FP32 sums. BPTT uses the same
// row-major loop for [2H,H] forward weights and [H,2H] reverse weights.
__device__ inline float2 unpack(__half2 x) { return __half22float2(x); }
__device__ inline float2 unpack(__nv_bfloat162 x) { return __bfloat1622float2(x); }

template<int B, typename Pair>
__global__ void product16(const Pair* __restrict__ x, const Pair* __restrict__ w,
                          float* __restrict__ out, int pairs, int n) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n) return;
    const Pair* wr = w + int64_t(row) * pairs;
    float acc[B] = {};
    for (int j = lane; j < pairs; j += 32) {
        float2 a = unpack(wr[j]);
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            float2 v = unpack(x[b * pairs + j]);
            acc[b] = fmaf(a.x, v.x, acc[b]);
            acc[b] = fmaf(a.y, v.y, acc[b]);
        }
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            acc[b] += __shfl_down_sync(0xffffffff, acc[b], d);
        if (lane == 0) out[b * n + row] = acc[b];
    }
}

template<typename Pair>
inline int launch16(const void* x, const void* w, float* y, int b, int k, int n,
                    cudaStream_t stream) {
    if (k <= 0 || n <= 0 || k % 2 || uintptr_t(x) % 4 || uintptr_t(w) % 4) return -1;
    const auto* xp = static_cast<const Pair*>(x);
    const auto* wp = static_cast<const Pair*>(w);
    #define GEMV16(B) case B: product16<B,Pair><<<(n+3)/4,128,0,stream>>>(xp,wp,y,k/2,n); break
    switch (b) {
        GEMV16(1); GEMV16(2); GEMV16(3); GEMV16(4);
        GEMV16(5); GEMV16(6); GEMV16(7); GEMV16(8);
        default: return -1;
    }
    #undef GEMV16
    return int(cudaPeekAtLastError());
}

template<int B, bool Vector, int Unroll = 1>
__global__ void product(const float* __restrict__ x, const float* __restrict__ w,
                        float* __restrict__ out, int k, int n) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n) return;
    const float* wr = w + int64_t(row) * k;
    float acc[B] = {};
    if constexpr (Vector) {
        // Expose independent loads without reassociating the FP32 FMAs.
        #pragma unroll Unroll
        for (int j = lane; j < k / 4; j += 32) {
            float4 a = reinterpret_cast<const float4*>(wr)[j];
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                float4 v = reinterpret_cast<const float4*>(x + b * k)[j];
                acc[b] = fmaf(a.x, v.x, acc[b]);
                acc[b] = fmaf(a.y, v.y, acc[b]);
                acc[b] = fmaf(a.z, v.z, acc[b]);
                acc[b] = fmaf(a.w, v.w, acc[b]);
            }
        }
    } else {
        for (int j = lane; j < k; j += 32) {
            float a = wr[j];
            #pragma unroll
            for (int b = 0; b < B; ++b)
                acc[b] = fmaf(a, x[b * k + j], acc[b]);
        }
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            acc[b] += __shfl_down_sync(0xffffffff, acc[b], d);
        if (lane == 0) out[b * n + row] = acc[b];
    }
}
}

static inline int launch_recurrent_fp32(const float* x, const float* w, float* y,
                                        int b, int k, int n, cudaStream_t stream, bool pipeline) {
    if (k <= 0 || n <= 0 || k > INT32_MAX / 8 || n > INT32_MAX / 8) return -1;
    const bool vec = !(k % 4 || uintptr_t(x) % 16 || uintptr_t(w) % 16);
    const int blocks = (n + 3) / 4;
    #define LAUNCH(B) case B: \
        if (vec && pipeline) dabsn_gemv::product<B,true,2><<<(n+7)/8,256,0,stream>>>(x,w,y,k,n); \
        else if (vec) dabsn_gemv::product<B,true><<<blocks,128,0,stream>>>(x,w,y,k,n); \
        else dabsn_gemv::product<B,false><<<blocks,128,0,stream>>>(x,w,y,k,n); break
    switch (b) {
        LAUNCH(1); LAUNCH(2); LAUNCH(3); LAUNCH(4);
        LAUNCH(5); LAUNCH(6); LAUNCH(7); LAUNCH(8);
        default: return -1;
    }
    #undef LAUNCH
    return int(cudaPeekAtLastError());
}

extern "C" int dabsn_recurrent_gemv(const float* x, const float* w, float* y,
                                   int b, int k, int n, cudaStream_t stream) {
    return launch_recurrent_fp32(x, w, y, b, k, n, stream, false);
}
