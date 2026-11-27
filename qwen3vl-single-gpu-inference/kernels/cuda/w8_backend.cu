
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

#define CHECK(call) do {                       \
    cudaError_t err = (call);                  \
    if (err != cudaSuccess) {                  \
        fprintf(stderr, "%s:%d: %s\n",         \
                __FILE__, __LINE__,            \
                cudaGetErrorString(err));      \
        exit(1);                              \
    }                                          \
} while (0)

using BF16 = __nv_bfloat16;

constexpr int THREADS = 128;


// ============================================================
// V0: 一个线程负责一个输出元素
// ============================================================

__global__ void w8_naive(
    const BF16* x,
    const int8_t* w,
    const float* s,
    BF16* y,
    int N,
    int K
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N)
        return;

    float acc = 0.0f;

    for (int k = 0; k < K; ++k) {
        float a = __bfloat162float(x[k]);
        float q = static_cast<float>(w[row * K + k]);

        acc = fmaf(q, a, acc);
    }

    y[row] = __float2bfloat16_rn(acc * s[row]);
}


// ============================================================
// V1: 一个 Block 协作计算一个输出元素
// ============================================================

__global__ void w8_block_reduce(
    const BF16* x,
    const int8_t* w,
    const float* s,
    BF16* y,
    int N,
    int K
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float partial[THREADS];

    float acc = 0.0f;

    // K 维分配给128个线程
    for (int k = tid; k < K; k += blockDim.x) {
        float a = __bfloat162float(x[k]);
        float q = static_cast<float>(w[row * K + k]);

        acc = fmaf(q, a, acc);
    }

    // 保存各线程的局部结果
    partial[tid] = acc;

    __syncthreads();

    // Shared Memory Tree Reduction
    for (int stride = THREADS / 2;
         stride > 0;
         stride /= 2) {

        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }

        __syncthreads();
    }

    // 最终输出
    if (tid == 0) {
        y[row] = __float2bfloat16_rn(
            partial[0] * s[row]
        );
    }
}


// ============================================================
// CUDA Event Benchmark
// ============================================================


// ============================================================
// Warp-level reduction
// ============================================================

__device__ __forceinline__
float warp_reduce_sum(float value) {

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(
            0xffffffff, value, offset
        );
    }

    return value;
}


// ============================================================
// V2: Block Reduction + Warp Shuffle
// ============================================================

__global__ void w8_block_shuffle(
    const BF16* x,
    const int8_t* w,
    const float* s,
    BF16* y,
    int N,
    int K
) {
    int row = blockIdx.x;

    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp = tid / 32;

    __shared__ float warp_sums[4];

    float acc = 0.0f;

    // 与 V1 保持相同的 K 维任务划分
    for (int k = tid; k < K; k += blockDim.x) {

        float a = __bfloat162float(x[k]);
        float q = static_cast<float>(w[row * K + k]);

        acc = fmaf(q, a, acc);
    }

    // 第一级：每个 Warp 内部归约
    acc = warp_reduce_sum(acc);

    if (lane == 0) {
        warp_sums[warp] = acc;
    }

    // 只进行一次 Block 级同步
    __syncthreads();

    // 第二级：Warp 0 归约4个部分和
    if (warp == 0) {

        float value =
            lane < 4 ? warp_sums[lane] : 0.0f;

        value = warp_reduce_sum(value);

        if (lane == 0) {
            y[row] = __float2bfloat16_rn(
                value * s[row]
            );
        }
    }
}


// ============================================================
// V3: One Warp per Output Row
// Four outputs per Block
// ============================================================

__global__ void w8_warp_row(
    const BF16* x,
    const int8_t* w,
    const float* s,
    BF16* y,
    int N,
    int K
) {
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    int row = blockIdx.x * 4 + warp;

    // 整个 Warp 的 row 相同，因此统一退出
    if (row >= N)
        return;

    float acc = 0.0f;

    for (int k = lane; k < K; k += 32) {

        float a = __bfloat162float(x[k]);
        float q = static_cast<float>(w[row * K + k]);

        acc = fmaf(q, a, acc);
    }

    acc = warp_reduce_sum(acc);

    if (lane == 0) {
        y[row] = __float2bfloat16_rn(
            acc * s[row]
        );
    }
}


// ============================================================
// Unpack signed INT8 from a packed uint32
// ============================================================

__device__ __forceinline__
float unpack_int8(unsigned int word, int index) {

    int q = int((word >> (index * 8)) & 255u);

    // Convert unsigned byte to signed INT8
    q = (q ^ 128) - 128;

    return static_cast<float>(q);
}


// ============================================================
// Unpack BF16 from a packed uint32
// ============================================================

__device__ __forceinline__
float unpack_bf16(unsigned int word, int index) {

    unsigned int bits =
        (word >> (index * 16)) & 0xffffu;

    return __uint_as_float(bits << 16);
}


// ============================================================
// V4: Chunk16 + 4 accumulators + scalar load
// V5: Chunk16 + 4 accumulators + vector load
//
// PACKED=false: V4
// PACKED=true:  V5
// ============================================================

template <bool PACKED>
__global__ void w8_chunk16(
    const BF16* x,
    const int8_t* w,
    const float* s,
    BF16* y,
    int N,
    int K
) {
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    int row = blockIdx.x * 4 + warp;

    if (row >= N)
        return;

    const int8_t* wr = w + size_t(row) * K;

    float acc[4] = {
        0.0f, 0.0f, 0.0f, 0.0f
    };

    constexpr int CHUNK = 16;
    constexpr int STRIDE = 32 * CHUNK;

    int base = lane * CHUNK;

    // CUDA allocations are aligned.
    // Check the actual row and activation pointers
    // before using 128-bit vector loads.
    bool aligned =
        ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0)
        &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);

    // --------------------------------------------------------
    // Complete 16-element chunks
    // --------------------------------------------------------

    for (; base + CHUNK <= K; base += STRIDE) {

        if constexpr (PACKED) {

            if (aligned) {

                // 16 INT8 weights = 16 bytes
                uint4 packed_w =
                    *reinterpret_cast<const uint4*>(
                        wr + base
                    );

                // 16 BF16 values = 32 bytes
                uint4 packed_x0 =
                    *reinterpret_cast<const uint4*>(
                        x + base
                    );

                uint4 packed_x1 =
                    *reinterpret_cast<const uint4*>(
                        x + base + 8
                    );

                unsigned int qw[4] = {
                    packed_w.x,
                    packed_w.y,
                    packed_w.z,
                    packed_w.w
                };

                unsigned int ax[8] = {
                    packed_x0.x,
                    packed_x0.y,
                    packed_x0.z,
                    packed_x0.w,
                    packed_x1.x,
                    packed_x1.y,
                    packed_x1.z,
                    packed_x1.w
                };

                #pragma unroll
                for (int j = 0; j < CHUNK; ++j) {

                    float q = unpack_int8(
                        qw[j / 4], j % 4
                    );

                    float a = unpack_bf16(
                        ax[j / 2], j % 2
                    );

                    acc[j % 4] = fmaf(
                        q, a, acc[j % 4]
                    );
                }

                continue;
            }
        }

        // V4 scalar path.
        // Also used by V5 for unaligned rows.

        #pragma unroll
        for (int j = 0; j < CHUNK; ++j) {

            float q =
                static_cast<float>(wr[base + j]);

            float a =
                __bfloat162float(x[base + j]);

            acc[j % 4] = fmaf(
                q, a, acc[j % 4]
            );
        }
    }


    // --------------------------------------------------------
    // Handle incomplete final chunk
    // --------------------------------------------------------

    #pragma unroll
    for (int j = 0; j < CHUNK; ++j) {

        if (base + j < K) {

            float q =
                static_cast<float>(wr[base + j]);

            float a =
                __bfloat162float(x[base + j]);

            acc[j % 4] = fmaf(
                q, a, acc[j % 4]
            );
        }
    }


    // Combine independent accumulators
    float value =
        (acc[0] + acc[1])
        +
        (acc[2] + acc[3]);

    // Warp reduction
    value = warp_reduce_sum(value);

    if (lane == 0) {
        y[row] = __float2bfloat16_rn(
            value * s[row]
        );
    }
}



// ============================================================
// C ABI wrapper
//
// Caller owns all GPU buffers.
// Caller supplies the CUDA stream.
// No allocation, copy, or device synchronization here.
// ============================================================

extern "C"
int w8_launch(
    const void* x,
    const void* w,
    const void* s,
    void* y,
    int N,
    int K,
    int version,
    void* stream_ptr
) {
    if (!x || !w || !s || !y || N <= 0 || K <= 0)
        return int(cudaErrorInvalidValue);

    cudaStream_t stream =
        reinterpret_cast<cudaStream_t>(stream_ptr);

    const BF16* xx = static_cast<const BF16*>(x);
    const int8_t* ww = static_cast<const int8_t*>(w);
    const float* ss = static_cast<const float*>(s);
    BF16* yy = static_cast<BF16*>(y);

    dim3 block(128);
    dim3 grid((N + 3) / 4);

    if (version == 3) {

        w8_warp_row<<<grid, block, 0, stream>>>(
            xx, ww, ss, yy, N, K
        );

    } else if (version == 5) {

        w8_chunk16<true><<<grid, block, 0, stream>>>(
            xx, ww, ss, yy, N, K
        );

    } else {
        return int(cudaErrorInvalidValue);
    }

    return int(cudaGetLastError());
}
