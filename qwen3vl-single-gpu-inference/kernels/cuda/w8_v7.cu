
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

using BF16 = __nv_bfloat16;

constexpr int THREADS = 128;
constexpr int WARPS = THREADS / 32;


// ============================================================
// Packed INT8 / BF16 conversion
// ============================================================

__device__ __forceinline__
float unpack_q(unsigned int word, int i) {

    int q = int((word >> (8 * i)) & 255u);

    return float((q ^ 128) - 128);
}

__device__ __forceinline__
float unpack_x(unsigned int word, int i) {

    unsigned int bits =
        (word >> (16 * i)) & 65535u;

    return __uint_as_float(bits << 16);
}


// ============================================================
// Vectorized loading
//
// WORDS = 1: 32-bit
// WORDS = 2: 64-bit
// WORDS = 4: 128-bit
// WORDS = 8: two 128-bit loads
// ============================================================

template<int WORDS>
__device__ __forceinline__
void load_words(
    const void* ptr,
    unsigned int (&dst)[WORDS]
) {
    if constexpr (WORDS == 1) {

        dst[0] =
            *reinterpret_cast<
                const unsigned int*
            >(ptr);

    } else if constexpr (WORDS == 2) {

        uint2 v =
            *reinterpret_cast<const uint2*>(ptr);

        dst[0] = v.x;
        dst[1] = v.y;

    } else if constexpr (WORDS == 4) {

        uint4 v =
            *reinterpret_cast<const uint4*>(ptr);

        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;

    } else if constexpr (WORDS == 8) {

        const uint4* p =
            reinterpret_cast<const uint4*>(ptr);

        uint4 a = p[0];
        uint4 b = p[1];

        dst[0] = a.x;
        dst[1] = a.y;
        dst[2] = a.z;
        dst[3] = a.w;

        dst[4] = b.x;
        dst[5] = b.y;
        dst[6] = b.z;
        dst[7] = b.w;
    }
}


// ============================================================
// Warp reduction
// ============================================================

__device__ __forceinline__
float warp_sum(float value) {

    #pragma unroll
    for (int offset = 16;
         offset > 0;
         offset >>= 1) {

        value += __shfl_down_sync(
            0xffffffff,
            value,
            offset
        );
    }

    return value;
}


// ============================================================
// V6A:
// Static K + configurable Chunk + fixed four accumulators
// ============================================================


#include <cmath>

// ============================================================
// Fixed Qwen3-VL MLP dimensions
// ============================================================

constexpr int V7_K = 4096;
constexpr int V7_I = 12288;


// Preserve the rounding boundaries of:
// BF16 gate -> BF16 SiLU -> BF16 multiply.

__device__ __forceinline__
BF16 swiglu_value(float g, float u) {

    float a = g / (1.0f + expf(-g));

    BF16 a_bf16 = __float2bfloat16_rn(a);

    return __float2bfloat16_rn(
        __bfloat162float(a_bf16) * u
    );
}


// ============================================================
// V7A-1: Elementwise-only fusion
// ============================================================

__global__
void swiglu_only(
    const BF16* gu,
    BF16* mid
) {
    int i =
        blockIdx.x * blockDim.x
        + threadIdx.x;

    if (i >= V7_I)
        return;

    float g = __bfloat162float(
        gu[i]
    );

    float u = __bfloat162float(
        gu[V7_I + i]
    );

    mid[i] = swiglu_value(g, u);
}


// ============================================================
// V7A-2: Gate/Up GEMV + SwiGLU fusion
//
// One block = one intermediate output
// Warp 0 computes gate
// Warp 1 computes up
// ============================================================

__global__
void w8_v7_fused(
    const BF16* x,
    const int8_t* w,
    const float* s,
    BF16* mid
) {
    constexpr int CHUNK = 16;
    constexpr int ACC = 4;

    constexpr int STEPS =
        V7_K / (32 * CHUNK);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    const int i = blockIdx.x;

    // Gate and Up are stored as two row groups.
    const int row = i + warp * V7_I;

    const int8_t* wr =
        w + size_t(row) * V7_K;

    __shared__ float values[2];

    float acc[ACC] = {};

    #pragma unroll 1
    for (int step = 0;
         step < STEPS;
         ++step) {

        int base =
            step * 32 * CHUNK
            + lane * CHUNK;

        unsigned int qw[4];
        unsigned int ax[8];

        load_words(wr + base, qw);
        load_words(x + base, ax);

        #pragma unroll
        for (int j = 0;
             j < CHUNK;
             ++j) {

            float q = unpack_q(
                qw[j / 4], j % 4
            );

            float a = unpack_x(
                ax[j / 2], j % 2
            );

            acc[j % ACC] = fmaf(
                q, a, acc[j % ACC]
            );
        }
    }

    float value =
        (acc[0] + acc[1])
        +
        (acc[2] + acc[3]);

    value = warp_sum(value);

    if (lane == 0) {

        // Match the BF16 output of each
        // unfused quantized linear.
        BF16 rounded =
            __float2bfloat16_rn(
                value * s[row]
            );

        values[warp] =
            __bfloat162float(rounded);
    }

    __syncthreads();

    if (threadIdx.x == 0) {

        mid[i] = swiglu_value(
            values[0],
            values[1]
        );
    }
}


// ============================================================
// C ABI: elementwise fusion
// ============================================================

extern "C"
int swiglu_launch(
    const void* gu,
    void* mid,
    void* stream_ptr
) {
    if (!gu || !mid)
        return int(cudaErrorInvalidValue);

    if (
        (reinterpret_cast<uintptr_t>(gu) & 1u)
        ||
        (reinterpret_cast<uintptr_t>(mid) & 1u)
    )
        return int(cudaErrorInvalidValue);

    cudaStream_t stream =
        reinterpret_cast<cudaStream_t>(
            stream_ptr
        );

    swiglu_only
        <<<(V7_I + 255) / 256, 256, 0, stream>>>(
            static_cast<const BF16*>(gu),
            static_cast<BF16*>(mid)
        );

    return int(cudaGetLastError());
}


// ============================================================
// C ABI: full Gate/Up fusion
// ============================================================

extern "C"
int w8_v7_launch(
    const void* x,
    const void* w,
    const void* s,
    void* mid,
    void* stream_ptr
) {
    if (!x || !w || !s || !mid)
        return int(cudaErrorInvalidValue);

    if (
        (reinterpret_cast<uintptr_t>(x) & 15u)
        ||
        (reinterpret_cast<uintptr_t>(w) & 15u)
        ||
        (reinterpret_cast<uintptr_t>(s) & 3u)
        ||
        (reinterpret_cast<uintptr_t>(mid) & 1u)
    )
        return int(cudaErrorInvalidValue);

    cudaStream_t stream =
        reinterpret_cast<cudaStream_t>(
            stream_ptr
        );

    // Exactly 12288 blocks, 64 threads/block.
    w8_v7_fused<<<V7_I, 64, 0, stream>>>(
        static_cast<const BF16*>(x),
        static_cast<const int8_t*>(w),
        static_cast<const float*>(s),
        static_cast<BF16*>(mid)
    );

    return int(cudaGetLastError());
}

