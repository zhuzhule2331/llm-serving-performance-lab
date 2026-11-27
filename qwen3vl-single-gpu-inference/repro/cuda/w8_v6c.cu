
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

template<int K, int WPB>
__global__
void w8_v6c(
    const BF16* x,
    const int8_t* w,
    const float* s,
    BF16* y,
    int N
) {
    constexpr int CHUNK = 16;
    constexpr int ACC = 4;

    static_assert(
        WPB == 1 ||
        WPB == 2 ||
        WPB == 4 ||
        WPB == 8
    );

    static_assert(
        ACC == 1 ||
        ACC == 2 ||
        ACC == 4 ||
        ACC == 8
    );

    static_assert(
        CHUNK == 4 ||
        CHUNK == 8 ||
        CHUNK == 16
    );

    static_assert(
        K % (32 * CHUNK) == 0
    );

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    const int row =
        blockIdx.x * WPB + warp;

    if (row >= N)
        return;

    const int8_t* wr =
        w + size_t(row) * K;

    constexpr int STEPS =
        K / (32 * CHUNK);

    float acc[ACC] = {};

    // Keep the outer loop policy identical
    // across the three Chunk configurations.

    #pragma unroll 1
    for (int step = 0;
         step < STEPS;
         ++step) {

        int base =
            step * 32 * CHUNK
            + lane * CHUNK;

        unsigned int qw[CHUNK / 4];

        unsigned int ax[CHUNK / 2];

        load_words(wr + base, qw);
        load_words(x + base, ax);

        #pragma unroll
        for (int j = 0;
             j < CHUNK;
             ++j) {

            float q = unpack_q(
                qw[j / 4],
                j % 4
            );

            float a = unpack_x(
                ax[j / 2],
                j % 2
            );

            acc[j % ACC] = fmaf(
                q,
                a,
                acc[j % ACC]
            );
        }
    }

    // Compile-time balanced reduction.
    #pragma unroll
    for (int stride = 1;
         stride < ACC;
         stride *= 2) {

        #pragma unroll
        for (int i = 0;
             i < ACC;
             i += 2 * stride) {

            acc[i] += acc[i + stride];
        }
    }

    float value = acc[0];

    value = warp_sum(value);

    if (lane == 0) {

        y[row] = __float2bfloat16_rn(
            value * s[row]
        );
    }
}


// ============================================================
// C ABI dispatch
// ============================================================

extern "C"
int w8_v6c_launch(
    const void* x,
    const void* w,
    const void* s,
    void* y,
    int N,
    int K,
    int warps,
    void* stream_ptr
) {
    if (!x || !w || !s || !y || N <= 0)
        return int(cudaErrorInvalidValue);

    if (K != 4096 && K != 12288)
        return int(cudaErrorInvalidValue);

    // All specialized paths require aligned buffers.
    if (
        (reinterpret_cast<uintptr_t>(x) & 15u)
        ||
        (reinterpret_cast<uintptr_t>(w) & 15u)
    )
        return int(cudaErrorInvalidValue);

    if (
        (reinterpret_cast<uintptr_t>(s) & 3u)
        ||
        (reinterpret_cast<uintptr_t>(y) & 1u)
    )
        return int(cudaErrorInvalidValue);

    const BF16* xx =
        static_cast<const BF16*>(x);

    const int8_t* ww =
        static_cast<const int8_t*>(w);

    const float* ss =
        static_cast<const float*>(s);

    BF16* yy =
        static_cast<BF16*>(y);

    cudaStream_t stream =
        reinterpret_cast<cudaStream_t>(
            stream_ptr
        );



    if (
        warps != 1 &&
        warps != 2 &&
        warps != 4 &&
        warps != 8
    )
        return int(cudaErrorInvalidValue);

    dim3 block(warps * 32);

    dim3 grid(
        (N + warps - 1) / warps
    );

    #define LAUNCH(KV, WV) \
        w8_v6c<KV, WV><<<grid, block, 0, stream>>>( \
            xx, ww, ss, yy, N \
        )

    if (K == 4096) {

        switch (warps) {
            case 1: LAUNCH(4096, 1); break;
            case 2: LAUNCH(4096, 2); break;
            case 4: LAUNCH(4096, 4); break;
            case 8: LAUNCH(4096, 8); break;
        }

    } else {

        switch (warps) {
            case 1: LAUNCH(12288, 1); break;
            case 2: LAUNCH(12288, 2); break;
            case 4: LAUNCH(12288, 4); break;
            case 8: LAUNCH(12288, 8); break;
        }
    }

    #undef LAUNCH

    return int(cudaGetLastError());
}


template<int K, int WPB>
int query_kernel(
    int* blocks,
    int* regs,
    int* max_threads
) {
    cudaError_t err;

    cudaFuncAttributes attr{};

    err = cudaFuncGetAttributes(
        &attr,
        w8_v6c<K, WPB>
    );

    if (err != cudaSuccess)
        return int(err);

    *regs = attr.numRegs;

    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks,
        w8_v6c<K, WPB>,
        WPB * 32,
        0
    );

    if (err != cudaSuccess)
        return int(err);

    int device = 0;

    err = cudaGetDevice(&device);

    if (err != cudaSuccess)
        return int(err);

    cudaDeviceProp prop{};

    err = cudaGetDeviceProperties(
        &prop,
        device
    );

    if (err != cudaSuccess)
        return int(err);

    *max_threads =
        prop.maxThreadsPerMultiProcessor;

    return int(cudaSuccess);
}


extern "C"
int w8_v6c_occupancy(
    int K,
    int warps,
    int* blocks,
    int* regs,
    int* max_threads
) {
    if (!blocks || !regs || !max_threads)
        return int(cudaErrorInvalidValue);

    #define QUERY(KV, WV) \
        return query_kernel<KV, WV>( \
            blocks, regs, max_threads \
        )

    if (K == 4096) {

        switch (warps) {
            case 1: QUERY(4096, 1);
            case 2: QUERY(4096, 2);
            case 4: QUERY(4096, 4);
            case 8: QUERY(4096, 8);
        }

    } else if (K == 12288) {

        switch (warps) {
            case 1: QUERY(12288, 1);
            case 2: QUERY(12288, 2);
            case 4: QUERY(12288, 4);
            case 8: QUERY(12288, 8);
        }
    }

    #undef QUERY

    return int(cudaErrorInvalidValue);
}

