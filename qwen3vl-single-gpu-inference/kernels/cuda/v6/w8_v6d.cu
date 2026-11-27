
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


// ============================================================
// Multi-Warp per Row
// ============================================================

template<int K, int WPB, int WPR>
__global__
void w8_v6d(
    const BF16* x,
    const int8_t* w,
    const float* s,
    BF16* y,
    int N
) {
    constexpr int CHUNK = 16;
    constexpr int ACC = 4;

    constexpr int ROWS = WPB / WPR;

    static_assert(WPB % WPR == 0);
    static_assert(WPR == 2 || WPR == 4);
    static_assert(K % (32 * CHUNK * WPR) == 0);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    const int local_row = warp / WPR;
    const int part = warp % WPR;

    const int row =
        blockIdx.x * ROWS + local_row;

    const bool valid = row < N;

    constexpr int STEPS =
        K / (32 * CHUNK * WPR);

    __shared__ float partial[WPB];

    float acc[ACC] = {};

    // Invalid rows must still reach the block barrier.
    // Do not return early.

    if (valid) {

        const int8_t* wr =
            w + size_t(row) * K;

        #pragma unroll 1
        for (int step = 0;
             step < STEPS;
             ++step) {

            const int base =
                ((step * WPR + part) * 32
                 + lane) * CHUNK;

            unsigned int qw[4];
            unsigned int ax[8];

            load_words(wr + base, qw);
            load_words(x + base, ax);

            #pragma unroll
            for (int j = 0; j < CHUNK; ++j) {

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
    }

    float value =
        (acc[0] + acc[1])
        +
        (acc[2] + acc[3]);

    // First reduction: within each warp.
    value = warp_sum(value);

    if (lane == 0) {
        partial[warp] = value;
    }

    // All threads, including invalid rows,
    // must participate.
    __syncthreads();

    // Second reduction: across warps.
    if (valid && part == 0 && lane == 0) {

        const int offset = local_row * WPR;

        float total;

        if constexpr (WPR == 2) {

            total =
                partial[offset]
                + partial[offset + 1];

        } else {

            total =
                (partial[offset]
                 + partial[offset + 1])
                +
                (partial[offset + 2]
                 + partial[offset + 3]);
        }

        y[row] = __float2bfloat16_rn(
            total * s[row]
        );
    }
}


// ============================================================
// Specialized launch helper
// ============================================================

template<int K, int WPB, int WPR>
void launch_variant(
    const BF16* x,
    const int8_t* w,
    const float* s,
    BF16* y,
    int N,
    cudaStream_t stream
) {
    constexpr int ROWS = WPB / WPR;

    dim3 grid((N + ROWS - 1) / ROWS);
    dim3 block(WPB * 32);

    w8_v6d<K, WPB, WPR>
        <<<grid, block, 0, stream>>>(
            x, w, s, y, N
        );
}


template<int K>
int dispatch_variant(
    const BF16* x,
    const int8_t* w,
    const float* s,
    BF16* y,
    int N,
    int variant,
    cudaStream_t stream
) {
    #define LAUNCH(W, R) \
        launch_variant<K, W, R>( \
            x, w, s, y, N, stream \
        )

    switch (variant) {

        case 22: LAUNCH(2, 2); break;
        case 42: LAUNCH(4, 2); break;
        case 82: LAUNCH(8, 2); break;
        case 44: LAUNCH(4, 4); break;

        default:
            return int(cudaErrorInvalidValue);
    }

    #undef LAUNCH

    return int(cudaGetLastError());
}


// ============================================================
// C ABI
// ============================================================

extern "C"
int w8_v6d_launch(
    const void* x,
    const void* w,
    const void* s,
    void* y,
    int N,
    int K,
    int variant,
    void* stream_ptr
) {
    if (!x || !w || !s || !y || N <= 0)
        return int(cudaErrorInvalidValue);

    if (
        (reinterpret_cast<uintptr_t>(x) & 15u)
        ||
        (reinterpret_cast<uintptr_t>(w) & 15u)
        ||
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

    if (K == 4096) {

        return dispatch_variant<4096>(
            xx, ww, ss, yy,
            N, variant, stream
        );

    } else if (K == 12288) {

        return dispatch_variant<12288>(
            xx, ww, ss, yy,
            N, variant, stream
        );
    }

    return int(cudaErrorInvalidValue);
}


// ============================================================
// Occupancy API
// ============================================================

template<int K, int W, int R>
int query_d(int* blocks, int* regs, int* shared) {

    cudaFuncAttributes attr{};

    cudaError_t err = cudaFuncGetAttributes(
        &attr, w8_v6d<K, W, R>
    );

    if (err != cudaSuccess)
        return int(err);

    *regs = attr.numRegs;
    *shared = int(attr.sharedSizeBytes);

    return int(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            blocks,
            w8_v6d<K, W, R>,
            W * 32,
            0
        )
    );
}


template<int K>
int query_dispatch(
    int variant,
    int* blocks,
    int* regs,
    int* shared
) {
    switch (variant) {

        case 22:
            return query_d<K, 2, 2>(
                blocks, regs, shared
            );

        case 42:
            return query_d<K, 4, 2>(
                blocks, regs, shared
            );

        case 82:
            return query_d<K, 8, 2>(
                blocks, regs, shared
            );

        case 44:
            return query_d<K, 4, 4>(
                blocks, regs, shared
            );

        default:
            return int(cudaErrorInvalidValue);
    }
}


extern "C"
int w8_v6d_occupancy(
    int K,
    int variant,
    int* blocks,
    int* regs,
    int* shared
) {
    if (!blocks || !regs || !shared)
        return int(cudaErrorInvalidValue);

    if (K == 4096)
        return query_dispatch<4096>(
            variant, blocks, regs, shared
        );

    if (K == 12288)
        return query_dispatch<12288>(
            variant, blocks, regs, shared
        );

    return int(cudaErrorInvalidValue);
}

