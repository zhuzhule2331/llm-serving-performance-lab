
#include <cuda_runtime.h>

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination_clamp.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <set>
#include <thread>
#include <vector>

#define CUDA_CHECK(call) do {                    \
    cudaError_t err = (call);                    \
    if (err != cudaSuccess) {                    \
        std::fprintf(stderr,                    \
            "CUDA error line %d: %s\n",          \
            __LINE__, cudaGetErrorString(err));  \
        std::exit(1);                           \
    }                                           \
} while (0)

#define CUTLASS_CHECK(call) do {                 \
    cutlass::Status status = (call);             \
    if (status != cutlass::Status::kSuccess) {   \
        std::fprintf(stderr,                    \
            "CUTLASS error line %d status=%d\n", \
            __LINE__, int(status));             \
        std::exit(2);                           \
    }                                           \
} while (0)

constexpr int METHODS = 2;
constexpr int ROUNDS = 4;
constexpr int BATCHES = 20;
constexpr int NODES = 5;

const char* NAMES[METHODS] = {
    "CUTLASS_LARGE",
    "CUTLASS_SMALL"
};


// ============================================================
// 1. CUTLASS GEMM configuration
//
// A: [M,K] row-major
// W: [N,K] row-major
//
// Interpret W as B: [K,N] column-major.
// No explicit weight transpose is necessary.
//
// D = A @ W.T + beta * C
// ============================================================

using Epilogue =
    cutlass::epilogue::thread::LinearCombinationClamp<
        int32_t,
        4,
        int32_t,
        int32_t
    >;

template<int TM, int WM, int STAGES>
using GemmConfig =
    cutlass::gemm::device::Gemm<
        int8_t,
        cutlass::layout::RowMajor,

        int8_t,
        cutlass::layout::ColumnMajor,

        int32_t,
        cutlass::layout::RowMajor,

        int32_t,

        cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80,

        cutlass::gemm::GemmShape<TM, 128, 64>,
        cutlass::gemm::GemmShape<WM, 64, 64>,
        cutlass::gemm::GemmShape<16, 8, 32>,

        Epilogue,

        cutlass::gemm::threadblock::
            GemmIdentityThreadblockSwizzle<>,

        STAGES
    >;

using GemmLarge = GemmConfig<128, 64, 3>;
using GemmSmall = GemmConfig<64, 32, 4>;


// ============================================================
// 2. Deterministic input generation
//
// Generate inputs directly on GPU.
// CPU independently reconstructs reference values.
// ============================================================

__host__ __device__
uint32_t hash32(uint32_t x) {

    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;

    return x;
}

__host__ __device__
int8_t a_value(uint32_t i, uint32_t seed) {

    if (seed == 911u)
        return i % 3 == 0 ? -128 : 127;

    return int8_t(
        int(hash32(i ^ seed) & 255u) - 128
    );
}

__host__ __device__
int8_t w_value(uint32_t i, uint32_t seed) {

    if (seed == 911u)
        return i % 5 == 0 ? 127 : -128;

    return int8_t(
        int(hash32(
            i ^ seed ^ 0x9e3779b9u
        ) & 255u) - 128
    );
}

__host__ __device__
int32_t c_value(uint32_t i, uint32_t seed) {

    return int32_t(
        hash32(i + seed) % 4001u
    ) - 2000;
}

__global__
void init_inputs(
    int8_t* a,
    int8_t* w,
    int32_t* c,
    int na,
    int nw,
    int nc,
    uint32_t seed
) {

    int i = blockIdx.x * blockDim.x
            + threadIdx.x;

    int stride = gridDim.x * blockDim.x;

    for (int p = i; p < na; p += stride)
        a[p] = a_value(p, seed);

    for (int p = i; p < nw; p += stride)
        w[p] = w_value(p, seed);

    for (int p = i; p < nc; p += stride)
        c[p] = c_value(p, seed);
}


// ============================================================
// 3. Independent INT64 CPU reference
// ============================================================

int32_t reference_element(
    int index,
    int n,
    int k,
    uint32_t seed,
    int beta
) {

    int row = index / n;
    int col = index % n;

    int64_t acc =
        int64_t(beta) * c_value(index, seed);

    for (int j = 0; j < k; ++j) {

        acc +=
            int64_t(a_value(row * k + j, seed))
            *
            int64_t(w_value(col * k + j, seed));
    }

    assert(
        acc >= std::numeric_limits<int32_t>::min()
    );

    assert(
        acc <= std::numeric_limits<int32_t>::max()
    );

    return int32_t(acc);
}


// ============================================================
// 4. Validation indices
//
// Small matrices: exhaustive CPU comparison.
// Large matrices: 257 random output positions plus
// boundary positions around relevant Tile sizes.
// ============================================================

std::set<int> validation_indices(
    int m,
    int n,
    bool exhaustive
) {

    std::set<int> indices;

    if (exhaustive) {

        for (int i = 0; i < m * n; ++i)
            indices.insert(i);

        return indices;
    }

    const int rows[] = {
        0, 1, 31, 32, 63, 64,
        127, 128, m - 1
    };

    const int cols[] = {
        0, 1, 63, 64, 127, 128, n - 1
    };

    for (int row : rows) {

        for (int col : cols) {

            if (row >= 0 && row < m &&
                col >= 0 && col < n) {

                indices.insert(row * n + col);
            }
        }
    }

    size_t target = std::min(
        size_t(m) * n,
        indices.size() + 257
    );

    std::mt19937 rng(
        20261125u + m * 17u + n
    );

    std::uniform_int_distribution<int>
        dist(0, m * n - 1);

    while (indices.size() < target)
        indices.insert(dist(rng));

    return indices;
}


// ============================================================
// 5. Safe output readback
//
// Explicit synchronization and 1 MiB chunks.
// ============================================================

std::vector<int32_t> read_output(
    int32_t* d,
    int count,
    cudaStream_t stream
) {

    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> host(
        count, 0x5a5a5a5a
    );

    constexpr size_t CHUNK =
        1024 * 1024 / sizeof(int32_t);

    for (size_t offset = 0;
         offset < host.size();
         offset += CHUNK) {

        size_t length = std::min(
            CHUNK,
            host.size() - offset
        );

        CUDA_CHECK(cudaMemcpy(
            host.data() + offset,
            d + offset,
            length * sizeof(int32_t),
            cudaMemcpyDeviceToHost
        ));
    }

    return host;
}

void validate_reference(
    const char* label,
    const char* method,
    const std::vector<int32_t>& actual,
    const std::set<int>& indices,
    int m,
    int n,
    int k,
    uint32_t seed,
    int beta
) {

    size_t errors = 0;

    for (int index : indices) {

        int32_t ref = reference_element(
            index, n, k, seed, beta
        );

        if (actual[index] != ref) {

            if (errors < 5) {

                std::printf(
                    "Mismatch index=%d "
                    "actual=%d ref=%d\n",
                    index,
                    actual[index],
                    ref
                );
            }

            ++errors;
        }
    }

    std::printf(
        "%s %s M=%d N=%d K=%d "
        "seed=%u beta=%d exact=%zu/%zu errors=%zu\n",
        label, method,
        m, n, k,
        seed, beta,
        indices.size() - errors,
        indices.size(),
        errors
    );

    assert(errors == 0);
}


// ============================================================
// 6. CUTLASS runner
//
// Initialize outside the timed region.
// Capture only the GEMM operation.
// ============================================================

template<class Gemm>
struct Runner {

    Gemm op;

    void* workspace = nullptr;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    void setup(
        int m,
        int n,
        int k,
        int beta,
        int8_t* a,
        int8_t* w,
        int32_t* c,
        int32_t* d,
        cudaStream_t stream
    ) {

        typename Gemm::Arguments args(
            {m, n, k},
            {a, k},
            {w, k},
            {c, n},
            {d, n},
            {1, beta},
            1
        );

        CUTLASS_CHECK(
            Gemm::can_implement(args)
        );

        size_t bytes =
            Gemm::get_workspace_size(args);

        if (bytes > 0) {

            CUDA_CHECK(cudaMalloc(
                &workspace, bytes
            ));
        }

        CUTLASS_CHECK(
            op.initialize(
                args, workspace, stream
            )
        );

        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::printf(
            "CUTLASS workspace=%zu bytes\n",
            bytes
        );
    }

    void run(cudaStream_t stream) {

        CUTLASS_CHECK(op.run(stream));
        CUDA_CHECK(cudaGetLastError());
    }

    void capture(cudaStream_t stream) {

        CUDA_CHECK(cudaStreamBeginCapture(
            stream,
            cudaStreamCaptureModeGlobal
        ));

        for (int j = 0; j < NODES; ++j)
            run(stream);

        CUDA_CHECK(cudaStreamEndCapture(
            stream, &graph
        ));

        size_t nodes = 0;

        CUDA_CHECK(cudaGraphGetNodes(
            graph, nullptr, &nodes
        ));

        assert(nodes == NODES);

        CUDA_CHECK(cudaGraphInstantiate(
            &exec, graph, 0
        ));
    }

    void replay(cudaStream_t stream) {

        CUDA_CHECK(cudaGraphLaunch(
            exec, stream
        ));
    }

    void release() {

        if (exec)
            CUDA_CHECK(cudaGraphExecDestroy(exec));

        if (graph)
            CUDA_CHECK(cudaGraphDestroy(graph));

        if (workspace)
            CUDA_CHECK(cudaFree(workspace));
    }
};


double median(std::vector<double> values) {

    assert(!values.empty());

    std::sort(values.begin(), values.end());

    size_t n = values.size();

    return n % 2
        ? values[n / 2]
        : (values[n / 2 - 1] +
           values[n / 2]) * 0.5;
}


// ============================================================
// 7. Full GEMM correctness and performance test
// ============================================================

void run_case(
    int m,
    int n,
    int k,
    bool benchmark,
    std::ofstream& raw
) {

    int beta = benchmark ? 0 : 1;

    std::printf(
        "\n========== CASE M=%d N=%d K=%d "
        "beta=%d benchmark=%d ==========\n",
        m, n, k, beta, int(benchmark)
    );

    int8_t* a = nullptr;
    int8_t* w = nullptr;

    int32_t* c = nullptr;
    int32_t* d[METHODS] = {};

    CUDA_CHECK(cudaMalloc(
        &a, size_t(m) * k
    ));

    CUDA_CHECK(cudaMalloc(
        &w, size_t(n) * k
    ));

    size_t out_bytes =
        size_t(m) * n * sizeof(int32_t);

    CUDA_CHECK(cudaMalloc(&c, out_bytes));

    for (int method = 0; method < METHODS; ++method)
        CUDA_CHECK(cudaMalloc(&d[method], out_bytes));

    cudaStream_t stream;

    CUDA_CHECK(cudaStreamCreateWithFlags(
        &stream, cudaStreamNonBlocking
    ));

    auto initialize = [&](uint32_t seed) {

        init_inputs<<<512, 256, 0, stream>>>(
            a, w, c,
            m * k, n * k, m * n,
            seed
        );

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    initialize(17u);

    Runner<GemmLarge> large;
    Runner<GemmSmall> small;

    large.setup(
        m, n, k, beta,
        a, w, c, d[0], stream
    );

    small.setup(
        m, n, k, beta,
        a, w, c, d[1], stream
    );

    auto eager = [&](int method) {

        if (method == 0)
            large.run(stream);
        else
            small.run(stream);
    };

    auto capture = [&](int method) {

        if (method == 0)
            large.capture(stream);
        else
            small.capture(stream);
    };

    auto replay = [&](int method) {

        if (method == 0)
            large.replay(stream);
        else
            small.replay(stream);
    };

    auto indices =
        validation_indices(m, n, !benchmark);

    auto check = [&](
        const char* label,
        int method,
        uint32_t seed
    ) {

        auto result = read_output(
            d[method], m * n, stream
        );

        validate_reference(
            label, NAMES[method],
            result, indices,
            m, n, k, seed, beta
        );

        return result;
    };

    auto compare_full = [&](
        const char* label,
        const std::vector<int32_t>& x,
        const std::vector<int32_t>& y
    ) {

        assert(x.size() == y.size());

        size_t errors = 0;

        for (size_t i = 0; i < x.size(); ++i)
            errors += (x[i] != y[i]);

        std::printf(
            "%s FULL_COMPARE M=%d N=%d K=%d "
            "exact=%zu/%zu errors=%zu\n",
            label, m, n, k,
            x.size() - errors, x.size(), errors
        );

        assert(errors == 0);
    };

    // Initial eager and graph validation.

    std::vector<int32_t> first[METHODS];
    std::vector<int32_t> graph_result[METHODS];

    for (int method = 0; method < METHODS; ++method) {

        CUDA_CHECK(cudaMemsetAsync(
            d[method], 0x5a,
            out_bytes, stream
        ));

        eager(method);

        first[method] = check(
            "EAGER", method, 17u
        );

        capture(method);

        std::printf(
            "GRAPH_CAPTURE %s nodes=%d\n",
            NAMES[method], NODES
        );

        CUDA_CHECK(cudaMemsetAsync(
            d[method], 0x5a,
            out_bytes, stream
        ));

        replay(method);

        graph_result[method] = check(
            "GRAPH", method, 17u
        );

        assert(
            first[method] == graph_result[method]
        );
    }

    compare_full(
        "INITIAL",
        graph_result[0],
        graph_result[1]
    );


    // Performance measurement.

    if (benchmark) {

        cudaEvent_t start, stop;

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        for (int round = 0;
             round < ROUNDS;
             ++round) {

            for (int offset = 0;
                 offset < METHODS;
                 ++offset) {

                int method =
                    (round + offset) % METHODS;

                for (int order = 0;
                     order < 2;
                     ++order) {

                    int mode = (round + order) % 2;

                    const char* mode_name =
                        mode == 0 ? "DENSE" : "PACED";

                    // Same warmup for each phase.
                    replay(method);
                    replay(method);

                    CUDA_CHECK(
                        cudaStreamSynchronize(stream)
                    );

                    std::this_thread::sleep_for(
                        std::chrono::milliseconds(400)
                    );

                    std::vector<double> times;

                    for (int b = 0;
                         b < BATCHES;
                         ++b) {

                        CUDA_CHECK(cudaEventRecord(
                            start, stream
                        ));

                        replay(method);

                        CUDA_CHECK(cudaEventRecord(
                            stop, stream
                        ));

                        CUDA_CHECK(cudaEventSynchronize(
                            stop
                        ));

                        float ms = 0;

                        CUDA_CHECK(cudaEventElapsedTime(
                            &ms, start, stop
                        ));

                        double us =
                            double(ms) * 1000.0 / NODES;

                        assert(us > 0);

                        times.push_back(us);

                        raw
                            << m << ","
                            << n << ","
                            << k << ","
                            << round + 1 << ","
                            << mode_name << ","
                            << NAMES[method] << ","
                            << b + 1 << ","
                            << us << "\n";

                        if (mode == 1) {

                            std::this_thread::sleep_for(
                                std::chrono::milliseconds(10)
                            );
                        }
                    }

                    raw.flush();
                    assert(raw.good());

                    double us = median(times);

                    double tops =
                        2.0 * m * n * k / us / 1e6;

                    std::printf(
                        "M=%d R%d %-5s %-15s "
                        "time=%.3f us TOPS=%.3f\n",
                        m, round + 1,
                        mode_name,
                        NAMES[method],
                        us, tops
                    );
                }
            }
        }

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }


    // Replace all inputs with the extreme-value pattern.
    // Reuse existing CUDA graphs without recapturing.

    initialize(911u);

    std::vector<int32_t> final_result[METHODS];

    for (int method = 0; method < METHODS; ++method) {

        CUDA_CHECK(cudaMemsetAsync(
            d[method], 0x5a,
            out_bytes, stream
        ));

        replay(method);

        final_result[method] = check(
            "POST_GRAPH", method, 911u
        );
    }

    compare_full(
        "FINAL",
        final_result[0],
        final_result[1]
    );

    large.release();
    small.release();

    CUDA_CHECK(cudaStreamDestroy(stream));

    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(w));
    CUDA_CHECK(cudaFree(c));

    for (int method = 0; method < METHODS; ++method)
        CUDA_CHECK(cudaFree(d[method]));

    std::printf(
        "CASE_PASS M=%d N=%d K=%d\n",
        m, n, k
    );
}


// ============================================================
// 8. Entry point
// ============================================================

int main() {

    setvbuf(stdout, nullptr, _IOLBF, 0);

    int devices = 0;

    CUDA_CHECK(cudaGetDeviceCount(&devices));

    assert(devices == 1);

    cudaDeviceProp prop{};

    CUDA_CHECK(cudaGetDeviceProperties(
        &prop, 0
    ));

    assert(prop.major == 8);
    assert(prop.minor == 6);

    std::printf(
        "Device=%s SM=%d%d SM_count=%d\n",
        prop.name, prop.major, prop.minor,
        prop.multiProcessorCount
    );

    std::ofstream raw("gemm_raw.csv");

    assert(raw.good());

    raw << std::setprecision(12);

    raw << "m,n,k,round,mode,method,batch,us\n";

    // Exhaustive CPU correctness.
    // Includes M/N/K dimensions that do not
    // divide the larger CTA tile exactly.

    run_case(1, 64, 64, false, raw);
    run_case(17, 72, 96, false, raw);
    run_case(65, 136, 160, false, raw);

    // Fixed synthetic weights with varying M.
    // Study the transition from low-M to GEMM.

    for (int m : {1, 8, 32, 64, 128, 256}) {

        run_case(
            m, 4096, 4096,
            true, raw
        );
    }

    raw.close();

    std::printf(
        "\nKERNEL01_05E_WORKLOAD_PASS\n"
    );

    return 0;
}

