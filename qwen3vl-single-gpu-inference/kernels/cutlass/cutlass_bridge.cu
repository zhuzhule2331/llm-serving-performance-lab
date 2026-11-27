
// Reuse the exact validated GEMM configurations.

#define main original_cutlass_lab_main
#include "validated_cutlass_lab.cu"
#undef main

#include <new>

struct GemmHandle {

    int kind;

    GemmLarge large;
    GemmSmall small;
};


template<class Gemm>
int initialize_gemm(
    Gemm& op,
    int m,
    int n,
    int k,
    int8_t* a,
    int8_t* w,
    int32_t* d,
    cudaStream_t stream
) {

    typename Gemm::Arguments args(
        {m, n, k},
        {a, k},
        {w, k},
        {d, n},
        {d, n},
        {1, 0},
        1
    );

    auto status = Gemm::can_implement(args);

    if (status != cutlass::Status::kSuccess)
        return int(status);

    // Split-K=1, workspace must remain zero.

    if (Gemm::get_workspace_size(args) != 0)
        return -100;

    status = op.initialize(
        args, nullptr, stream
    );

    return int(status);
}


extern "C"
void* gemm_create(
    int kind,
    int m,
    int n,
    int k,
    void* a,
    void* w,
    void* d,
    void* stream_ptr,
    int* error
) {

    *error = -1;

    if (kind != 0 && kind != 1)
        return nullptr;

    auto* h = new(std::nothrow) GemmHandle{};

    if (!h)
        return nullptr;

    h->kind = kind;

    auto stream =
        reinterpret_cast<cudaStream_t>(
            stream_ptr
        );

    auto* ap = static_cast<int8_t*>(a);
    auto* wp = static_cast<int8_t*>(w);
    auto* dp = static_cast<int32_t*>(d);

    if (kind == 0) {

        *error = initialize_gemm(
            h->large,
            m, n, k,
            ap, wp, dp, stream
        );

    } else {

        *error = initialize_gemm(
            h->small,
            m, n, k,
            ap, wp, dp, stream
        );
    }

    if (*error != 0) {

        delete h;

        return nullptr;
    }

    return h;
}


extern "C"
int gemm_run(
    void* handle,
    void* stream_ptr
) {

    auto* h =
        static_cast<GemmHandle*>(handle);

    if (!h)
        return -1;

    auto stream =
        reinterpret_cast<cudaStream_t>(
            stream_ptr
        );

    auto status =
        h->kind == 0
        ? h->large.run(stream)
        : h->small.run(stream);

    if (status != cutlass::Status::kSuccess)
        return int(status);

    auto err = cudaGetLastError();

    if (err != cudaSuccess)
        return -1000 - int(err);

    return 0;
}


extern "C"
void gemm_destroy(void* handle) {

    delete static_cast<GemmHandle*>(
        handle
    );
}

