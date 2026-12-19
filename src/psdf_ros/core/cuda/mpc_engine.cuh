// Included in psdf.cu's anonymous namespace. Each graph owns a private stream,
// a mapped host allocation for one horizon and the live detection buffers.
#pragma once

struct Engine {
    Scene scene;
    int rows = 0;
    cudaStream_t stream = nullptr;
    cudaGraphExec_t graph = nullptr;
    void* host = nullptr;
    bool pending = false;

    template<class T>
    void capture() {
        C10_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        C10_CUDA_CHECK(cudaHostAlloc(&host, rows*10*sizeof(T), cudaHostAllocMapped));
        void* device = nullptr;
        C10_CUDA_CHECK(cudaHostGetDevicePointer(&device, host, 0));
        auto* poses = static_cast<T*>(device);
        cudaGraph_t captured = nullptr;
        C10_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        scene.launch<T,true>(rows, poses, poses + rows*3, stream);
        auto status = cudaGetLastError();
        auto end = cudaStreamEndCapture(stream, &captured);
        if (end == cudaSuccess && status == cudaSuccess)
            status = cudaGraphInstantiate(&graph, captured, nullptr, nullptr, 0);
        if (captured) cudaGraphDestroy(captured);
        C10_CUDA_CHECK(status);
        C10_CUDA_CHECK(end);
    }

    template<class T>
    void copy_poses(const double* data) {
        T* in = static_cast<T*>(host);
        for (int i = 0; i < rows*3; ++i) {
            T value = static_cast<T>(data[i]);
            if (!std::isfinite(value)) throw py::value_error("pose values must be finite in model precision");
            in[i] = value;
        }
    }

    void start(py::array_t<double, py::array::c_style | py::array::forcecast> poses) {
        TORCH_CHECK(graph && !pending, "Closed graph or MPC request already in flight");
        if (poses.ndim() != 2 || poses.shape(0) != rows || poses.shape(1) != 3)
            throw py::value_error("Invalid MPC pose dimensions");
        if (scene.A.scalar_type()==at::kFloat) copy_poses<float>(poses.data());
        else copy_poses<double>(poses.data());
        const c10::cuda::CUDAGuard guard(scene.A.device());
        C10_CUDA_CHECK(cudaGraphLaunch(graph, stream));
        pending = true;
    }

    template<class T, class Output>
    py::array result() const {
        // acados tightens the distances in place. Return independent storage.
        const T* out = static_cast<const T*>(host) + rows*3;
        py::array_t<Output> params({rows, 7});
        Output* data = params.mutable_data();
        for (int i = 0; i < rows*7; ++i) {
            if (!std::isfinite(out[i])) throw py::value_error("Nonfinite PSDF output");
            data[i] = out[i];
        }
        return params;
    }

    py::array finish(bool fp64) {
        TORCH_CHECK(pending, "No MPC horizon is in flight");
        const c10::cuda::CUDAGuard guard(scene.A.device());
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        pending = false;
        if (scene.A.scalar_type()==at::kFloat)
            return fp64 ? result<float,double>() : result<float,float>();
        return fp64 ? result<double,double>() : result<double,float>();
    }

    void close() noexcept {
        if (!stream) return;
        int previous = -1;
        cudaGetDevice(&previous);
        const int device = scene.A.get_device();
        if (previous != device) cudaSetDevice(device);
        cudaStreamSynchronize(stream);
        if (graph) cudaGraphExecDestroy(graph);
        cudaStreamDestroy(stream);
        if (host) cudaFreeHost(host);
        if (previous >= 0 && previous != device) cudaSetDevice(previous);
        stream = nullptr;
        graph = nullptr;
        pending = false;
        scene = {};
    }

    ~Engine() { close(); }
};

std::unique_ptr<Engine> create_mpc(
    const Tensor& A, const Tensor& B, const Tensor& mask, const Tensor& V, const Tensor& N,
    const Tensor& lengths, const Tensor& poly_min, int rows) {
    const c10::cuda::CUDAGuard guard(A.device());
    auto engine = std::make_unique<Engine>();
    engine->scene = {A, B, mask, V, N, lengths, poly_min};
    engine->scene.check(rows);
    engine->rows = rows;
    if (A.scalar_type()==at::kFloat) engine->capture<float>();
    else engine->capture<double>();
    return engine;
}
