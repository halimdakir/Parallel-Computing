#ifndef CUDA_LAB_DEVICE_CUH
#define CUDA_LAB_DEVICE_CUH

#include "common.hpp"
#include <cstddef>
#include <cuda_runtime.h>

inline void check_cuda(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : bytes_(count * sizeof(T))
    {
        check_cuda(cudaMalloc(reinterpret_cast<void **>(&data_), bytes_), "cudaMalloc");
    }

    ~DeviceBuffer() { cudaFree(data_); }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    T *data() const { return data_; }

    void upload(const T *host)
    {
        check_cuda(cudaMemcpy(data_, host, bytes_, cudaMemcpyHostToDevice), "cudaMemcpy to device");
    }

    void download(T *host) const
    {
        check_cuda(cudaMemcpy(host, data_, bytes_, cudaMemcpyDeviceToHost), "cudaMemcpy to host");
    }

private:
    T *data_ = nullptr;
    std::size_t bytes_;
};

class CudaEvent {
public:
    CudaEvent() { check_cuda(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~CudaEvent() { cudaEventDestroy(event_); }

    CudaEvent(const CudaEvent &) = delete;
    CudaEvent &operator=(const CudaEvent &) = delete;

    cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

class DeviceTimer {
public:
    void start()
    {
        check_cuda(cudaEventRecord(start_.get()), "cudaEventRecord start");
    }

    double finish()
    {
        check_cuda(cudaEventRecord(stop_.get()), "cudaEventRecord stop");
        check_cuda(cudaEventSynchronize(stop_.get()), "cudaEventSynchronize");
        float milliseconds = 0;
        check_cuda(cudaEventElapsedTime(&milliseconds, start_.get(), stop_.get()), "cudaEventElapsedTime");
        return milliseconds / 1000.0;
    }

private:
    CudaEvent start_;
    CudaEvent stop_;
};

#endif
