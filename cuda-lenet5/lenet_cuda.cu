#include "lenet.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <new>

struct LenetCuda {
    size_t capacity = 0;
    bool uploaded = false;
    LeNet5 *model = nullptr;
    double *input = nullptr;
    Feature *activation = nullptr;
    Feature *host_activation = nullptr;
    double *scores = nullptr;
};

static bool cuda_ok(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    return false;
}

static bool allocate(void **buffer, size_t bytes)
{
    return cuda_ok(cudaMalloc(buffer, bytes), "cudaMalloc");
}

extern "C" int lenet_cuda_destroy(LenetCuda *context)
{
    if (!context)
        return 1;
    bool ok = true;
    if (context->activation)
        ok &= cuda_ok(cudaFree(context->activation), "cudaFree activations");
    if (context->input)
        ok &= cuda_ok(cudaFree(context->input), "cudaFree batch input");
    if (context->model)
        ok &= cuda_ok(cudaFree(context->model), "cudaFree parameters");
    std::free(context->host_activation);
    std::free(context->scores);
    delete context;
    return ok;
}

extern "C" LenetCuda *lenet_cuda_create(size_t capacity)
{
    if (capacity == 0 || capacity > LENET_MAX_BATCH) {
        std::fputs("Invalid CUDA batch capacity\n", stderr);
        return nullptr;
    }
    LenetCuda *context = new (std::nothrow) LenetCuda;
    if (!context) {
        std::fputs("Could not allocate the CUDA context\n", stderr);
        return nullptr;
    }
    context->capacity = capacity;
    context->host_activation = static_cast<Feature *>(std::malloc(capacity * sizeof(Feature)));
    context->scores = static_cast<double *>(std::malloc(capacity * CLASSES * sizeof(double)));
    if (!context->host_activation || !context->scores) {
        std::fputs("Could not allocate CUDA host buffers\n", stderr);
        lenet_cuda_destroy(context);
        return nullptr;
    }
    if (!allocate(reinterpret_cast<void **>(&context->model), sizeof(LeNet5)) ||
        !allocate(reinterpret_cast<void **>(&context->input), capacity * INPUT_VALUES * sizeof(double)) ||
        !allocate(reinterpret_cast<void **>(&context->activation), capacity * sizeof(Feature))) {
        lenet_cuda_destroy(context);
        return nullptr;
    }
    return context;
}

extern "C" int lenet_cuda_upload(LenetCuda *context, const LeNet5 *model)
{
    context->uploaded = cuda_ok(cudaMemcpy(context->model, model, sizeof(*model), cudaMemcpyHostToDevice),
                                "copy parameters to device");
    return context->uploaded;
}

__global__ void convolution_kernel(const double *inputs, Feature *features, const LeNet5 *model,
                                   int from, int to, int weight, int bias, int input_channels,
                                   int output_channels, int input_side, int output_side)
{
    const unsigned sample = blockIdx.x;
    const int oc = blockIdx.y, row = threadIdx.y, col = threadIdx.x;
    double *activations = features[sample].values;
    const double *input = from < 0 ? inputs + sample * INPUT_VALUES : activations + from;
    const double *parameters = model->values;
    double sum = 0.0;
    for (int ic = 0; ic < input_channels; ++ic) {
        const double *plane = input + ic * input_side * input_side;
        const double *filter = parameters + weight + (ic * output_channels + oc) * KERNEL_VALUES;
        for (int y = 0; y < KERNEL_SIDE; ++y) {
            for (int x = 0; x < KERNEL_SIDE; ++x)
                sum += plane[(row + y) * input_side + col + x] * filter[y * KERNEL_SIDE + x];
        }
    }
    const double value = sum + parameters[bias + oc];
    activations[to + (oc * output_side + row) * output_side + col] = value < 0.0 ? 0.0 : value;
}

__global__ void pool_kernel(Feature *features, int from, int to, int side)
{
    const int channel = blockIdx.y, row = threadIdx.y, col = threadIdx.x;
    const int input_side = 2 * side;
    double *activations = features[blockIdx.x].values;
    const double *plane = activations + from + channel * input_side * input_side;
    const int first = 2 * row * input_side + 2 * col;
    double best = plane[first];
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            const double value = plane[first + y * input_side + x];
            if (value > best)
                best = value;
        }
    }
    activations[to + (channel * side + row) * side + col] = best;
}

__global__ void dense_kernel(Feature *features, const LeNet5 *model)
{
    const int output = threadIdx.x;
    double *a = features[blockIdx.x].values;
    const double *p = model->values;
    double sum = 0.0;
    for (int i = 0; i < C3_CHANNELS; ++i)
        sum += a[A_C3 + i] * p[W_OUTPUT + i * CLASSES + output];
    const double value = sum + p[B_OUTPUT + output];
    a[A_OUTPUT + output] = value < 0.0 ? 0.0 : value;
}

static bool forward(LenetCuda *context, const double *inputs, size_t count)
{
    if (!context->uploaded || !count || count > context->capacity) {
        std::fputs("Invalid CUDA forward request\n", stderr);
        return false;
    }
    if (!cuda_ok(cudaMemcpy(context->input, inputs, count * INPUT_VALUES * sizeof(double),
                            cudaMemcpyHostToDevice), "copy batch input to device"))
        return false;

    const unsigned batch = static_cast<unsigned>(count);
    Feature *a = context->activation;
    const LeNet5 *p = context->model;
    convolution_kernel<<<dim3(batch, C1_CHANNELS), dim3(C1_SIDE, C1_SIDE)>>>(
        context->input, a, p, -1, A_C1, W_C1, B_C1, 1, C1_CHANNELS, INPUT_SIDE, C1_SIDE);
    if (!cuda_ok(cudaGetLastError(), "launch first convolution"))
        return false;
    pool_kernel<<<dim3(batch, C1_CHANNELS), dim3(P1_SIDE, P1_SIDE)>>>(a, A_C1, A_P1, P1_SIDE);
    if (!cuda_ok(cudaGetLastError(), "launch first pooling"))
        return false;
    convolution_kernel<<<dim3(batch, C2_CHANNELS), dim3(C2_SIDE, C2_SIDE)>>>(
        context->input, a, p, A_P1, A_C2, W_C2, B_C2, C1_CHANNELS, C2_CHANNELS, P1_SIDE, C2_SIDE);
    if (!cuda_ok(cudaGetLastError(), "launch second convolution"))
        return false;
    pool_kernel<<<dim3(batch, C2_CHANNELS), dim3(P2_SIDE, P2_SIDE)>>>(a, A_C2, A_P2, P2_SIDE);
    if (!cuda_ok(cudaGetLastError(), "launch second pooling"))
        return false;
    convolution_kernel<<<dim3(batch, C3_CHANNELS), dim3(C3_SIDE, C3_SIDE)>>>(
        context->input, a, p, A_P2, A_C3, W_C3, B_C3, C2_CHANNELS, C3_CHANNELS, P2_SIDE, C3_SIDE);
    if (!cuda_ok(cudaGetLastError(), "launch third convolution"))
        return false;
    dense_kernel<<<batch, CLASSES>>>(a, p);
    return cuda_ok(cudaGetLastError(), "launch dense layer");
}

extern "C" const Feature *lenet_cuda_features(LenetCuda *context, const double *inputs, size_t count)
{
    // The blocking download also checks asynchronous forward-pass failures.
    if (!forward(context, inputs, count) ||
        !cuda_ok(cudaMemcpy(context->host_activation, context->activation, count * sizeof(Feature),
                            cudaMemcpyDeviceToHost), "download training activations"))
        return nullptr;
    return context->host_activation;
}

extern "C" const double *lenet_cuda_scores(LenetCuda *context, const double *inputs, size_t count)
{
    if (!forward(context, inputs, count))
        return nullptr;
    const auto *output = reinterpret_cast<const char *>(context->activation) + A_OUTPUT * sizeof(double);
    const size_t row = CLASSES * sizeof(double);
    if (!cuda_ok(cudaMemcpy2D(context->scores, row, output, sizeof(Feature), row, count,
                              cudaMemcpyDeviceToHost), "download classification scores"))
        return nullptr;
    return context->scores;
}
