/* Gauss-Jordan elimination with ordered launches for each pivot. */
#include "gauss_jordan.hpp"
#include "../device.cuh"

__global__ void normalize_pivot(double *matrix, double *rhs, int size, int pivot, int *bad_pivot)
{
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const double diagonal = matrix[pivot * size + pivot];
    if (!isfinite(diagonal) || diagonal == 0.0) {
        // Only thread zero accesses the status on this branch.
        if (thread == 0 && *bad_pivot == 0)
            *bad_pivot = pivot + 1;
        return;
    }
    if (*bad_pivot)
        return;

    const int column = pivot + 1 + thread;
    if (column < size)
        matrix[pivot * size + column] /= diagonal;
    if (thread == 0)
        rhs[pivot] /= diagonal;
}

__global__ void update_matrix(double *matrix, int size, int pivot, const int *bad_pivot)
{
    const int slot = blockIdx.y * blockDim.y + threadIdx.y;
    const int row = slot + (slot >= pivot);
    const int column = pivot + 1 + blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= size || column >= size || *bad_pivot)
        return;

    const int offset = row * size;
    matrix[offset + column] -= matrix[offset + pivot] * matrix[pivot * size + column];
}

__global__ void update_rhs_and_clear_pivot(double *matrix, double *rhs, int size, int pivot,
                                           const int *bad_pivot)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= size || *bad_pivot)
        return;

    const int index = row * size + pivot;
    if (row == pivot) {
        matrix[index] = 1.0;
    } else {
        rhs[row] -= matrix[index] * rhs[pivot];
        matrix[index] = 0.0;
    }
}

static Timing reduce_cuda(LinearSystem &system)
{
    const int size = system.size;
    const auto start = Clock::now();
    double device_seconds;
    {
        DeviceBuffer<double> matrix(system.matrix.size());
        DeviceBuffer<double> rhs(system.rhs.size());
        DeviceBuffer<int> status(1);
        DeviceTimer timer;
        int bad_pivot = 0;
        matrix.upload(system.matrix.data());
        rhs.upload(system.rhs.data());
        status.upload(&bad_pivot);

        constexpr int threads = 256;
        const dim3 tile(32, 8);
        const int row_blocks = (size + threads - 1) / threads;
        timer.start();
        for (int pivot = 0; pivot < size; ++pivot) {
            const int columns = size - pivot - 1;
            const int pivot_blocks = std::max(1, (columns + threads - 1) / threads);
            normalize_pivot<<<pivot_blocks, threads>>>(matrix.data(), rhs.data(), size, pivot, status.data());
            check_cuda(cudaGetLastError(), "normalize_pivot launch");

            if (columns > 0) {
                const dim3 grid((columns + tile.x - 1) / tile.x, (size - 1 + tile.y - 1) / tile.y);
                update_matrix<<<grid, tile>>>(matrix.data(), size, pivot, status.data());
                check_cuda(cudaGetLastError(), "update_matrix launch");
            }

            // All matrix threads must read the old pivot column before it is cleared.
            update_rhs_and_clear_pivot<<<row_blocks, threads>>>(matrix.data(), rhs.data(), size,
                                                               pivot, status.data());
            check_cuda(cudaGetLastError(), "update_rhs_and_clear_pivot launch");
        }
        device_seconds = timer.finish();
        status.download(&bad_pivot);
        if (bad_pivot)
            throw std::runtime_error("Unusable pivot at row " + std::to_string(bad_pivot));
        matrix.download(system.matrix.data());
        rhs.download(system.rhs.data());
    }
    return {elapsed_since(start), device_seconds};
}

int main(int argc, char **argv)
{
    return gauss_jordan_main(argc, argv, reduce_cuda);
}
