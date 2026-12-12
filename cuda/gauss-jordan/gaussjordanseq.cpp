/* Sequential Gauss-Jordan reference, extending Algorithm 8.4 in Grama et al. */
#include "gauss_jordan.hpp"

static Timing reduce_serial(LinearSystem &system)
{
    const int size = system.size;
    const auto start = Clock::now();
    for (int pivot = 0; pivot < size; ++pivot) {
        double *pivot_row = &system.matrix[pivot * size];
        const double diagonal = pivot_row[pivot];
        if (!std::isfinite(diagonal) || diagonal == 0.0)
            throw std::runtime_error("Unusable pivot at row " + std::to_string(pivot + 1));

        for (int column = pivot + 1; column < size; ++column)
            pivot_row[column] /= diagonal;
        system.rhs[pivot] /= diagonal;
        pivot_row[pivot] = 1.0;

        for (int row = 0; row < size; ++row) {
            if (row == pivot)
                continue;

            double *target = &system.matrix[row * size];
            const double factor = target[pivot];
            for (int column = pivot + 1; column < size; ++column)
                target[column] -= factor * pivot_row[column];
            system.rhs[row] -= factor * system.rhs[pivot];
            target[pivot] = 0.0;
        }
    }
    return {elapsed_since(start)};
}

int main(int argc, char **argv)
{
    return gauss_jordan_main(argc, argv, reduce_serial);
}
