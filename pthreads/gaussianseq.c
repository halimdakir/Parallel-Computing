/* Sequential Gaussian forward elimination, based on Algorithm 8.4 in Grama et al. */
#include "gaussian.h"

int gaussian_eliminate(GaussianSystem *system, int threads)
{
    (void)threads;
    for (int pivot = 0; pivot < system->size; ++pivot) {
        if (!gaussian_normalize(system, pivot))
            return 0;

        for (int row = pivot + 1; row < system->size; ++row) {
            double factor = system->matrix[row][pivot];
            for (int column = pivot + 1; column < system->size; ++column)
                system->matrix[row][column] -= factor * system->matrix[pivot][column];
            system->rhs[row] -= factor * system->reduced_rhs[pivot];
            system->matrix[row][pivot] = 0.0;
        }
    }
    return 1;
}

int main(int argc, char **argv)
{
    return gaussian_main(argc, argv, 0);
}
