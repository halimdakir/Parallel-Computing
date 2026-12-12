#ifndef GAUSSIAN_H
#define GAUSSIAN_H

#define GAUSSIAN_MAX_SIZE 4096
#define GAUSSIAN_MAX_THREADS 64

typedef struct {
    int size;
    double matrix[GAUSSIAN_MAX_SIZE][GAUSSIAN_MAX_SIZE];
    double rhs[GAUSSIAN_MAX_SIZE];
    double reduced_rhs[GAUSSIAN_MAX_SIZE];
} GaussianSystem;

int gaussian_main(int argc, char **argv, int default_threads);
int gaussian_eliminate(GaussianSystem *system, int threads);
int gaussian_normalize(GaussianSystem *system, int pivot);

#endif
