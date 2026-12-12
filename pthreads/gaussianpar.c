/* Block-row parallel Gaussian forward elimination. */
#include "gaussian.h"
#include "support.h"

#include <pthread.h>

typedef struct {
    GaussianSystem *system;
    int threads;
    pthread_mutex_t startup;
    pthread_barrier_t pivot_barrier;
    int start;
    int pivot_ok;
} Elimination;

typedef struct {
    Elimination *elimination;
    int id;
} Worker;

static void wait_for_pivot(pthread_barrier_t *barrier)
{
    int error = pthread_barrier_wait(barrier);
    if (error != PTHREAD_BARRIER_SERIAL_THREAD)
        require_pthread(error, "pthread_barrier_wait");
}

static void eliminate_rows(Elimination *elimination, int id)
{
    GaussianSystem *system = elimination->system;
    for (int pivot = 0; pivot < system->size; ++pivot) {
        if (id == 0)
            elimination->pivot_ok = gaussian_normalize(system, pivot);

        /* The first barrier publishes the pivot and any failure to every worker. */
        wait_for_pivot(&elimination->pivot_barrier);
        if (!elimination->pivot_ok)
            return;

        int rows = system->size - pivot - 1;
        int base = rows / elimination->threads;
        int extra = rows % elimination->threads;
        int first = pivot + 1 + id * base + (id < extra ? id : extra);
        int end = first + base + (id < extra);
        for (int row = first; row < end; ++row) {
            double factor = system->matrix[row][pivot];
            if (factor != 0.0) {
                for (int column = pivot + 1; column < system->size; ++column)
                    system->matrix[row][column] -= factor * system->matrix[pivot][column];
                system->rhs[row] -= factor * system->reduced_rhs[pivot];
            }
            system->matrix[row][pivot] = 0.0;
        }

        /* Finish every row before worker 0 reads the next pivot. */
        wait_for_pivot(&elimination->pivot_barrier);
    }
}

static void *worker_main(void *argument)
{
    const Worker *worker = argument;
    Elimination *elimination = worker->elimination;
    require_pthread(pthread_mutex_lock(&elimination->startup), "pthread_mutex_lock");
    int start = elimination->start;
    require_pthread(pthread_mutex_unlock(&elimination->startup), "pthread_mutex_unlock");
    if (start)
        eliminate_rows(elimination, worker->id);
    return NULL;
}

int gaussian_eliminate(GaussianSystem *system, int threads)
{
    Elimination elimination = {.system = system, .threads = threads};
    require_pthread(pthread_mutex_init(&elimination.startup, NULL), "pthread_mutex_init");
    int error = pthread_barrier_init(&elimination.pivot_barrier, NULL, (unsigned)threads);
    if (error) {
        fprintf(stderr, "pthread_barrier_init: %s\n", strerror(error));
        require_pthread(pthread_mutex_destroy(&elimination.startup), "pthread_mutex_destroy");
        return 0;
    }

    pthread_t workers[GAUSSIAN_MAX_THREADS - 1];
    Worker arguments[GAUSSIAN_MAX_THREADS - 1];
    int started = 0;

    /* Keep workers out of the fixed-size barrier until every creation succeeds. */
    require_pthread(pthread_mutex_lock(&elimination.startup), "pthread_mutex_lock");
    for (; started < threads - 1; ++started) {
        arguments[started] = (Worker){&elimination, started + 1};
        error = pthread_create(&workers[started], NULL, worker_main, &arguments[started]);
        if (error) {
            fprintf(stderr, "pthread_create: %s\n", strerror(error));
            break;
        }
    }
    elimination.start = (error == 0);
    require_pthread(pthread_mutex_unlock(&elimination.startup), "pthread_mutex_unlock");

    if (elimination.start)
        eliminate_rows(&elimination, 0);
    for (int worker = 0; worker < started; ++worker)
        require_pthread(pthread_join(workers[worker], NULL), "pthread_join");
    require_pthread(pthread_barrier_destroy(&elimination.pivot_barrier), "pthread_barrier_destroy");
    require_pthread(pthread_mutex_destroy(&elimination.startup), "pthread_mutex_destroy");

    return elimination.start && elimination.pivot_ok;
}

int main(int argc, char **argv)
{
    return gaussian_main(argc, argv, 16);
}
