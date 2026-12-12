/* Each worker owns a counter, but adjacent counters can share a cache line. */
#include "../support.h"

#include <limits.h>
#include <pthread.h>

#define COUNTER_COUNT 3
#define DEFAULT_ITERATIONS 2000000000

static volatile unsigned counters[COUNTER_COUNT];

typedef struct {
    volatile unsigned *counter;
    int iterations;
} CounterTask;

static void *increment(void *argument)
{
    const CounterTask *task = argument;
    for (int iteration = 0; iteration < task->iterations; ++iteration)
        ++*task->counter;
    return NULL;
}

int main(int argc, char **argv)
{
    int iterations = DEFAULT_ITERATIONS;
    if (argc > 2 || (argc == 2 && !parse_int(argv[1], 1, INT_MAX, &iterations))) {
        fprintf(stderr, "Usage: %s [iterations]\n", argv[0]);
        return EXIT_FAILURE;
    }

    pthread_t workers[COUNTER_COUNT];
    CounterTask tasks[COUNTER_COUNT];
    int started = 0;
    int error = 0;
    for (; started < COUNTER_COUNT; ++started) {
        tasks[started] = (CounterTask){&counters[started], iterations};
        error = pthread_create(&workers[started], NULL, increment, &tasks[started]);
        if (error) {
            fprintf(stderr, "pthread_create: %s\n", strerror(error));
            break;
        }
    }

    for (int thread = 0; thread < started; ++thread)
        require_pthread(pthread_join(workers[thread], NULL), "pthread_join");
    if (error)
        return EXIT_FAILURE;

    printf("Counters: %u %u %u\n", counters[0], counters[1], counters[2]);
    for (int index = 0; index < COUNTER_COUNT; ++index) {
        if (counters[index] != (unsigned)iterations)
            return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
