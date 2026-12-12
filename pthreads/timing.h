#ifndef PTHREADS_TIMING_H
#define PTHREADS_TIMING_H

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static inline double monotonic_seconds(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)now.tv_sec + (double)now.tv_nsec / 1000000000.0;
}

#endif
