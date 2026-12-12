#ifndef QUICKSORT_H
#define QUICKSORT_H

#include <stddef.h>

int quicksort_main(int argc, char **argv, int default_threads);
void quicksort(int *items, size_t count, int threads);

#endif
