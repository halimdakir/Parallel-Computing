/* Quicksort with bounded pthread spawning on large partitions. */
#include "quicksort.h"
#include "support.h"

#include <pthread.h>
#include <stdatomic.h>

#define INSERTION_CUTOFF 64
#define SPAWN_CUTOFF 131072

typedef struct {
    size_t first;
    size_t end;
} Range;

typedef struct {
    int *items;
    Range range;
    atomic_int *available;
} SortTask;

static size_t length(Range range)
{
    return range.end - range.first;
}

static void swap(int *left, int *right)
{
    int value = *left;
    *left = *right;
    *right = value;
}

static void insertion_sort(int *items, Range range)
{
    for (size_t index = range.first + 1; index < range.end; ++index) {
        int value = items[index];
        size_t position = index;
        while (position > range.first && items[position - 1] > value) {
            items[position] = items[position - 1];
            --position;
        }
        items[position] = value;
    }
}

static size_t median_index(const int *items, Range range)
{
    size_t first = range.first;
    size_t last = range.end - 1;
    size_t middle = first + (last - first) / 2;
    int a = items[first];
    int b = items[middle];
    int c = items[last];

    if (a < b) {
        if (b < c)
            return middle;
        return a < c ? last : first;
    }
    if (a < c)
        return first;
    return b < c ? last : middle;
}

static void split(int *items, Range range, Range *smaller, Range *larger)
{
    size_t pivot = median_index(items, range);
    int value = items[pivot];
    swap(&items[range.first], &items[pivot]);
    size_t left = range.first + 1;
    size_t right = range.end - 1;
    for (;;) {
        while (left < range.end && items[left] <= value)
            ++left;
        while (items[right] > value)
            --right;
        if (left >= right)
            break;
        swap(&items[left], &items[right]);
    }
    swap(&items[range.first], &items[right]);

    Range low = {range.first, right};
    Range high = {right + 1, range.end};
    if (length(low) < length(high)) {
        *smaller = low;
        *larger = high;
    } else {
        *smaller = high;
        *larger = low;
    }
}

static void sort_sequential(int *items, Range range)
{
    while (length(range) > INSERTION_CUTOFF) {
        Range smaller, larger;
        split(items, range, &smaller, &larger);
        sort_sequential(items, smaller);
        range = larger;
    }
    insertion_sort(items, range);
}

static void sort_parallel(int *items, Range range, atomic_int *available);

static void *sort_worker(void *argument)
{
    const SortTask *task = argument;
    sort_parallel(task->items, task->range, task->available);
    return NULL;
}

static int reserve_worker(atomic_int *available)
{
    int remaining = atomic_load_explicit(available, memory_order_relaxed);
    while (remaining > 0) {
        if (atomic_compare_exchange_weak_explicit(available, &remaining, remaining - 1,
                                                  memory_order_relaxed, memory_order_relaxed))
            return 1;
    }
    return 0;
}

static void sort_parallel(int *items, Range range, atomic_int *available)
{
    while (length(range) > INSERTION_CUTOFF) {
        Range smaller, larger;
        split(items, range, &smaller, &larger);

        if (length(larger) >= SPAWN_CUTOFF && reserve_worker(available)) {
            pthread_t thread;
            SortTask task = {items, larger, available};
            if (pthread_create(&thread, NULL, sort_worker, &task) == 0) {
                sort_parallel(items, smaller, available);
                require_pthread(pthread_join(thread, NULL), "pthread_join");
                /* Joining ends the worker's lifetime and keeps its stack argument valid. */
                atomic_fetch_add_explicit(available, 1, memory_order_relaxed);
                return;
            }
            atomic_fetch_add_explicit(available, 1, memory_order_relaxed);
        }

        sort_sequential(items, smaller);
        range = larger;
    }
    insertion_sort(items, range);
}

void quicksort(int *items, size_t count, int threads)
{
    Range range = {0, count};
    if (threads == 1) {
        sort_sequential(items, range);
    } else {
        atomic_int available;
        atomic_init(&available, threads - 1);
        sort_parallel(items, range, &available);
    }
}

int main(int argc, char **argv)
{
    return quicksort_main(argc, argv, 16);
}
