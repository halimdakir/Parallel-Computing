/* Sequential quicksort with a midpoint pivot. */
#include "quicksort.h"

static void swap(int *left, int *right)
{
    int value = *left;
    *left = *right;
    *right = value;
}

static size_t partition(int *items, size_t first, size_t end)
{
    size_t pivot = first + (end - first - 1) / 2;
    swap(&items[first], &items[pivot]);
    size_t left = first + 1;
    size_t right = end - 1;

    while (left <= right) {
        if (items[left] <= items[first])
            ++left;
        else if (items[right] > items[first])
            --right;
        else
            swap(&items[left], &items[right]);
    }

    swap(&items[first], &items[right]);
    return right;
}

static void sort_range(int *items, size_t first, size_t end)
{
    while (end - first > 1) {
        size_t pivot = partition(items, first, end);

        /* Recurse on the smaller side to bound the stack even for skewed partitions. */
        if (pivot - first < end - pivot - 1) {
            sort_range(items, first, pivot);
            first = pivot + 1;
        } else {
            sort_range(items, pivot + 1, end);
            end = pivot;
        }
    }
}

void quicksort(int *items, size_t count, int threads)
{
    (void)threads;
    sort_range(items, 0, count);
}

int main(int argc, char **argv)
{
    return quicksort_main(argc, argv, 0);
}
