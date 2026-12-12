#include "quicksort.h"
#include "support.h"
#include "timing.h"

#include <limits.h>
#include <stdint.h>

#define DEFAULT_SIZE (64 * 1024 * 1024)

static int compare_ints(const void *left, const void *right)
{
    int a = *(const int *)left;
    int b = *(const int *)right;
    return (a > b) - (a < b);
}

static void usage(FILE *stream, const char *program, int default_threads)
{
    fprintf(stream, "Usage: %s [-n items] [-s seed] [-c] [-T]%s\n",
            program, default_threads ? " [-t threads]" : "");
}

int quicksort_main(int argc, char **argv, int default_threads)
{
    int count = DEFAULT_SIZE;
    int seed = 1;
    int threads = default_threads ? default_threads : 1;
    int check_reference = 0;
    int measure = 0;

    for (int index = 1; index < argc; ++index) {
        const char *option = argv[index];
        if (!strcmp(option, "-h")) {
            usage(stdout, argv[0], default_threads);
            return EXIT_SUCCESS;
        }
        if (!strcmp(option, "-c")) {
            check_reference = 1;
            continue;
        }
        if (!strcmp(option, "-T")) {
            measure = 1;
            continue;
        }
        if (index + 1 >= argc) {
            usage(stderr, argv[0], default_threads);
            return EXIT_FAILURE;
        }

        const char *value = argv[++index];
        int valid = 0;
        if (!strcmp(option, "-n"))
            valid = parse_int(value, 0, INT_MAX, &count);
        else if (!strcmp(option, "-s"))
            valid = parse_int(value, 0, INT_MAX, &seed);
        else if (!strcmp(option, "-t") && default_threads)
            valid = parse_int(value, 1, INT_MAX, &threads);
        if (!valid) {
            fprintf(stderr, "Invalid option or value: %s %s\n", option, value);
            usage(stderr, argv[0], default_threads);
            return EXIT_FAILURE;
        }
    }

    size_t items_count = (size_t)count;
    if (items_count > SIZE_MAX / sizeof(int)) {
        fputs("Array size exceeds the allocation limit\n", stderr);
        return EXIT_FAILURE;
    }
    size_t bytes = items_count * sizeof(int);
    int *items = count ? malloc(bytes) : NULL;
    int *reference = count && check_reference ? malloc(bytes) : NULL;
    if (count && (!items || (check_reference && !reference))) {
        fputs("Could not allocate sort input\n", stderr);
        free(reference);
        free(items);
        return EXIT_FAILURE;
    }

    srand((unsigned)seed);
    for (size_t index = 0; index < items_count; ++index)
        items[index] = rand();
    if (reference) {
        memcpy(reference, items, bytes);
        qsort(reference, items_count, sizeof(*reference), compare_ints);
    }

    double start = measure ? monotonic_seconds() : 0.0;
    quicksort(items, items_count, threads);
    double elapsed = measure ? monotonic_seconds() - start : 0.0;

    int sorted = 1;
    for (size_t index = 0; index < items_count; ++index) {
        if ((index > 0 && items[index - 1] > items[index]) ||
            (reference && items[index] != reference[index])) {
            fprintf(stderr, "Sort verification failed at index %zu\n", index);
            sorted = 0;
            break;
        }
    }

    free(reference);
    free(items);
    if (measure && sorted)
        printf("Algorithm seconds: %.9f\n", elapsed);
    return sorted ? EXIT_SUCCESS : EXIT_FAILURE;
}
