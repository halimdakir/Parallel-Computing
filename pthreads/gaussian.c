#include "gaussian.h"
#include "support.h"
#include "timing.h"

#include <limits.h>
#include <math.h>

static void print_system(const GaussianSystem *system)
{
    puts("Matrix A:");
    for (int row = 0; row < system->size; ++row) {
        putchar('[');
        for (int column = 0; column < system->size; ++column)
            printf(" %5.2f,", system->matrix[row][column]);
        puts("]");
    }

    fputs("Vector b:\n[", stdout);
    for (int row = 0; row < system->size; ++row)
        printf(" %5.2f,", system->rhs[row]);
    fputs("]\nVector y:\n[", stdout);
    for (int row = 0; row < system->size; ++row)
        printf(" %5.2f,", system->reduced_rhs[row]);
    puts("]\n");
}

int gaussian_normalize(GaussianSystem *system, int pivot)
{
    double *row = system->matrix[pivot];
    double diagonal = row[pivot];
    if (!isfinite(diagonal) || diagonal == 0.0) {
        fprintf(stderr, "Unusable pivot at row %d\n", pivot + 1);
        return 0;
    }

    for (int column = pivot + 1; column < system->size; ++column)
        row[column] /= diagonal;
    system->reduced_rhs[pivot] = system->rhs[pivot] / diagonal;
    row[pivot] = 1.0;
    return 1;
}

static void usage(FILE *stream, const char *program, int default_threads)
{
    fprintf(stream, "Usage: %s [-n size] [-I fast|rand] [-m max] [-P 0|1] [-T]%s\n"
                    "       %s [-h|-u|-D]\n", program,
            default_threads ? " [-t threads]" : "", program);
}

int gaussian_main(int argc, char **argv, int default_threads)
{
    static GaussianSystem system = {.size = 2048};
    const char *initialization = "rand";
    int max_number = 15;
    int print = 0;
    int measure = 0;
    int threads = default_threads ? default_threads : 1;

    for (int index = 1; index < argc; ++index) {
        const char *option = argv[index];
        if (!strcmp(option, "-h") || !strcmp(option, "-u")) {
            usage(stdout, argv[0], default_threads);
            return EXIT_SUCCESS;
        }
        if (!strcmp(option, "-D")) {
            printf("Defaults: -n 2048 -I rand -m 15 -P 0");
            if (default_threads)
                printf(" -t %d", default_threads);
            putchar('\n');
            return EXIT_SUCCESS;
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
            valid = parse_int(value, 1, GAUSSIAN_MAX_SIZE, &system.size);
        else if (!strcmp(option, "-m"))
            valid = parse_int(value, 1, INT_MAX, &max_number);
        else if (!strcmp(option, "-P"))
            valid = parse_int(value, 0, 1, &print);
        else if (!strcmp(option, "-t") && default_threads)
            valid = parse_int(value, 1, GAUSSIAN_MAX_THREADS, &threads);
        else if (!strcmp(option, "-I") &&
                 (!strcmp(value, "fast") || !strcmp(value, "rand"))) {
            initialization = value;
            valid = 1;
        }
        if (!valid) {
            fprintf(stderr, "Invalid option or value: %s %s\n", option, value);
            usage(stderr, argv[0], default_threads);
            return EXIT_FAILURE;
        }
    }

    printf("\nsize      = %dx%d\nmaxnum    = %d\nInit      = %s\n",
           system.size, system.size, max_number, initialization);
    int random = !strcmp(initialization, "rand");
    for (int row = 0; row < system.size; ++row) {
        for (int column = 0; column < system.size; ++column) {
            if (random)
                system.matrix[row][column] = (double)(rand() % max_number) + (row == column ? 5.0 : 1.0);
            else
                system.matrix[row][column] = row == column ? 5.0 : 2.0;
        }
        system.rhs[row] = 2.0;
        system.reduced_rhs[row] = 1.0;
    }

    if (print)
        print_system(&system);
    double start = measure ? monotonic_seconds() : 0.0;
    if (!gaussian_eliminate(&system, threads))
        return EXIT_FAILURE;
    if (measure)
        printf("Algorithm seconds: %.9f\n", monotonic_seconds() - start);
    if (print)
        print_system(&system);
    return EXIT_SUCCESS;
}
