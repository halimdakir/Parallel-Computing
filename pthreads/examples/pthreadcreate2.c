#include "../support.h"

#include <pthread.h>

#define MAX_THREADS 1024

typedef struct {
    int id;
    int count;
} ThreadArgs;

static void *child(void *argument)
{
    ThreadArgs *args = argument;
    printf("Greetings from child #%d of %d\n", args->id, args->count);
    free(args);
    return NULL;
}

int main(int argc, char **argv)
{
    int count = 0;
    if (argc > 2 || (argc == 2 && !parse_int(argv[1], 0, MAX_THREADS, &count))) {
        fprintf(stderr, "Usage: %s [threads (0-%d)]\n", argv[0], MAX_THREADS);
        return EXIT_FAILURE;
    }

    pthread_t children[MAX_THREADS];
    int started = 0;
    for (; started < count; ++started) {
        ThreadArgs *args = malloc(sizeof(*args));
        if (!args) {
            perror("malloc");
            break;
        }

        *args = (ThreadArgs){started, count};
        int error = pthread_create(&children[started], NULL, child, args);
        if (error) {
            fprintf(stderr, "pthread_create: %s\n", strerror(error));
            free(args);
            break;
        }
        /* The child owns its argument after a successful creation. */
    }

    puts("I am the parent (main) thread.");
    for (int thread = 0; thread < started; ++thread)
        require_pthread(pthread_join(children[thread], NULL), "pthread_join");
    return started == count ? EXIT_SUCCESS : EXIT_FAILURE;
}
