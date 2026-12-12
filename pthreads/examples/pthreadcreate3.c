#include "../support.h"

#include <pthread.h>

#define MAX_THREADS 1024

typedef struct {
    int id;
    int count;
    int squared_id;
} ThreadArgs;

static void *child(void *argument)
{
    ThreadArgs *args = argument;
    printf("Greetings from child #%d of %d\n", args->id, args->count);
    args->squared_id = args->id * args->id;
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
    ThreadArgs arguments[MAX_THREADS];
    int started = 0;
    for (; started < count; ++started) {
        arguments[started] = (ThreadArgs){.id = started, .count = count};
        int error = pthread_create(&children[started], NULL, child, &arguments[started]);
        if (error) {
            fprintf(stderr, "pthread_create: %s\n", strerror(error));
            break;
        }
    }

    puts("I am the parent (main) thread.");
    for (int thread = 0; thread < started; ++thread) {
        require_pthread(pthread_join(children[thread], NULL), "pthread_join");
        printf("Child #%d returned %d\n", thread, arguments[thread].squared_id);
    }
    return started == count ? EXIT_SUCCESS : EXIT_FAILURE;
}
