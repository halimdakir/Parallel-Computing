#include "../support.h"

#include <pthread.h>

static void *child(void *argument)
{
    (void)argument;
    puts("This is the child thread.");
    return NULL;
}

int main(void)
{
    pthread_t thread;
    require_pthread(pthread_create(&thread, NULL, child, NULL), "pthread_create");
    puts("This is the parent (main) thread.");
    require_pthread(pthread_join(thread, NULL), "pthread_join");
    return EXIT_SUCCESS;
}
