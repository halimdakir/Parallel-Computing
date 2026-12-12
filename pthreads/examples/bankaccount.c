/* Demonstrates a lost update and the mutex that prevents it. */
#include "../support.h"

#include <pthread.h>
#include <stdatomic.h>

#define MAX_THREADS 1024

#ifdef BANKACCOUNT_MUTEX
static pthread_mutex_t balance_lock = PTHREAD_MUTEX_INITIALIZER;
static long balance;
#else
static atomic_long balance;
#endif

static void *perform_transactions(void *argument)
{
    int id = *(const int *)argument;
    long amount = id % 2 ? 100 : -100;
    for (int transaction = 0; transaction < 1000; ++transaction) {
#ifdef BANKACCOUNT_MUTEX
        require_pthread(pthread_mutex_lock(&balance_lock), "pthread_mutex_lock");
        balance += amount;
        require_pthread(pthread_mutex_unlock(&balance_lock), "pthread_mutex_unlock");
#else
        /* Each access is well-defined, but another update can land between them. */
        long previous = atomic_load_explicit(&balance, memory_order_relaxed);
        atomic_store_explicit(&balance, previous + amount, memory_order_relaxed);
#endif
    }
    return NULL;
}

int main(int argc, char **argv)
{
    int count = 1;
    if (argc > 2 || (argc == 2 && !parse_int(argv[1], 1, MAX_THREADS, &count))) {
        fprintf(stderr, "Usage: %s [threads (1-%d)]\n", argv[0], MAX_THREADS);
        return EXIT_FAILURE;
    }

    pthread_t workers[MAX_THREADS - 1];
    int ids[MAX_THREADS] = {0};
    int started = 0;
    int error = 0;
    for (; started < count - 1; ++started) {
        ids[started + 1] = started + 1;
        error = pthread_create(&workers[started], NULL, perform_transactions, &ids[started + 1]);
        if (error) {
            fprintf(stderr, "pthread_create: %s\n", strerror(error));
            break;
        }
    }

    if (!error)
        perform_transactions(&ids[0]);
    for (int thread = 0; thread < started; ++thread)
        require_pthread(pthread_join(workers[thread], NULL), "pthread_join");

#ifdef BANKACCOUNT_MUTEX
    require_pthread(pthread_mutex_destroy(&balance_lock), "pthread_mutex_destroy");
    long final_balance = balance;
#else
    long final_balance = atomic_load_explicit(&balance, memory_order_relaxed);
#endif

    if (error)
        return EXIT_FAILURE;
    printf("The final account balance with %d threads is $%ld.00.\n", count, final_balance);
    return EXIT_SUCCESS;
}
