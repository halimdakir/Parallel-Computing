#include "lenet.h"
#include "mnist.h"
#include "verify.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const char *directory;
    uint32_t seed;
    size_t train_limit, test_limit, batch, epochs;
    int verify;
} Options;

static int parse_number(const char *text, uint32_t minimum, uint32_t maximum, uint32_t *value)
{
    char *end;
    errno = 0;
    if (*text < '0' || *text > '9')
        return 0;
    const unsigned long parsed = strtoul(text, &end, 10);
    if (errno || *end != '\0' || parsed < minimum || parsed > maximum)
        return 0;
    *value = (uint32_t)parsed;
    return 1;
}

static void usage(FILE *stream, const char *program)
{
    fprintf(stream, "Usage: %s [--data-dir DIR] [--seed N] [--batch-size N] [--epochs N]\n"
                    "       [--train-limit N] [--test-limit N] [--verify]\n", program);
}

static int options_parse(int argc, char **argv, Options *options)
{
    *options = (Options){.directory = ".", .seed = 42, .batch = 300, .epochs = 1};
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (!strcmp(arg, "--verify")) {
            options->verify = 1;
            continue;
        }
        if (++i == argc)
            return 0;
        const char *value = argv[i];
        uint32_t number;
        if (!strcmp(arg, "--data-dir"))
            options->directory = value;
        else if (!strcmp(arg, "--seed") && parse_number(value, 0, UINT32_MAX, &number))
            options->seed = number;
        else if (!strcmp(arg, "--batch-size") && parse_number(value, 1, LENET_MAX_BATCH, &number))
            options->batch = number;
        else if (!strcmp(arg, "--epochs") && parse_number(value, 1, 1000, &number))
            options->epochs = number;
        else if (!strcmp(arg, "--train-limit") && parse_number(value, 1, 60000, &number))
            options->train_limit = number;
        else if (!strcmp(arg, "--test-limit") && parse_number(value, 1, 60000, &number))
            options->test_limit = number;
        else
            return 0;
    }
    return 1;
}

static int time_now(double *time)
{
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
        perror("clock_gettime");
        return 0;
    }
    *time = (double)value.tv_sec + (double)value.tv_nsec / 1000000000.0;
    return 1;
}

static void prepare_batch(const Mnist *dataset, size_t offset, size_t count, double *inputs)
{
    for (size_t i = 0; i < count; ++i)
        lenet_preprocess(&dataset->images[offset + i], inputs + i * INPUT_VALUES);
}

static int train(const Options *options, const Mnist *training, LeNet5 *model,
                 LeNet5 *gradient, double *inputs, LenetCuda *context)
{
    double start, end;
    if (!time_now(&start))
        return 0;
#ifdef LENET_GPU
    const Feature *features;
#else
    (void)context;
    Feature scratch;
#endif
    for (size_t epoch = 0; epoch < options->epochs; ++epoch) {
        for (size_t offset = 0; offset < training->count;) {
            const size_t remaining = training->count - offset;
            const size_t count = remaining < options->batch ? remaining : options->batch;
            prepare_batch(training, offset, count, inputs);
            memset(gradient, 0, sizeof(*gradient));
#ifdef LENET_GPU
            if (!lenet_cuda_upload(context, model))
                return 0;
            features = lenet_cuda_features(context, inputs, count);
            if (!features)
                return 0;
#endif
            for (size_t i = 0; i < count; ++i) {
                const double *input = inputs + i * INPUT_VALUES;
#ifdef LENET_GPU
                const Feature *sample = &features[i];
#else
                lenet_forward(model, input, &scratch);
                const Feature *sample = &scratch;
#endif
                if (!lenet_accumulate(model, input, sample, training->labels[offset + i], gradient)) {
                    fputs("Invalid training scores or label\n", stderr);
                    return 0;
                }
            }
            if (!lenet_apply(model, gradient, count)) {
                fputs("Parameter update would produce a non-finite value\n", stderr);
                return 0;
            }
            offset += count;
        }
    }
    if (!time_now(&end))
        return 0;
    printf("Training wall seconds: %.9f\n", end - start);
    return 1;
}

static int classify(const Options *options, const Mnist *test, const LeNet5 *model,
                    double *inputs, LenetCuda *context)
{
    double start, end;
    size_t matrix[CLASSES][CLASSES] = {{0}};
    size_t correct = 0;
    if (!time_now(&start))
        return 0;
#ifdef LENET_GPU
    if (!lenet_cuda_upload(context, model))
        return 0;
#else
    (void)context;
    Feature scratch;
#endif
    for (size_t offset = 0; offset < test->count;) {
        const size_t remaining = test->count - offset;
        const size_t count = remaining < options->batch ? remaining : options->batch;
        prepare_batch(test, offset, count, inputs);
#ifdef LENET_GPU
        const double *outputs = lenet_cuda_scores(context, inputs, count);
        if (!outputs)
            return 0;
#endif
        for (size_t i = 0; i < count; ++i) {
#ifdef LENET_GPU
            const double *scores = outputs + i * CLASSES;
#else
            lenet_forward(model, inputs + i * INPUT_VALUES, &scratch);
            const double *scores = scratch.values + A_OUTPUT;
#endif
            const int predicted = lenet_classify(scores);
            const int actual = test->labels[offset + i];
            if (predicted < 0 || actual >= CLASSES) {
                fputs("Invalid classification scores or label\n", stderr);
                return 0;
            }
            ++matrix[actual][predicted];
            correct += predicted == actual;
        }
        offset += count;
    }
    if (!time_now(&end))
        return 0;

    size_t total = 0, diagonal = 0;
    puts("Confusion matrix (rows true, columns predicted):");
    for (int row = 0; row < CLASSES; ++row) {
        for (int col = 0; col < CLASSES; ++col) {
            printf("%s%zu", col ? " " : "", matrix[row][col]);
            total += matrix[row][col];
        }
        diagonal += matrix[row][row];
        putchar('\n');
    }
    if (total != test->count || diagonal != correct) {
        fputs("Confusion matrix is inconsistent\n", stderr);
        return 0;
    }
    printf("Accuracy: %zu / %zu (%.2f%%)\n", correct, total, 100.0 * correct / total);
    printf("Classification wall seconds: %.9f\n", end - start);
    return 1;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        usage(stdout, argv[0]);
        return EXIT_SUCCESS;
    }
    Options options;
    if (!options_parse(argc, argv, &options)) {
        usage(stderr, argv[0]);
        return EXIT_FAILURE;
    }
    if (options.verify)
        return lenet_verify() ? EXIT_SUCCESS : EXIT_FAILURE;

    Mnist training = {0}, test = {0};
    LeNet5 *model = NULL, *gradient = NULL;
    double *inputs = NULL;
    LenetCuda *context = NULL;
    int result = EXIT_FAILURE;
    if (!mnist_load(options.directory, "train", options.train_limit, &training) ||
        !mnist_load(options.directory, "t10k", options.test_limit, &test))
        goto done;
    model = malloc(sizeof(*model));
    gradient = malloc(sizeof(*gradient));
    inputs = malloc(options.batch * INPUT_VALUES * sizeof(*inputs));
    if (!model || !gradient || !inputs) {
        fputs("Could not allocate training workspace\n", stderr);
        goto done;
    }
#ifdef LENET_GPU
    context = lenet_cuda_create(options.batch);
    if (!context)
        goto done;
    puts("Backend: CUDA forward, CPU backpropagation");
#else
    puts("Backend: CPU");
#endif

    printf("Train images: %zu\nTest images: %zu\nEpochs: %zu\nBatch size: %zu\nSeed: %lu\n",
           training.count, test.count, options.epochs, options.batch, (unsigned long)options.seed);
    lenet_initialize(model, options.seed);
    if (train(&options, &training, model, gradient, inputs, context) &&
        classify(&options, &test, model, inputs, context))
        result = EXIT_SUCCESS;
done:
#ifdef LENET_GPU
    if (!lenet_cuda_destroy(context))
        result = EXIT_FAILURE;
#endif
    free(inputs);
    free(gradient);
    free(model);
    mnist_free(&training);
    mnist_free(&test);
    return result;
}
