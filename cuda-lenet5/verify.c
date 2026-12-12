#include "lenet.h"
#include "verify.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { FIXTURE_BATCH = 3 };

typedef struct {
    LeNet5 model;
    LeNet5 reference;
    LeNet5 gradient;
#ifdef LENET_GPU
    LeNet5 device_model;
    LeNet5 device_gradient;
#endif
    double inputs[FIXTURE_BATCH * INPUT_VALUES];
    Feature features[FIXTURE_BATCH];
    Feature scratch;
} Fixture;

static int near(double actual, double expected, double absolute, double relative)
{
    return isfinite(actual) && isfinite(expected) &&
           fabs(actual - expected) <= absolute + relative * fmax(fabs(actual), fabs(expected));
}

static int verify_input(Fixture *fixture)
{
    Image image;
    memset(image.pixels, 127, sizeof(image.pixels));
    lenet_preprocess(&image, fixture->inputs);
    for (int i = 0; i < INPUT_VALUES; ++i) {
        if (fixture->inputs[i] != 0.0)
            return 0;
    }

    for (int sample = 1; sample < FIXTURE_BATCH; ++sample) {
        for (size_t i = 0; i < sizeof(image.pixels); ++i)
            image.pixels[i] = (uint8_t)((i * (size_t)(17 + sample) + i / IMAGE_SIDE * 7) % 256);
        double *input = fixture->inputs + sample * INPUT_VALUES;
        lenet_preprocess(&image, input);

        const int padding = (INPUT_SIDE - IMAGE_SIDE) / 2;
        double sum = 0.0, squares = 0.0;
        for (int row = 0; row < INPUT_SIDE; ++row) {
            for (int column = 0; column < INPUT_SIDE; ++column) {
                const double value = input[row * INPUT_SIDE + column];
                if ((row < padding || row >= INPUT_SIDE - padding ||
                     column < padding || column >= INPUT_SIDE - padding) && value != 0.0)
                    return 0;
                sum += value;
                squares += value * value;
            }
        }
        if (!near(sum, 0.0, 1e-10, 0.0) ||
            !near(squares, IMAGE_SIDE * IMAGE_SIDE, 1e-9, 0.0))
            return 0;
    }
    return 1;
}

static int verify_gradient(Fixture *fixture)
{
    const double *input = fixture->inputs + INPUT_VALUES;
    const unsigned label = 5;
    const double step = 1e-5;
    fixture->model.values[B_OUTPUT] = -10.0;
    fixture->model.values[B_OUTPUT + label] = 0.5;
    lenet_forward(&fixture->model, input, &fixture->scratch);
    if (!lenet_accumulate(&fixture->model, input, &fixture->scratch, label, &fixture->gradient))
        return 0;

    /* Take an active weight from each layer and check both active and inactive output biases. */
    const int offsets[] = {W_C1, W_C2, W_C3, W_OUTPUT, B_C1};
    int parameters[] = {0, 0, 0, 0, B_OUTPUT, B_OUTPUT + (int)label};
    for (int layer = 0; layer < 4; ++layer) {
        int selected = offsets[layer];
        for (int i = selected + 1; i < offsets[layer + 1]; ++i) {
            if (fabs(fixture->gradient.values[i]) > fabs(fixture->gradient.values[selected]))
                selected = i;
        }
        if (fabs(fixture->gradient.values[selected]) < 1e-8)
            return 0;
        parameters[layer] = selected;
    }

    for (size_t i = 0; i < sizeof(parameters) / sizeof(*parameters); ++i) {
        const int parameter = parameters[i];
        double *weight = fixture->model.values + parameter;
        const double saved = *weight;
        *weight = saved + step;
        lenet_forward(&fixture->model, input, &fixture->scratch);
        const double high = lenet_loss(&fixture->scratch, label);
        *weight = saved - step;
        lenet_forward(&fixture->model, input, &fixture->scratch);
        const double low = lenet_loss(&fixture->scratch, label);
        *weight = saved;
        const double numerical = (high - low) / (2 * step);
        if (!near(fixture->gradient.values[parameter], numerical, 2e-8, 2e-4)) {
            fprintf(stderr, "Gradient mismatch at parameter %d: analytical %.9g, finite difference %.9g\n",
                    parameter, fixture->gradient.values[parameter], numerical);
            return 0;
        }
    }

    lenet_forward(&fixture->model, input, &fixture->scratch);
    const double before = lenet_loss(&fixture->scratch, label);
    if (!lenet_apply(&fixture->model, &fixture->gradient, 1))
        return 0;
    lenet_forward(&fixture->model, input, &fixture->scratch);
    return lenet_loss(&fixture->scratch, label) < before;
}

#ifdef LENET_GPU
static int compare_values(const char *name, const double *host, const double *device, size_t count)
{
    for (size_t index = 0; index < count; ++index) {
        if (!near(host[index], device[index], 1e-10, 1e-8)) {
            fprintf(stderr, "%s mismatch at %zu: CPU %.17g, CUDA %.17g\n",
                    name, index, host[index], device[index]);
            return 0;
        }
    }
    return 1;
}

static int verify_gpu(Fixture *fixture)
{
    LenetCuda *context = lenet_cuda_create(FIXTURE_BATCH + 1);
    if (!context)
        return 0;
    int passed = 0;
    lenet_initialize(&fixture->model, 42);
    fixture->device_model = fixture->model;
    memset(&fixture->gradient, 0, sizeof(fixture->gradient));
    const unsigned labels[] = {2, 5, 7};
    if (!lenet_cuda_upload(context, &fixture->device_model))
        goto done;
    const Feature *device = lenet_cuda_features(context, fixture->inputs, FIXTURE_BATCH);
    if (!device)
        goto done;

    for (int i = 0; i < FIXTURE_BATCH; ++i) {
        const double *input = fixture->inputs + i * INPUT_VALUES;
        lenet_forward(&fixture->model, input, &fixture->features[i]);
        if (!compare_values("forward activations", fixture->features[i].values, device[i].values,
                            ACTIVATION_VALUES) ||
            !lenet_accumulate(&fixture->model, input, &fixture->features[i], labels[i], &fixture->gradient) ||
            !lenet_accumulate(&fixture->device_model, input, &device[i], labels[i],
                               &fixture->device_gradient))
            goto done;
    }
    if (!compare_values("batch gradient", fixture->gradient.values, fixture->device_gradient.values,
                        PARAMETER_VALUES) ||
        !lenet_apply(&fixture->model, &fixture->gradient, FIXTURE_BATCH) ||
        !lenet_apply(&fixture->device_model, &fixture->device_gradient, FIXTURE_BATCH) ||
        !compare_values("parameter update", fixture->model.values, fixture->device_model.values,
                        PARAMETER_VALUES) ||
        !lenet_cuda_upload(context, &fixture->device_model))
        goto done;

    for (int count = 1; count <= FIXTURE_BATCH; ++count) {
        const double *scores = lenet_cuda_scores(context, fixture->inputs, (size_t)count);
        if (!scores)
            goto done;
        for (int sample = 0; sample < count; ++sample) {
            lenet_forward(&fixture->model, fixture->inputs + sample * INPUT_VALUES, &fixture->scratch);
            const double *host = fixture->scratch.values + A_OUTPUT;
            if (!compare_values("classification scores", host, scores + sample * CLASSES, CLASSES) ||
                lenet_classify(host) != lenet_classify(scores + sample * CLASSES))
                goto done;
        }
    }
    passed = 1;
done:
    return lenet_cuda_destroy(context) && passed;
}
#endif

int lenet_verify(void)
{
    Fixture *fixture = calloc(1, sizeof(*fixture));
    if (!fixture) {
        fputs("Could not allocate verification fixture\n", stderr);
        return 0;
    }
    lenet_initialize(&fixture->model, 42);
    lenet_initialize(&fixture->reference, 42);
    int ok = memcmp(&fixture->model, &fixture->reference, sizeof(LeNet5)) == 0 &&
             verify_input(fixture) && verify_gradient(fixture);
    if (ok)
        puts("CPU verification passed: preprocessing, initialization, gradients and update.");

#ifdef LENET_GPU
    ok = ok && verify_gpu(fixture);
    if (ok)
        puts("CUDA parity passed: activations, gradients, parameter updates and predictions.");
#endif

    if (!ok)
        fputs("LeNet verification failed\n", stderr);
    free(fixture);
    return ok;
}
