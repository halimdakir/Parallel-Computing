/*
The MIT License(MIT)
Copyright(c) 2016 Fan Wen Jie

Permission is hereby granted, free of charge, to any person obtaining a copy
of this softwareand associated documentation files(the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and /or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions :

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// Source: https://github.com/fan-wenjie/LeNet-5

#include "lenet.h"

#include <math.h>
#include <string.h>

static void fill_weights(double *values, int inputs, int outputs, int area, uint32_t *state)
{
    const double scale = sqrt(6.0 / (area * (inputs + outputs)));
    for (int i = 0; i < inputs * outputs * area; ++i) {
        *state = UINT32_C(1664525) * *state + UINT32_C(1013904223);
        values[i] = scale * (2.0 * (*state / 4294967296.0) - 1.0);
    }
}

void lenet_initialize(LeNet5 *model, uint32_t seed)
{
    *model = (LeNet5){0};
    fill_weights(model->values + W_C1, 1, C1_CHANNELS, KERNEL_VALUES, &seed);
    fill_weights(model->values + W_C2, C1_CHANNELS, C2_CHANNELS, KERNEL_VALUES, &seed);
    fill_weights(model->values + W_C3, C2_CHANNELS, C3_CHANNELS, KERNEL_VALUES, &seed);
    fill_weights(model->values + W_OUTPUT, C3_CHANNELS, CLASSES, 1, &seed);
}

void lenet_preprocess(const Image *image, double input[INPUT_VALUES])
{
    const int pixels = IMAGE_SIDE * IMAGE_SIDE;
    double sum = 0, squares = 0;
    memset(input, 0, INPUT_VALUES * sizeof(*input));
    for (int i = 0; i < pixels; ++i) {
        const double value = image->pixels[i];
        sum += value;
        squares += value * value;
    }
    const double mean = sum / pixels;
    const double variance = squares / pixels - mean * mean;
    if (variance <= 0.0)
        return;

    const double inverse_stddev = 1.0 / sqrt(variance);
    const int padding = (INPUT_SIDE - IMAGE_SIDE) / 2;
    for (int row = 0; row < IMAGE_SIDE; ++row) {
        for (int column = 0; column < IMAGE_SIDE; ++column) {
            input[(row + padding) * INPUT_SIDE + column + padding] =
                (image->pixels[row * IMAGE_SIDE + column] - mean) * inverse_stddev;
        }
    }
}

static double relu(double value)
{
    return value < 0.0 ? 0.0 : value;
}

static void convolution(const double *input, double *output, const double *weights, const double *bias,
                        int input_channels, int output_channels, int input_side, int output_side)
{
    for (int oc = 0; oc < output_channels; ++oc) {
        for (int row = 0; row < output_side; ++row) {
            for (int col = 0; col < output_side; ++col) {
                double sum = 0.0;
                for (int ic = 0; ic < input_channels; ++ic) {
                    const double *filter = weights + (ic * output_channels + oc) * KERNEL_VALUES;
                    const double *plane = input + ic * input_side * input_side;
                    for (int y = 0; y < KERNEL_SIDE; ++y) {
                        for (int x = 0; x < KERNEL_SIDE; ++x)
                            sum += plane[(row + y) * input_side + col + x] * filter[y * KERNEL_SIDE + x];
                    }
                }
                output[(oc * output_side + row) * output_side + col] = relu(sum + bias[oc]);
            }
        }
    }
}

static int pool_winner(const double *plane, int side, int row, int column)
{
    const int first = 2 * row * side + 2 * column;
    int winner = first;
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            const int candidate = first + y * side + x;
            if (plane[candidate] > plane[winner])
                winner = candidate;
        }
    }
    return winner;
}

static void pool(const double *input, double *output, int channels, int size)
{
    const int side = 2 * size;
    for (int channel = 0; channel < channels; ++channel) {
        const double *plane = input + channel * side * side;
        for (int row = 0; row < size; ++row) {
            for (int col = 0; col < size; ++col)
                output[(channel * size + row) * size + col] = plane[pool_winner(plane, side, row, col)];
        }
    }
}

void lenet_forward(const LeNet5 *model, const double input[INPUT_VALUES], Feature *features)
{
    const double *p = model->values;
    double *a = features->values;
    convolution(input, a + A_C1, p + W_C1, p + B_C1, 1, C1_CHANNELS, INPUT_SIDE, C1_SIDE);
    pool(a + A_C1, a + A_P1, C1_CHANNELS, P1_SIDE);
    convolution(a + A_P1, a + A_C2, p + W_C2, p + B_C2, C1_CHANNELS, C2_CHANNELS, P1_SIDE, C2_SIDE);
    pool(a + A_C2, a + A_P2, C2_CHANNELS, P2_SIDE);
    convolution(a + A_P2, a + A_C3, p + W_C3, p + B_C3, C2_CHANNELS, C3_CHANNELS, P2_SIDE, C3_SIDE);
    for (int output = 0; output < CLASSES; ++output) {
        double sum = 0.0;
        for (int input_index = 0; input_index < C3_CHANNELS; ++input_index)
            sum += a[A_C3 + input_index] * p[W_OUTPUT + input_index * CLASSES + output];
        a[A_OUTPUT + output] = relu(sum + p[B_OUTPUT + output]);
    }
}

int lenet_classify(const double scores[CLASSES])
{
    int best = 0;
    for (int i = 0; i < CLASSES; ++i) {
        if (!isfinite(scores[i]))
            return -1;
        if (scores[i] > scores[best])
            best = i;
    }
    return best;
}

/* Half squared error on softmax probabilities, differentiated through the output ReLU. */
static double output_loss(const double *scores, unsigned label, double *gradient)
{
    const int best = lenet_classify(scores);
    if (best < 0 || label >= CLASSES)
        return NAN;

    double probability[CLASSES], total = 0.0;
    for (int i = 0; i < CLASSES; ++i) {
        probability[i] = exp(scores[i] - scores[best]);
        total += probability[i];
    }

    double difference[CLASSES], loss = 0.0, inner = 0.0;
    for (unsigned i = 0; i < CLASSES; ++i) {
        probability[i] /= total;
        difference[i] = probability[i] - (i == label);
        loss += 0.5 * difference[i] * difference[i];
        inner += difference[i] * probability[i];
    }
    if (gradient) {
        for (int i = 0; i < CLASSES; ++i)
            gradient[i] = scores[i] > 0.0 ? probability[i] * (difference[i] - inner) : 0.0;
    }
    return loss;
}

double lenet_loss(const Feature *features, unsigned label)
{
    return output_loss(features->values + A_OUTPUT, label, NULL);
}

static void convolution_gradient(const double *input, const double *output, const double *errors,
                                 double *input_errors, const double *weights, double *d_weights,
                                 double *d_bias, int input_channels, int output_channels,
                                 int input_side, int output_side)
{
    for (int oc = 0; oc < output_channels; ++oc) {
        for (int row = 0; row < output_side; ++row) {
            for (int col = 0; col < output_side; ++col) {
                const int index = (oc * output_side + row) * output_side + col;
                const double delta = errors[index];
                if (output[index] <= 0.0 || delta == 0.0)
                    continue;
                d_bias[oc] += delta;
                for (int ic = 0; ic < input_channels; ++ic) {
                    const int filter = (ic * output_channels + oc) * KERNEL_VALUES;
                    for (int y = 0; y < KERNEL_SIDE; ++y) {
                        for (int x = 0; x < KERNEL_SIDE; ++x) {
                            const int entry = (ic * input_side + row + y) * input_side + col + x;
                            const int weight = filter + y * KERNEL_SIDE + x;
                            d_weights[weight] += input[entry] * delta;
                            if (input_errors)
                                input_errors[entry] += weights[weight] * delta;
                        }
                    }
                }
            }
        }
    }
}

static void pool_gradient(const double *input, const double *errors, double *input_errors,
                          int channels, int size)
{
    const int side = 2 * size;
    for (int channel = 0; channel < channels; ++channel) {
        const int offset = channel * side * side;
        for (int row = 0; row < size; ++row) {
            for (int col = 0; col < size; ++col) {
                const int winner = pool_winner(input + offset, side, row, col);
                input_errors[offset + winner] = errors[(channel * size + row) * size + col];
            }
        }
    }
}

int lenet_accumulate(const LeNet5 *model, const double input[INPUT_VALUES], const Feature *features,
                     unsigned label, LeNet5 *gradient)
{
    Feature errors = {0};
    double *e = errors.values;
    double *g = gradient->values;
    const double *a = features->values, *p = model->values;
    if (!isfinite(output_loss(a + A_OUTPUT, label, e + A_OUTPUT)))
        return 0;

    for (int output = 0; output < CLASSES; ++output) {
        const double delta = e[A_OUTPUT + output];
        g[B_OUTPUT + output] += delta;
        for (int i = 0; i < C3_CHANNELS; ++i) {
            const int weight = W_OUTPUT + i * CLASSES + output;
            g[weight] += a[A_C3 + i] * delta;
            e[A_C3 + i] += p[weight] * delta;
        }
    }

    convolution_gradient(a + A_P2, a + A_C3, e + A_C3, e + A_P2, p + W_C3,
                         g + W_C3, g + B_C3, C2_CHANNELS, C3_CHANNELS, P2_SIDE, C3_SIDE);
    pool_gradient(a + A_C2, e + A_P2, e + A_C2, C2_CHANNELS, P2_SIDE);
    convolution_gradient(a + A_P1, a + A_C2, e + A_C2, e + A_P1, p + W_C2,
                         g + W_C2, g + B_C2, C1_CHANNELS, C2_CHANNELS, P1_SIDE, C2_SIDE);
    pool_gradient(a + A_C1, e + A_P1, e + A_C1, C1_CHANNELS, P1_SIDE);
    convolution_gradient(input, a + A_C1, e + A_C1, NULL, p + W_C1,
                         g + W_C1, g + B_C1, 1, C1_CHANNELS, INPUT_SIDE, C1_SIDE);
    return 1;
}

int lenet_apply(LeNet5 *model, const LeNet5 *gradient, size_t count)
{
    if (!count)
        return 0;
    const double scale = 0.5 / count;
    for (int i = 0; i < PARAMETER_VALUES; ++i) {
        if (!isfinite(model->values[i] - scale * gradient->values[i]))
            return 0;
    }
    for (int i = 0; i < PARAMETER_VALUES; ++i)
        model->values[i] -= scale * gradient->values[i];
    return 1;
}
