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

#ifndef LENET_H
#define LENET_H

#include <stddef.h>
#include <stdint.h>

enum {
    IMAGE_SIDE = 28, INPUT_SIDE = 32, INPUT_VALUES = INPUT_SIDE * INPUT_SIDE,
    KERNEL_SIDE = 5, KERNEL_VALUES = KERNEL_SIDE * KERNEL_SIDE,
    C1_CHANNELS = 6, C1_SIDE = 28, P1_SIDE = 14,
    C2_CHANNELS = 16, C2_SIDE = 10, P2_SIDE = 5,
    C3_CHANNELS = 120, C3_SIDE = 1, CLASSES = 10,
    LENET_MAX_BATCH = 1024
};

enum {
    A_C1 = 0,
    A_P1 = A_C1 + C1_CHANNELS * C1_SIDE * C1_SIDE,
    A_C2 = A_P1 + C1_CHANNELS * P1_SIDE * P1_SIDE,
    A_P2 = A_C2 + C2_CHANNELS * C2_SIDE * C2_SIDE,
    A_C3 = A_P2 + C2_CHANNELS * P2_SIDE * P2_SIDE,
    A_OUTPUT = A_C3 + C3_CHANNELS * C3_SIDE * C3_SIDE,
    ACTIVATION_VALUES = A_OUTPUT + CLASSES
};

enum {
    W_C1 = 0,
    W_C2 = W_C1 + C1_CHANNELS * KERNEL_VALUES,
    W_C3 = W_C2 + C1_CHANNELS * C2_CHANNELS * KERNEL_VALUES,
    W_OUTPUT = W_C3 + C2_CHANNELS * C3_CHANNELS * KERNEL_VALUES,
    B_C1 = W_OUTPUT + C3_CHANNELS * CLASSES,
    B_C2 = B_C1 + C1_CHANNELS,
    B_C3 = B_C2 + C2_CHANNELS,
    B_OUTPUT = B_C3 + C3_CHANNELS,
    PARAMETER_VALUES = B_OUTPUT + CLASSES
};

typedef struct { uint8_t pixels[IMAGE_SIDE * IMAGE_SIDE]; } Image;
typedef struct { double values[PARAMETER_VALUES]; } LeNet5;
typedef struct { double values[ACTIVATION_VALUES]; } Feature;

#ifdef __cplusplus
extern "C" {
#endif

void lenet_initialize(LeNet5 *model, uint32_t seed);
void lenet_preprocess(const Image *image, double input[INPUT_VALUES]);
void lenet_forward(const LeNet5 *model, const double input[INPUT_VALUES], Feature *features);
double lenet_loss(const Feature *features, unsigned label);
int lenet_accumulate(const LeNet5 *model, const double input[INPUT_VALUES], const Feature *features,
                     unsigned label, LeNet5 *gradient);
int lenet_apply(LeNet5 *model, const LeNet5 *gradient, size_t count);
int lenet_classify(const double scores[CLASSES]);

typedef struct LenetCuda LenetCuda;
LenetCuda *lenet_cuda_create(size_t capacity);
int lenet_cuda_destroy(LenetCuda *context);
int lenet_cuda_upload(LenetCuda *context, const LeNet5 *model);
/* Returned storage belongs to the context and is reused on subsequent calls. */
const Feature *lenet_cuda_features(LenetCuda *context, const double *inputs, size_t count);
const double *lenet_cuda_scores(LenetCuda *context, const double *inputs, size_t count);

#ifdef __cplusplus
}
#endif

#endif
