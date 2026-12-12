#ifndef LENET_MNIST_H
#define LENET_MNIST_H

#include "lenet.h"

typedef struct {
    Image *images;
    uint8_t *labels;
    size_t count;
} Mnist;

int mnist_load(const char *directory, const char *split, size_t limit, Mnist *dataset);
void mnist_free(Mnist *dataset);

#endif
