#include "mnist.h"

#include <stdio.h>
#include <stdlib.h>

enum { IMAGE_MAGIC = 2051, LABEL_MAGIC = 2049, MAX_IMAGES = 60000 };

_Static_assert(sizeof(Image) == IMAGE_SIDE * IMAGE_SIDE, "Unexpected image padding");

static int read_u32(FILE *file, uint32_t *value)
{
    uint8_t bytes[4];
    if (fread(bytes, 1, sizeof(bytes), file) != sizeof(bytes))
        return 0;
    *value = ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) |
             ((uint32_t)bytes[2] << 8) | bytes[3];
    return 1;
}

static int check_size(FILE *file, long header, long payload)
{
    return fseek(file, 0, SEEK_END) == 0 && ftell(file) == header + payload &&
           fseek(file, header, SEEK_SET) == 0;
}

void mnist_free(Mnist *dataset)
{
    free(dataset->images);
    free(dataset->labels);
    *dataset = (Mnist){0};
}

int mnist_load(const char *directory, const char *split, size_t limit, Mnist *dataset)
{
    char images_path[4096], labels_path[4096];
    const int images_length = snprintf(images_path, sizeof(images_path), "%s/%s-images-idx3-ubyte",
                                       directory, split);
    const int labels_length = snprintf(labels_path, sizeof(labels_path), "%s/%s-labels-idx1-ubyte",
                                       directory, split);
    if (images_length < 0 || (size_t)images_length >= sizeof(images_path) ||
        labels_length < 0 || (size_t)labels_length >= sizeof(labels_path)) {
        fputs("MNIST path is too long\n", stderr);
        return 0;
    }

    FILE *images = fopen(images_path, "rb");
    FILE *labels = fopen(labels_path, "rb");
    Mnist loaded = {0};
    const char *error = NULL;
    uint32_t image_magic, label_magic, image_count, label_count, rows, columns;

    if (!images || !labels) {
        error = "unable to open the image and label files";
    } else if (!read_u32(images, &image_magic) || !read_u32(images, &image_count) ||
               !read_u32(images, &rows) || !read_u32(images, &columns) ||
               !read_u32(labels, &label_magic) || !read_u32(labels, &label_count) ||
               image_magic != IMAGE_MAGIC || label_magic != LABEL_MAGIC ||
               rows != IMAGE_SIDE || columns != IMAGE_SIDE || image_count != label_count ||
               !image_count || image_count > MAX_IMAGES) {
        error = "invalid IDX header";
    } else if (!check_size(images, 16, (long)image_count * IMAGE_SIDE * IMAGE_SIDE) ||
               !check_size(labels, 8, label_count)) {
        error = "IDX file length does not match the header";
    } else if (limit > image_count) {
        error = "requested more examples than the split contains";
    } else {
        loaded.count = limit ? limit : image_count;
        loaded.images = malloc(loaded.count * sizeof(*loaded.images));
        loaded.labels = malloc(loaded.count * sizeof(*loaded.labels));
        if (!loaded.images || !loaded.labels) {
            error = "could not allocate the dataset";
        } else if (fread(loaded.images, sizeof(*loaded.images), loaded.count, images) != loaded.count ||
                   fread(loaded.labels, sizeof(*loaded.labels), loaded.count, labels) != loaded.count) {
            error = "short IDX read";
        } else {
            for (size_t i = 0; i < loaded.count; ++i) {
                if (loaded.labels[i] >= CLASSES) {
                    error = "label is outside 0-9";
                    break;
                }
            }
        }
    }

    if (images)
        fclose(images);
    if (labels)
        fclose(labels);
    if (error) {
        fprintf(stderr, "MNIST %s in %s: %s\n", split, directory, error);
        mnist_free(&loaded);
        return 0;
    }
    *dataset = loaded;
    return 1;
}
