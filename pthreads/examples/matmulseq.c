/* Sequential matrix multiplication for the row-decomposition exercise. */
#include <stdio.h>
#include <stdlib.h>

#ifndef SIZE
#define SIZE 2048
#endif

static double a[SIZE][SIZE];
static double b[SIZE][SIZE];
static double c[SIZE][SIZE];

int main(void)
{
    for (int row = 0; row < SIZE; ++row) {
        for (int column = 0; column < SIZE; ++column) {
            a[row][column] = 1.0;
            b[row][column] = 1.0;
        }
    }

    for (int row = 0; row < SIZE; ++row) {
        for (int column = 0; column < SIZE; ++column) {
            for (int k = 0; k < SIZE; ++k)
                c[row][column] += a[row][k] * b[k][column];
        }
    }

    for (int row = 0; row < SIZE; ++row) {
        for (int column = 0; column < SIZE; ++column) {
            if (c[row][column] != SIZE) {
                fputs("Matrix product verification failed\n", stderr);
                return EXIT_FAILURE;
            }
        }
    }
    return EXIT_SUCCESS;
}
