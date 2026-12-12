CC = gcc
CFLAGS ?= -O2 -Wall
PTHREAD_FLAGS = -pthread

PROGRAMS = gaussian_seq gaussian_par qsort_seq qsort_par
EXAMPLES = matmul_seq bankaccount falsesharing \
           pthreadcreate1 pthreadcreate2 pthreadcreate3

.PHONY: all clean
all: $(PROGRAMS) $(EXAMPLES)

$(PROGRAMS) $(EXAMPLES):
	$(CC) $(CPPFLAGS) $(CFLAGS) $(THREAD_FLAGS) $(LDFLAGS) -o $@ $(filter %.c,$^) $(LDLIBS)

gaussian_par qsort_par bankaccount falsesharing pthreadcreate1 pthreadcreate2 pthreadcreate3: THREAD_FLAGS = $(PTHREAD_FLAGS)

gaussian_seq: gaussianseq.c gaussian.c gaussian.h support.h
gaussian_par: gaussianpar.c gaussian.c gaussian.h support.h
qsort_seq: qsortseq.c quicksort.c quicksort.h support.h
qsort_par: qsortpthread.c quicksort.c quicksort.h support.h

matmul_seq: examples/matmulseq.c
bankaccount: examples/bankaccount.c
falsesharing: examples/falsesharing.c
pthreadcreate1: examples/pthreadcreate.c
pthreadcreate2: examples/pthreadcreate2.c
pthreadcreate3: examples/pthreadcreate3.c

clean:
	rm -f $(PROGRAMS) $(EXAMPLES)
