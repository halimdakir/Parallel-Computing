CC = gcc
CFLAGS ?= -std=gnu17 -O2 -Wall -Wextra
PTHREAD_FLAGS = -pthread
PYTHON ?= python3

PROGRAMS = gaussian_seq gaussian_par qsort_seq qsort_par
EXAMPLES = matmul_seq bankaccount bankaccount_mutex falsesharing \
           pthreadcreate1 pthreadcreate2 pthreadcreate3
PTHREAD_PROGRAMS = gaussian_par qsort_par bankaccount bankaccount_mutex \
                   falsesharing pthreadcreate1 pthreadcreate2 pthreadcreate3

.PHONY: all check clean
all: $(PROGRAMS) $(EXAMPLES)

$(PROGRAMS) $(EXAMPLES):
	$(CC) $(CPPFLAGS) $(CFLAGS) $(THREAD_FLAGS) $(LDFLAGS) -o $@ $(filter %.c,$^) $(LDLIBS)

$(PTHREAD_PROGRAMS): THREAD_FLAGS = $(PTHREAD_FLAGS)
bankaccount_mutex: override CPPFLAGS += -DBANKACCOUNT_MUTEX

gaussian_seq: gaussianseq.c gaussian.c gaussian.h support.h timing.h
gaussian_par: gaussianpar.c gaussian.c gaussian.h support.h timing.h
qsort_seq: qsortseq.c quicksort.c quicksort.h support.h timing.h
qsort_par: qsortpthread.c quicksort.c quicksort.h support.h timing.h

matmul_seq: examples/matmulseq.c
bankaccount bankaccount_mutex: examples/bankaccount.c support.h
falsesharing: examples/falsesharing.c support.h
pthreadcreate1: examples/pthreadcreate.c support.h
pthreadcreate2: examples/pthreadcreate2.c support.h
pthreadcreate3: examples/pthreadcreate3.c support.h

check: all
	$(PYTHON) tests/check.py

clean:
	rm -f $(PROGRAMS) $(EXAMPLES) $(addsuffix .exe,$(PROGRAMS) $(EXAMPLES))
