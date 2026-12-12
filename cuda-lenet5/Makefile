CC = gcc
NVCC = nvcc
CFLAGS ?= -std=gnu17 -O2 -Wall -Wextra -ffp-contract=off
NVCCFLAGS ?= -std=c++17 -O2 --fmad=false
CUDA_ARCH ?=
ARCH_FLAG = $(if $(CUDA_ARCH),-arch=$(CUDA_ARCH))
PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)
EXEEXT ?= $(if $(filter Windows_NT,$(OS)),.exe,)
BUILD = build
COMMON = $(BUILD)/lenet.o $(BUILD)/mnist.o
CPU = $(BUILD)/lenet_cpu$(EXEEXT)
GPU = $(BUILD)/lenet_gpu$(EXEEXT)

.PHONY: all cpu lenet_cpu clean
all: cpu
cpu lenet_cpu: $(CPU)
$(BUILD):
ifeq ($(OS),Windows_NT)
	cmd.exe /c mkdir "$@"
else
	mkdir -p "$@"
endif

$(BUILD)/%.o: %.c lenet.h mnist.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c "$<" -o "$@"

$(CPU): $(BUILD)/main.o $(COMMON)
	$(CC) $(LDFLAGS) -o "$@" $^ -lm $(LDLIBS)

clean:
	$(RM) $(wildcard $(BUILD)/*.o) $(CPU)
