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

.PHONY: all cpu gpu lenet_cpu lenet_gpu check-cpu check-gpu clean
all: cpu gpu
cpu lenet_cpu: $(CPU)
gpu lenet_gpu: $(GPU)

$(BUILD):
ifeq ($(OS),Windows_NT)
	cmd.exe /c mkdir "$@"
else
	mkdir -p "$@"
endif

$(BUILD)/%.o: %.c lenet.h mnist.h verify.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c "$<" -o "$@"

$(BUILD)/main_gpu.o: main.c lenet.h mnist.h verify.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DLENET_GPU -c "$<" -o "$@"

$(BUILD)/verify_gpu.o: verify.c lenet.h verify.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DLENET_GPU -c "$<" -o "$@"

$(BUILD)/lenet_cuda.o: lenet_cuda.cu lenet.h | $(BUILD)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) $(ARCH_FLAG) -c "$<" -o "$@"

$(CPU): $(BUILD)/main.o $(BUILD)/verify.o $(COMMON)
	$(CC) $(LDFLAGS) -o "$@" $^ -lm $(LDLIBS)

$(GPU): $(BUILD)/main_gpu.o $(BUILD)/verify_gpu.o $(COMMON) $(BUILD)/lenet_cuda.o
	$(NVCC) $(NVCCFLAGS) $(ARCH_FLAG) $(LDFLAGS) -o "$@" $^ -lm $(LDLIBS)

check-cpu: cpu
	"./$(CPU)" --verify
	$(PYTHON) tests/check_idx.py "./$(CPU)"

check-gpu: gpu
	"./$(GPU)" --verify

clean:
	$(RM) $(wildcard $(BUILD)/*.o) $(CPU) $(GPU)
