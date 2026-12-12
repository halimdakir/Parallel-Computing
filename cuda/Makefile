CXX = g++
NVCC = nvcc
PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
NVCCFLAGS ?= -std=c++17 -O2
CUDA_ARCH ?=
BUILD_DIR ?= build
EXEEXT ?= $(if $(filter Windows_NT,$(OS)),.exe,)
ARCH_FLAG = $(if $(CUDA_ARCH),-arch=$(CUDA_ARCH))
RUN = $(PYTHON) run.py --build-dir "$(abspath $(BUILD_DIR))"

CPU_TARGETS = oddevensort_seq gauss_sequential
GPU_TARGETS = oddevensort_task1 oddevensort_task2 gauss_parallel
TARGETS = $(CPU_TARGETS) $(GPU_TARGETS)
ODD_EVEN_TARGETS = oddevensort_seq oddevensort_task1 oddevensort_task2
GAUSS_TARGETS = gauss_sequential gauss_parallel
ODD_EVEN_HEADERS = odd-even-sort/odd_even.hpp common.hpp
GAUSS_HEADERS = gauss-jordan/gauss_jordan.hpp common.hpp

.PHONY: all cpu gpu odd-even gauss-jordan check-cpu check-gpu check-gauss-gpu bench-sort bench-gauss run-gauss-cpu run-gauss-gpu clean clean-odd-even clean-gauss-jordan $(TARGETS)
all: cpu gpu
cpu: $(CPU_TARGETS)
gpu: $(GPU_TARGETS)
odd-even: $(ODD_EVEN_TARGETS)
gauss-jordan: $(GAUSS_TARGETS)

$(TARGETS): %: $(BUILD_DIR)/%$(EXEEXT)

$(BUILD_DIR):
ifeq ($(OS),Windows_NT)
	cmd.exe /c mkdir "$@"
else
	mkdir -p "$@"
endif

$(BUILD_DIR)/oddevensort_seq$(EXEEXT): odd-even-sort/oddevensort.cpp $(ODD_EVEN_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -o "$@" $< $(LDLIBS)

$(BUILD_DIR)/gauss_sequential$(EXEEXT): gauss-jordan/gaussjordanseq.cpp $(GAUSS_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -o "$@" $< $(LDLIBS)

$(BUILD_DIR)/oddevensort_task1$(EXEEXT): odd-even-sort/oddevensort_single_kernel.cu odd-even-sort/odd_even_cuda.cuh device.cuh $(ODD_EVEN_HEADERS) | $(BUILD_DIR)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) $(ARCH_FLAG) -o "$@" $<

$(BUILD_DIR)/oddevensort_task2$(EXEEXT): odd-even-sort/oddevensort_multi_kernel.cu odd-even-sort/odd_even_cuda.cuh device.cuh $(ODD_EVEN_HEADERS) | $(BUILD_DIR)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) $(ARCH_FLAG) -o "$@" $<

$(BUILD_DIR)/gauss_parallel$(EXEEXT): gauss-jordan/gaussjordanparallel.cu device.cuh $(GAUSS_HEADERS) | $(BUILD_DIR)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) $(ARCH_FLAG) -o "$@" $<

check-cpu: cpu
	$(RUN) verify cpu

check-gpu: all
	$(RUN) verify gpu

check-gauss-gpu: gauss-jordan
	$(RUN) verify gpu --algorithm gauss

bench-sort: odd-even
	$(RUN) bench sort

bench-gauss: gauss-jordan
	$(RUN) bench gauss

run-gauss-cpu: gauss_sequential
	"$(BUILD_DIR)/gauss_sequential$(EXEEXT)"

run-gauss-gpu: gauss_parallel
	"$(BUILD_DIR)/gauss_parallel$(EXEEXT)"

clean: clean-odd-even clean-gauss-jordan

clean-odd-even:
	$(RM) $(addprefix $(BUILD_DIR)/,$(addsuffix $(EXEEXT),$(ODD_EVEN_TARGETS)))

clean-gauss-jordan:
	$(RM) $(addprefix $(BUILD_DIR)/,$(addsuffix $(EXEEXT),$(GAUSS_TARGETS)))
