NVCC ?= /usr/local/cuda/bin/nvcc
# Strictly symmetric flags for baseline and solution (no asymmetric --use_fast_math)
NVCC_FLAGS := -O3 -std=c++20 -arch=sm_89 -lineinfo -Xcompiler -Wall,-Wextra
LDFLAGS := -lcublas -lcublasLt

BUILD_DIR := build
TARGET := $(BUILD_DIR)/bench_gdn

.PHONY: all clean run

all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/gdn_baseline.o: baseline/gdn_baseline.cu bench/gdn_abi.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/gdn_solution.o: solution/gdn_solution.cu bench/gdn_abi.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/bench_gdn.o: bench/bench_gdn.cu bench/gdn_abi.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(TARGET): $(BUILD_DIR)/gdn_baseline.o $(BUILD_DIR)/gdn_solution.o $(BUILD_DIR)/bench_gdn.o
	$(NVCC) $(NVCC_FLAGS) $^ -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD_DIR)
