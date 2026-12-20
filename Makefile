CC       ?= gcc
NVCC     ?= nvcc
CFLAGS   ?= -O3 -fopenmp -ffp-contract=off -shared -fPIC
LDFLAGS  ?= -lm -ldl
CUDA_ARCH ?= -gencode arch=compute_80,code=sm_80 \
             -gencode arch=compute_86,code=sm_86 \
             -gencode arch=compute_89,code=sm_89 \
             -gencode arch=compute_90,code=sm_90 \
             -gencode arch=compute_90,code=compute_90

BUILD_DIR := build
CSRC_DIR  := csrc

CPU_LIBS := $(BUILD_DIR)/libqwen4_35b_hg4_engine.so \
            $(BUILD_DIR)/libuniversal_hg4_engine.so \
            $(BUILD_DIR)/libhg4_fast_packer.so

CUDA_LIB := $(BUILD_DIR)/libhg_cuda_accel.so

.PHONY: all cpu cuda test clean

all: cpu

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/libqwen4_35b_hg4_engine.so: $(CSRC_DIR)/qwen4_35b_hg4_engine.c $(CSRC_DIR)/hg_cuda_hook.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/libuniversal_hg4_engine.so: $(CSRC_DIR)/universal_hg4_engine.c $(CSRC_DIR)/hg_cuda_hook.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/libhg4_fast_packer.so: $(CSRC_DIR)/hg4_fast_packer.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -o $@ -lm

cpu: $(CPU_LIBS)

$(CUDA_LIB): $(CSRC_DIR)/hg_cuda_accel.cu | $(BUILD_DIR)
	$(NVCC) -O3 --use_fast_math -Xcompiler -fPIC -shared $(CUDA_ARCH) $< -o $@

cuda: cpu $(CUDA_LIB)

test: cpu
	pytest tests/test_hg4_cli.py -v

clean:
	rm -f $(BUILD_DIR)/*.so $(BUILD_DIR)/*.o
