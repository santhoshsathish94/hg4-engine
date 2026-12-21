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

V2_DIR   := $(CSRC_DIR)/v2
V2_CFLAGS := -std=c11 -O3 -fPIC -fopenmp -Wall -Wextra -Werror -I$(V2_DIR)
V2_SRCS  := $(V2_DIR)/hg4_format.c \
            $(V2_DIR)/hg4_backend_cpu.c \
            $(V2_DIR)/hg4_pool.c \
            $(V2_DIR)/hg4_graph.c \
            $(V2_DIR)/arch/llama.c \
            $(V2_DIR)/arch/qwen4.c \
            $(V2_DIR)/hg4_v2_api.c
V2_OBJS  := $(BUILD_DIR)/v2_hg4_format.o \
            $(BUILD_DIR)/v2_hg4_backend_cpu.o \
            $(BUILD_DIR)/v2_hg4_pool.o \
            $(BUILD_DIR)/v2_hg4_graph.o \
            $(BUILD_DIR)/v2_arch_llama.o \
            $(BUILD_DIR)/v2_arch_qwen4.o \
            $(BUILD_DIR)/v2_hg4_v2_api.o

PYTHON   ?= python3

.PHONY: all cpu cuda v2 v2-cuda test test-v2 clean

all: cpu v2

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

$(BUILD_DIR)/v2_hg4_format.o: $(V2_DIR)/hg4_format.c $(V2_DIR)/hg4_format.h | $(BUILD_DIR)
	$(CC) $(V2_CFLAGS) -c $< -o $@

$(BUILD_DIR)/v2_hg4_backend_cpu.o: $(V2_DIR)/hg4_backend_cpu.c $(V2_DIR)/hg4_backend.h | $(BUILD_DIR)
	$(CC) $(V2_CFLAGS) -c $< -o $@

$(BUILD_DIR)/v2_hg4_pool.o: $(V2_DIR)/hg4_pool.c $(V2_DIR)/hg4_pool.h | $(BUILD_DIR)
	$(CC) $(V2_CFLAGS) -c $< -o $@

$(BUILD_DIR)/v2_hg4_graph.o: $(V2_DIR)/hg4_graph.c $(V2_DIR)/hg4_graph.h | $(BUILD_DIR)
	$(CC) $(V2_CFLAGS) -c $< -o $@

$(BUILD_DIR)/v2_arch_llama.o: $(V2_DIR)/arch/llama.c $(V2_DIR)/hg4_graph.h | $(BUILD_DIR)
	$(CC) $(V2_CFLAGS) -c $< -o $@

$(BUILD_DIR)/v2_arch_qwen4.o: $(V2_DIR)/arch/qwen4.c $(V2_DIR)/hg4_graph.h | $(BUILD_DIR)
	$(CC) $(V2_CFLAGS) -c $< -o $@

$(BUILD_DIR)/v2_hg4_v2_api.o: $(V2_DIR)/hg4_v2_api.c $(V2_DIR)/hg4_graph.h | $(BUILD_DIR)
	$(CC) $(V2_CFLAGS) -c $< -o $@

$(BUILD_DIR)/libhg4_v2_cpu.so: $(V2_OBJS) | $(BUILD_DIR)
	$(CC) -shared -fopenmp $(V2_OBJS) -o $@ -lm

$(BUILD_DIR)/hg4-server-cpu: $(V2_DIR)/hg4_server.c $(BUILD_DIR)/libhg4_v2_cpu.so | $(BUILD_DIR)
	$(CC) -std=c11 -O3 -Wall -Wextra -Werror -I$(V2_DIR) $< -L$(BUILD_DIR) -lhg4_v2_cpu -Wl,-rpath,'$$ORIGIN' -o $@ -lpthread -lm

v2: $(BUILD_DIR)/libhg4_v2_cpu.so $(BUILD_DIR)/hg4-server-cpu

$(BUILD_DIR)/v2_hg4_backend_cuda.o: $(V2_DIR)/hg4_backend_cuda.cu $(V2_DIR)/hg4_backend.h | $(BUILD_DIR)
	$(NVCC) -O3 -Xcompiler -fPIC $(CUDA_ARCH) -I$(V2_DIR) -c $< -o $@

$(BUILD_DIR)/libhg4_v2.so: $(V2_OBJS) $(BUILD_DIR)/v2_hg4_backend_cuda.o | $(BUILD_DIR)
	g++ -shared -fopenmp $(V2_OBJS) $(BUILD_DIR)/v2_hg4_backend_cuda.o -o $@ -L/usr/local/cuda/lib64 -lcudart -lm

$(BUILD_DIR)/hg4-server: $(V2_DIR)/hg4_server.c $(BUILD_DIR)/libhg4_v2.so | $(BUILD_DIR)
	$(CC) -std=c11 -O3 -Wall -Wextra -Werror -I$(V2_DIR) $< -L$(BUILD_DIR) -lhg4_v2 -Wl,-rpath,'$$ORIGIN' -o $@ -lpthread -lm

$(BUILD_DIR)/gate_n1_runner: bench/gate_n1_runner.c $(BUILD_DIR)/libhg4_v2.so | $(BUILD_DIR)
	$(CC) -std=c11 -O3 -I$(V2_DIR) $< -L$(BUILD_DIR) -lhg4_v2 -Wl,-rpath,'$$ORIGIN' -o $@ -lm

$(BUILD_DIR)/bench_club_dense: bench/bench_club_dense.c $(BUILD_DIR)/libhg4_v2.so | $(BUILD_DIR)
	$(CC) -std=c11 -O3 -I$(V2_DIR) $< -L$(BUILD_DIR) -lhg4_v2 -Wl,-rpath,'$$ORIGIN' -o $@ -lm

v2-cuda: $(BUILD_DIR)/libhg4_v2.so $(BUILD_DIR)/hg4-server $(BUILD_DIR)/gate_n1_runner $(BUILD_DIR)/bench_club_dense

test-v2: | $(BUILD_DIR)
	PYTHONPATH=python $(PYTHON) -m hg4.pack_hg4f --tiny-e2e --dst $(BUILD_DIR)/full_tiny.hg4
	PYTHONPATH=python $(PYTHON) -m hg4.pack_hg4f --tiny-qwen4 --dst $(BUILD_DIR)/tiny_qwen4.hg4
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -I$(V2_DIR) tests/v2/test_format.c $(V2_DIR)/hg4_format.c -o $(BUILD_DIR)/test_format -lm
	$(CC) -std=c11 -O2 -fopenmp -Wall -Wextra -Werror -I$(V2_DIR) tests/v2/test_backend.c $(V2_DIR)/hg4_backend_cpu.c -o $(BUILD_DIR)/test_backend -lm
	$(CC) -std=c11 -O2 -fopenmp -Wall -Wextra -Werror -I$(V2_DIR) tests/v2/test_pool_and_graph.c $(V2_DIR)/hg4_pool.c $(V2_DIR)/hg4_graph.c $(V2_DIR)/arch/llama.c -o $(BUILD_DIR)/test_pool_and_graph -lm
	$(CC) -std=c11 -g -O1 -fsanitize=address -fopenmp -Wall -Wextra -Werror -I$(V2_DIR) tests/v2/test_v2_e2e.c $(V2_SRCS) -o $(BUILD_DIR)/test_v2_e2e_asan -lm
	$(CC) -std=c11 -g -O1 -fsanitize=address -fopenmp -Wall -Wextra -Werror -I$(V2_DIR) tests/v2/test_v2_qwen4.c $(V2_SRCS) -o $(BUILD_DIR)/test_v2_qwen4_asan -lm
	./$(BUILD_DIR)/test_format
	./$(BUILD_DIR)/test_backend
	./$(BUILD_DIR)/test_pool_and_graph
	./$(BUILD_DIR)/test_v2_e2e_asan
	./$(BUILD_DIR)/test_v2_qwen4_asan

test: cpu test-v2
	pytest tests/test_hg4_cli.py tests/test_memory_addon.py -v

clean:
	rm -f $(BUILD_DIR)/*.so $(BUILD_DIR)/*.o $(BUILD_DIR)/test_* $(BUILD_DIR)/gate_n1_runner $(BUILD_DIR)/bench_club_dense $(BUILD_DIR)/*.hg4
