BUILD_DIR := ../build
TARGETS = \
	$(BUILD_DIR)/vadd.so \
	$(BUILD_DIR)/vadd_cuda.so \
	$(BUILD_DIR)/vadd_cuda_devptr.so \
	$(BUILD_DIR)/dense_attention.so \
	$(BUILD_DIR)/dense_attention_devptr.so \
	$(BUILD_DIR)/dense_attention_parallel_devptr.so \
	$(BUILD_DIR)/attention_phases.so \
	$(BUILD_DIR)/attention_phases_devptr.so \
	$(BUILD_DIR)/sparf_attention.so \
	$(BUILD_DIR)/sparf_attention_devptr.so \
	$(BUILD_DIR)/fdm_kv_aggregate.so \
	$(BUILD_DIR)/lz4.so \
	$(BUILD_DIR)/grep.so \
	$(BUILD_DIR)/sql.so \
	$(BUILD_DIR)/kswitch_proxy.so \
	$(BUILD_DIR)/kswitch_proxy_devptr.so \
	$(BUILD_DIR)/knn.so \
	$(BUILD_DIR)/vadd.bpf.o

all: $(BUILD_DIR) $(TARGETS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)
	chmod 777 $(BUILD_DIR)

CC = gcc
CXX = g++
AR = ar
CFLAGS = -Wall -Wextra -O2 -march=native -std=c11
CXXFLAGS = -Wall -Wextra -O2 -march=native -std=c++11

$(BUILD_DIR)/vadd.so: vadd.c
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $<

$(BUILD_DIR)/fdm_kv_aggregate.so: fdm_kv_aggregate.c fdm_kv_channel.h cemu_def.h ../../../hw/femu/fdm_kv_aggregate.h ../../../hw/femu/fdm_kv_buffer_abi.h ../../../hw/femu/fdm_kv_layout.h ../../../hw/femu/fdm_kv_layout.c ../../../hw/femu/fdm_kv_fragment.c ../../../hw/femu/fdm_kv_fragment.h ../../../hw/femu/fdm_kv_fragment_aggregate.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -shared -fPIC -o $@ fdm_kv_aggregate.c ../../../hw/femu/fdm_kv_layout.c ../../../hw/femu/fdm_kv_fragment.c

COPY_BENCH_LIBS := $(foreach threads,0 1 2 4,$(BUILD_DIR)/fdm_copy$(threads).so)
COPY_BENCH_SRC := fdm_kv_aggregate.c fdm_kv_channel.h fdm_kv_copy_bench.h cemu_def.h $(wildcard ../../../hw/femu/fdm_kv*.h) ../../../hw/femu/fdm_kv_layout.c ../../../hw/femu/fdm_kv_fragment.c
.PHONY: kv-refresh-probe
kv-refresh-probe: $(BUILD_DIR)/fdm_refresh_probe.so

$(BUILD_DIR)/fdm_refresh_probe.so: $(COPY_BENCH_SRC) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -shared -fPIC -DKV_REFRESH_PROBE -DKV_BENCH_THREADS=1 -D_POSIX_C_SOURCE=200809L -o $@ $(filter %.c,$^) $(shell pkg-config --cflags --libs gthread-2.0)
.PHONY: kv-copy-bench
kv-copy-bench: $(COPY_BENCH_LIBS)

$(COPY_BENCH_LIBS): $(BUILD_DIR)/fdm_copy%.so: $(COPY_BENCH_SRC) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -shared -fPIC $(if $(filter-out 0,$*),-DKV_BENCH_THREADS=$* -D_POSIX_C_SOURCE=200809L) -o $@ $(filter %.c,$^) $(if $(filter-out 0,$*),$(shell pkg-config --cflags --libs gthread-2.0))

$(BUILD_DIR)/freeze_clock_probe.so: freeze_clock_probe.c cemu_def.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $<

$(BUILD_DIR)/vadd_cuda.so: vadd_cuda.cu
	nvcc -shared -Xcompiler -fPIC -O2 -o $@ $<

$(BUILD_DIR)/vadd_cuda_devptr.so: vadd_cuda_devptr.cu
	nvcc -shared -Xcompiler -fPIC -O2 -o $@ $<

$(BUILD_DIR)/dense_attention.so: dense_attention.cc attention_abi.h cemu_def.h
	$(CXX) $(CXXFLAGS) -shared -fPIC -o $@ $<

$(BUILD_DIR)/dense_attention_devptr.so: dense_attention_devptr.cu attention_abi.h cemu_def.h
	nvcc -shared -Xcompiler -fPIC -O2 -o $@ $<

$(BUILD_DIR)/dense_attention_parallel_devptr.so: dense_attention_parallel_devptr.cu attention_abi.h cemu_def.h
	nvcc -shared -Xcompiler -fPIC -O2 -o $@ $<

$(BUILD_DIR)/attention_phases.so: attention_phases.cc attention_phases_abi.h attention_phases_common.h cemu_def.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared -fPIC -o $@ $<

$(BUILD_DIR)/attention_phases_devptr.so: attention_phases_devptr.cu attention_phases_abi.h attention_phases_common.h cemu_def.h | $(BUILD_DIR)
	nvcc -shared -Xcompiler -fPIC -O2 -o $@ $<

$(BUILD_DIR)/sparf_attention.so: sparf_attention.cc sparf_attention_abi.h ../../../include/hw/femu/sparf_attention_abi.h sparf_attention_common.h cemu_def.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared -fPIC -o $@ $<

$(BUILD_DIR)/sparf_attention_devptr.so: sparf_attention_devptr.cu sparf_attention_abi.h ../../../include/hw/femu/sparf_attention_abi.h sparf_attention_common.h cemu_def.h | $(BUILD_DIR)
	nvcc -shared -Xcompiler -fPIC -O2 -o $@ $<

$(BUILD_DIR)/lz4.so: lz4.cc
	$(CXX) $(CXXFLAGS) -shared -fPIC -llz4 -o $@ $< /usr/lib/x86_64-linux-gnu/liblz4.a

$(BUILD_DIR)/grep.so: grep.cc
	$(CXX) $(CXXFLAGS) -shared -fPIC -o $@ $<

$(BUILD_DIR)/sql.so: sql.cc
	$(CXX) $(CXXFLAGS) -shared -fPIC -o $@ $<

$(BUILD_DIR)/knn.so: knn.cc
	$(CXX) $(CXXFLAGS) -shared -fPIC -o $@ $<

$(BUILD_DIR)/kswitch_proxy.so: kswitch_proxy.cc
	$(CXX) $(CXXFLAGS) -shared -fPIC -o $@ $<

$(BUILD_DIR)/kswitch_proxy_devptr.so: kswitch_proxy_devptr.cu
	nvcc -shared -Xcompiler -fPIC -O2 -o $@ $<

$(BUILD_DIR)/vadd.bpf.o: vadd.bpf.c
	clang -target bpf -static -O2 -g -c -o $@ $<

clean:
	rm -rf $(TARGETS) $(COPY_BENCH_LIBS)
