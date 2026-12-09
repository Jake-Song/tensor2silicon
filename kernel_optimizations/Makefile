.PHONY: all build run regs sass clean cutlass run-cutlass check-cutlass-dir

NVCC ?= nvcc
# 기본: Turing(sm_75), Ampere(sm_80), Hopper(sm_90)용 SASS를 함께 만든다.
# 장치에 없는 기능(cp.async, TMA)을 쓰는 데모는 실행 시 compute capability를 확인해 건너뛴다.
# 빌드를 빠르게 하려면: make GENCODE="-arch=native"
GENCODE ?= -gencode arch=compute_75,code=sm_75 \
           -gencode arch=compute_80,code=sm_80 \
           -gencode arch=compute_90,code=[sm_90,compute_90]
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo
BUILD_DIR := build
BIN := $(BUILD_DIR)/kernel_opts
HDRS := common.cuh gemm_harness.cuh $(wildcard kernels/*.cuh)

all: build

build: $(BIN)

$(BIN): main.cu $(HDRS)
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(GENCODE) -o $@ main.cu

run: build
	./$(BIN) all

# 커널별 레지스터·SMEM·spill (예: make regs GENCODE="-arch=sm_80")
regs:
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(GENCODE) -Xptxas -v -c main.cu -o $(BUILD_DIR)/main.o 2>&1 \
		| c++filt | grep -E "Compiling entry|registers|spill"

# 사용법: make sass KERNEL=hgemm_tma_ws SM=90
KERNEL ?= hgemm_mma
SM ?= 75
sass: build
	cuobjdump -sass -arch sm_$(SM) $(BIN) | c++filt > $(BUILD_DIR)/sm_$(SM).sass
	@grep -n "Function : .*$(KERNEL)" $(BUILD_DIR)/sm_$(SM).sass | head

# ---------------------------------------------------------------------------
# CUTLASS 예제 (선택). CUTLASS_DIR은 CUTLASS 체크아웃 경로 (include/cutlass/cutlass.h 포함).
# 확인한 버전: CUTLASS 4.0.0 헤더 (nvcc 12.0). ../tensor_core_gemm과 같은 기본 경로를 쓴다.
# 예: export CUTLASS_DIR=$$HOME/cutlass 또는 make cutlass CUTLASS_DIR=/path/to/cutlass
# ---------------------------------------------------------------------------
CUTLASS_DIR ?= /tmp/tc-cutlass
CUTLASS_FLAGS := -I$(CUTLASS_DIR)/include -I$(CUTLASS_DIR)/tools/util/include \
                 --expt-relaxed-constexpr
CUTLASS_BIN := $(BUILD_DIR)/cutlass_device_gemm $(BUILD_DIR)/cute_gemm $(BUILD_DIR)/hopper_tma_ws
CUTLASS_HDRS := common.cuh gemm_harness.cuh

cutlass: $(CUTLASS_BIN)

check-cutlass-dir:
	@test -f "$(CUTLASS_DIR)/include/cutlass/cutlass.h" || \
		(echo "CUTLASS_DIR=$(CUTLASS_DIR) 에 CUTLASS가 없습니다. make cutlass CUTLASS_DIR=/path/to/cutlass"; exit 1)

$(BUILD_DIR)/cutlass_device_gemm: cutlass/01_device_gemm.cu $(CUTLASS_HDRS) | check-cutlass-dir
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(CUTLASS_FLAGS) \
		-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -o $@ $<

$(BUILD_DIR)/cute_gemm: cutlass/02_cute_gemm.cu $(CUTLASS_HDRS) | check-cutlass-dir
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(CUTLASS_FLAGS) \
		-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -o $@ $<

# Hopper 전용 (wgmma/TMA): sm_90a로만 빌드한다.
$(BUILD_DIR)/hopper_tma_ws: cutlass/03_hopper_tma_ws.cu $(CUTLASS_HDRS) | check-cutlass-dir
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(CUTLASS_FLAGS) -gencode arch=compute_90a,code=sm_90a -o $@ $<

run-cutlass: cutlass
	./$(BUILD_DIR)/cutlass_device_gemm
	./$(BUILD_DIR)/cute_gemm
	./$(BUILD_DIR)/hopper_tma_ws

clean:
	rm -rf $(BUILD_DIR)
