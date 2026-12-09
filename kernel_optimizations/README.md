# GPU 커널 최적화 기법별 구현

GPU 커널 최적화 기법 11가지를 하나씩 커널로 구현하고, 기법을 적용하기 **전과 후**를 같은 입력으로 실행해 정확도와 시간을 비교합니다.
CUTLASS와 CuTe가 같은 기법을 어떻게 표현하는지 보여 주는 예제 3개도 함께 있습니다.

- 01~05: FP32 SGEMM(`C = A·B`)과 마이크로벤치마크로 기본 원리를 설명합니다.
- 06~11: FP16 입력·FP32 누적 HGEMM(`C = A·Bᵀ`, B는 `nn.Linear` weight처럼 `[N, K]`)을 단계별로 고칩니다.

번호는 앞 단계가 다음 단계의 기준(baseline)이 되도록 정한 학습 순서입니다.

## 기법과 파일

| # | 기법 | 파일 | 기준 → 적용 | 필요 GPU |
|---|---|---|---|---|
| 01 | Memory Coalescing | [01_memory_coalescing](kernels/01_memory_coalescing.cuh) | stride 읽기 대역폭 / `threadIdx.x`를 행→열에 배치 | 모두 |
| 02 | Shared Memory Tiling | [02_shared_memory_tiling](kernels/02_shared_memory_tiling.cuh) | naive → 16×16, 32×32 SMEM 타일 | 모두 |
| 03 | Register Optimization | [03_register_tiling](kernels/03_register_tiling.cuh) | SMEM 타일 → 4×4, 8×8 register tile, 전치 저장 + `float4` | 모두 |
| 04 | Instruction-level Parallelism | [04_instruction_level_parallelism](kernels/04_instruction_level_parallelism.cuh) | 독립 FMA 체인 1~8개 / 독립 load 1~8개 | 모두 |
| 05 | SM Occupancy Optimization | [05_occupancy](kernels/05_occupancy.cuh) | SMEM·블록 크기·`__launch_bounds__`에 따른 occupancy와 성능 | 모두 |
| 06 | Tensor Core MMA | [06_tensor_core_mma](kernels/06_tensor_core_mma.cuh) | CUDA core FMA → `ldmatrix` + `mma.sync` | sm_75+ |
| 07 | Double Buffering | [07_double_buffering](kernels/07_double_buffering.cuh) | SMEM 1개 → 2개, 레지스터 경유 prefetch, barrier 1개 | sm_75+ |
| 08 | Asynchronous Memory Copy | [08_async_copy](kernels/08_async_copy.cuh) | 07 → `cp.async` 2·3·4-stage | **sm_80+** |
| 09 | Warp Specialization | [09_warp_specialization](kernels/09_warp_specialization.cuh) | producer warp 4개 + consumer warp 8개, named barrier(`bar.sync`/`bar.arrive`) | sm_75+ |
| 10 | Persistent Kernel | [10_persistent_kernel](kernels/10_persistent_kernel.cuh) | 타일당 블록 1개 → SM 수만큼의 블록, 타일 경계 너머 prefetch | sm_75+ |
| 11 | TMA | [11_tma](kernels/11_tma.cuh) | `cp.async.bulk.tensor` + `mbarrier`, SWIZZLE_128B, producer warp 1개 | **sm_90+** |

Tensor Core 커널(06~10)이 공유하는 부품(타일 복사, `ldmatrix` + `mma` warp 타일, epilogue)은 [tc_common.cuh](kernels/tc_common.cuh)에,
PTX 래퍼(`ldmatrix`, `mma.sync`, `cp.async`, named barrier)는 [common.cuh](common.cuh)에 있습니다.
기준 결과·검사·시간 측정은 [gemm_harness.cuh](gemm_harness.cuh)가 맡습니다.

### CUTLASS / CuTe 예제

| 파일 | 내용 | 대응하는 기법 |
|---|---|---|
| [cutlass/01_device_gemm.cu](cutlass/01_device_gemm.cu) | CUTLASS 2.x `device::Gemm`: Sm75 2-stage, threadblock swizzle, Sm80 `cp.async` 3·4-stage | 템플릿 인자 하나하나가 02·03·06·07·08에 대응 |
| [cutlass/02_cute_gemm.cu](cutlass/02_cute_gemm.cu) | CuTe로 직접 쓴 커널: `TiledCopy`, `TiledMMA`, Swizzle layout, LDSM, k 파이프라인 | 01·06·07·08을 Layout으로 표현 |
| [cutlass/03_hopper_tma_ws.cu](cutlass/03_hopper_tma_ws.cu) | CUTLASS 3.x `CollectiveBuilder`: TMA + wgmma + warp-specialized Cooperative/Pingpong + persistent + cluster multicast | 09·10·11과 Hopper 전용 기능 |

## 빌드와 실행

CUDA 12.0 이상의 `nvcc`가 필요합니다. 기본 빌드는 sm_75, sm_80, sm_90용 코드를 함께 만듭니다.
GPU가 지원하지 않는 기능(08의 `cp.async`, 11의 TMA)을 쓰는 데모는 실행할 때 compute capability를 확인해 건너뜁니다.

```bash
cd kernel_optimizations
make                                   # build/kernel_opts
./build/kernel_opts list               # 데모 목록
./build/kernel_opts all                # 01~11 전부
./build/kernel_opts 06 07 09           # 번호나 이름으로 선택
./build/kernel_opts persistent --m 4096 --n 4096 --k 256
./build/kernel_opts 03 --size 2048     # M=N=K=2048
make regs                              # 커널별 레지스터·SMEM·spill
make sass KERNEL=hgemm_tma_ws SM=90    # SASS 확인 (UTMALDG, SYNCS, HMMA ...)
```

CUTLASS 예제는 CUTLASS 헤더가 필요합니다. 기본 경로는 `../tensor_core_gemm`과 같은 `/tmp/tc-cutlass`입니다.

```bash
make cutlass CUTLASS_DIR=/path/to/cutlass       # 또는 export CUTLASS_DIR=...
./build/cutlass_device_gemm [M N K]
./build/cute_gemm [M N K]
./build/hopper_tma_ws [M N K]                   # H100/H200(sm_90a)에서만 실행
```

모든 커널은 M·N·K가 타일 크기의 배수라고 가정하며, 그렇지 않으면 실행 전에 건너뜁니다.

## 측정 결과

모든 결과는 기준 커널 대비 정확도 검사(`check` 열)를 통과했습니다. 아래 수치는 GPU마다 경향이 다르므로, 기법의 효과는 하드웨어와 구현 방식에 따라 달라집니다.

### RTX 2080 SUPER (sm_75)

2026-12-09 측정, nvcc 12.0, 드라이버 610.57, WSL2.
이 GPU는 화면 출력도 맡고 있고 연속 실행하면 클럭이 내려갑니다. `all`로 한 번에 돌리면 뒤쪽 데모의 절대값이 20~40% 낮게 나옵니다.
그래서 아래 표는 데모를 몇 개씩 나눠 실행한 값이며, **같은 표 안의 비교만** 의미가 있습니다.
FP16 Tensor Core(FP32 누적) 피크는 약 45 TFLOPS, FP32 SIMT 피크는 약 11 TFLOPS, 메모리 대역폭은 496 GB/s입니다.

**01 Coalescing**: stride 1 → 32에서 유효 대역폭이 420 → 50 GB/s로 떨어집니다. naive SGEMM 2048³은 스레드 배치만 바꿔도 222.9 ms → 18.2 ms(12배)가 됩니다.

**02~03 SGEMM**

| 커널 | 2048³ TFLOPS | 4096³ TFLOPS |
|---|---|---|
| naive coalesced (01) | 0.94 | |
| SMEM tile 32×32 (02) | 1.34 | 1.35 |
| register tile 4×4 (03) | | 4.49 |
| register tile 8×8 (03) | | 6.07 |

**04 ILP** (SM당 warp 1개): FMA 체인이 1개이면 warp당 4.85 cycle/FMA(지연 시간에 묶임)이고, 2개 이상이면 2.5 cycle입니다. Turing은 SM 파티션당 FP32 lane이 16개라 warp FMA 하나에 2 cycle이 걸립니다.
SM당 블록 1개로 배열을 합할 때 ILP 1·2·4·8에서 89·155·267·430 GB/s입니다. ILP=1에서 블록을 8개 띄우면(TLP) 368 GB/s입니다.

**05 Occupancy**: 스트리밍 커널은 occupancy 25·50·75·100%에서 175·326·429·433 GB/s로, 75%에서 포화됩니다.
8×8 register-tiled SGEMM에 `__launch_bounds__(256, 3)`을 주면 레지스터가 127 → 80개로 줄고 occupancy는 50 → 75%로 오릅니다.
하지만 spill이 생겨 6.08 → 1.70 TFLOPS로 느려집니다.

**06~10 HGEMM 4096³**

| 커널 | ms | TFLOPS |
|---|---|---|
| CUDA core FMA, FP16→FP32 (06 기준) | 21.87 | 6.28 |
| Tensor Core `mma.sync`, SMEM 1개 (06) | 6.40 | 21.48 |
| double buffering (07) | 5.78 | 23.76 |
| warp specialization 2-stage (09) | 4.53 | 30.36 |
| warp specialization 3-stage (09) | 4.50 | 30.54 |
| CuTe sm75 (`cutlass/02`) | 4.87 | 28.21 |
| CUTLASS `device::Gemm` Sm75 + swizzle (`cutlass/01`) | 3.66 | 37.58 |

**10 Persistent** (같은 double buffering 커널과 비교)

| M=N=4096 | 타일당 블록 1개 | persistent (grid 48) |
|---|---|---|
| K=128 | 15.16 TFLOPS | 18.42 TFLOPS (+22%) |
| K=512 | 21.20 | 23.96 (+13%) |
| K=4096 | 24.03 | 25.61 (+7%) |

이 GPU에서는 K가 작을수록 효과가 컸습니다. 타일당 k 반복이 적으면 파이프라인을 채우고 비우는 비중이 커지기 때문입니다. 하지만 A100에서는 같은 커널이 오히려 느렸습니다(아래).

### A100-SXM4-40GB (sm_80, Colab)

2026-12-09 측정, CUDA 13.0, 드라이버 580.82.07, 커밋 `2f0acda`, CUTLASS v4.0.0. `./build/kernel_opts all`을 한 번에 실행한 결과입니다.
전체 로그: [results/a100-sxm4-40gb-2026-12-09.log](results/a100-sxm4-40gb-2026-12-09.log).
FP16 Tensor Core 피크는 312 TFLOPS, FP32 SIMT 피크는 19.5 TFLOPS입니다.

01~05는 RTX 2080 SUPER와 같은 경향입니다.
- **01 Coalescing**: naive SGEMM 2048³에서 59.1 ms → 4.8 ms(12배)
- **03 Register tiling**: SGEMM 4096³에서 SMEM tile 5.40 → reg tile 8×8 13.93 TFLOPS
- **04 ILP**: ILP 1·8에서 124·641 GB/s
- **05 Occupancy**: `MIN_BLOCKS=3`에서 spill이 생겨 13.92 → 8.72 TFLOPS로 느려짐

**06~09 HGEMM 4096³**

| 커널 | ms | TFLOPS |
|---|---|---|
| CUDA core FMA, FP16→FP32 (06 기준) | 8.50 | 16.17 |
| Tensor Core `mma.sync`, SMEM 1개 (06) | 1.14 | 120.14 |
| double buffering (07) | 0.96 | 143.61 |
| `cp.async` 2-stage (08) | 0.89 | 154.10 |
| `cp.async` 3-stage (08) | 0.86 | 159.63 |
| `cp.async` 4-stage (08) | 0.86 | 159.50 |
| warp specialization 3-stage (09) | 1.13 | 121.59 |
| CuTe sm80, `cp.async` 3-stage (`cutlass/02`) | 0.92 | 149.00 |
| CUTLASS `device::Gemm` Sm75 2-stage (`cutlass/01`) | 0.79 | 173.54 |
| CUTLASS `device::Gemm` Sm80 `cp.async` 3-stage (`cutlass/01`) | 0.53 | 259.51 |

**10 Persistent**

| M=N=4096 | 타일당 블록 1개 | persistent (grid 216) |
|---|---|---|
| K=128 | 72.44 TFLOPS | 67.65 TFLOPS (−7%) |
| K=512 | 121.14 | 90.88 (−25%) |
| K=4096 | 143.27 | 138.98 (−3%) |

### 두 GPU의 결과가 다른 기법

- **09 Warp specialization**: RTX 2080 SUPER에서는 07보다 28% 빨랐지만, A100에서는 07보다 15%, 08보다 24% 느립니다.
  - 이 구현의 producer warp는 레지스터를 거쳐 복사합니다. A100에서는 모든 warp가 `cp.async`로 복사하는 08이 더 낫습니다.
  - 블록이 384 스레드라서 A100에서는 SM당 블록 1개(occupancy 18%)만 올라갑니다. 07은 SM당 2개(25%)입니다.
  - producer가 `cp.async`나 TMA(11)를 쓰도록 바꾸는 것이 다음 단계입니다.
- **10 Persistent kernel**: RTX 2080 SUPER에서는 7~22% 빨랐지만, A100에서는 모든 K에서 느립니다. 원인은 아직 분석하지 않았습니다.
  - 후보 1: 정적 round-robin 순서 때문에 동시에 실행되는 블록들이 서로 다른 타일 행을 읽어 L2 재사용이 줄어드는 것
  - 후보 2: SM당 2개 블록이 같은 순서로 진행하는 것
  - 이 구현만으로는 persistent kernel 자체가 빠르다고 일반화할 수 없습니다.

### 아직 실행하지 못한 부분

- **11 TMA**는 sm_90용으로 컴파일하고 SASS에서 `UTMALDG.2D`, `SYNCS.*`(mbarrier), `HMMA.16816`을 확인했습니다. 실행은 하지 않았습니다.
- **`cutlass/03_hopper_tma_ws`**는 sm_90a로 컴파일하고 SASS에서 `HGMMA.64x128x16`, `UTMALDG.3D.MULTICAST`, `USETMAXREG`(setmaxnreg)를 확인했습니다. 실행은 하지 않았습니다.

H100에서 `./build/kernel_opts 11`과 `./build/hopper_tma_ws`를 실행하면 확인할 수 있습니다.

## 기법별 핵심

- **Coalescing**: warp의 32개 주소가 연속된 128B에 모이면 32B sector 4개로 끝납니다. GEMM에서는 `threadIdx.x`를 연속 메모리 방향(B와 C의 열)에 붙입니다.
- **SMEM tiling**: 블록이 함께 쓰는 A·B 조각을 SMEM에 한 번 올려 TILE번 재사용합니다. global 읽기가 1/TILE로 줄어듭니다.
- **Register tiling**: 스레드가 TM×TN 출력을 레지스터에 누적하면 SMEM 읽기 1회당 FMA가 TM·TN/(TM+TN)배로 늘어납니다. 레지스터 배열은 상수 인덱스로만 접근해야 spill이 생기지 않습니다.
- **ILP**: 서로 의존하지 않는 명령을 연달아 발행해, warp 전환(TLP) 없이도 지연 시간을 숨깁니다.
- **Occupancy**: 레지스터·SMEM·블록 수 중 가장 부족한 자원이 SM당 warp 수를 정합니다. 메모리 지연에 묶인 커널은 occupancy가 중요하고, 계산 집약 커널은 ILP와 재사용이 더 중요합니다.
- **Tensor Core**: `ldmatrix.x4`가 8×8 행렬 4개를 mma fragment 배치로 읽어 오고, `mma.sync.m16n8k16`이 warp 단위로 16×8×16을 계산합니다. sm_75에서는 같은 fragment를 `m16n8k8` 두 개로 나눠 실행합니다([common.cuh](common.cuh)).
- **Double buffering**: 다음 타일의 global load를 먼저 발행하고 현재 버퍼로 계산한 뒤 다른 버퍼에 저장합니다. 이렇게 하면 barrier가 반복당 1개로 줄어듭니다.
- **`cp.async`**: global → SMEM 복사가 레지스터를 거치지 않습니다. `commit_group`/`wait_group<S-2>`로 S-1개 타일을 미리 요청해 둡니다.
- **Warp specialization**: 복사 warp와 계산 warp를 나눠, 계산 warp의 명령 흐름에는 `ldmatrix`와 `mma`만 남깁니다. stage마다 FULL/EMPTY barrier 한 쌍을 두고 `bar.arrive`(기다리지 않음)와 `bar.sync`(기다림)로 신호합니다. 효과는 복사 방식에 달려 있습니다. 이 구현처럼 producer가 레지스터를 거쳐 복사하면 A100에서는 `cp.async`보다 느립니다.
- **Persistent kernel**: 상주 가능한 만큼만 블록을 띄워 블록이 타일을 순회하게 합니다. 이 구현은 (tile, k) 반복을 이어서, 타일 경계에서도 다음 타일의 첫 k 슬라이스를 미리 load합니다. 타일 순서와 스케줄에 따라 오히려 느려질 수 있습니다(A100 결과 참고).
- **TMA**: 호스트에서 만든 tensor map(`cuTensorMapEncodeTiled`)을 가지고 스레드 하나가 명령 하나로 2D box를 복사합니다. 완료는 `mbarrier`의 transaction count로 받습니다. SWIZZLE_128B 배치와 같은 XOR로 `ldmatrix` 주소를 계산하면 bank 충돌이 없습니다.

A100 TF32로 같은 과정을 더 깊게(swizzle, fragment double buffering, epilogue 최적화) 다룬 구현은 [../tensor_core_gemm](../tensor_core_gemm/README.md)에 있습니다.
