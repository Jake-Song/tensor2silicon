#pragma once
// 11. TMA (Tensor Memory Accelerator, Hopper sm_90+)
//
// cp.async(08)는 스레드마다 16바이트씩 주소를 계산해 복사를 발행한다. 128x64 타일이면 1024개 명령이다.
// TMA는 SM에 붙은 복사 엔진이다. 호스트에서 텐서의 모양·stride·타일(box) 크기·swizzle을
// 묘사한 tensor map(CUtensorMap, 128B)을 만들어 두면, 스레드 하나가 명령 하나로
// "좌표 (k0, m0)의 box를 SMEM 이 주소로" 복사를 요청한다. 주소 계산과 경계 처리는 TMA가 한다.
//
// 완료 신호는 SMEM에 있는 mbarrier로 받는다.
//   producer: mbarrier.arrive.expect_tx(full[s], 바이트 수) 후 TMA 발행
//             → TMA가 데이터를 쓰면서 바이트 수를 차감하고, 0이 되면 해당 phase가 완료된다.
//   consumer: mbarrier.try_wait.parity(full[s], phase)로 기다린다.
// mbarrier는 phase(0,1,0,1,...)를 가지므로 같은 barrier를 stage를 돌 때마다 재사용한다.
//
// 이 커널은 09와 같은 warp specialization 구조다. producer는 warp 1개, 그중 lane 0만 일한다.
// consumer 8개 warp가 stage를 다 읽으면 lane 0이 empty[s]에 arrive한다.
//
// SMEM 배치: TMA SWIZZLE_128B. BK = 64 half = 128B 행에서 16B 조각 c는 (c ^ (row % 8)) 위치에 놓인다.
// ldmatrix 주소도 같은 XOR로 계산하면 8개 행을 읽을 때 bank 충돌이 없다 (padding 불필요).
// swizzle 패턴이 맞으려면 각 타일의 시작 주소가 1024B 정렬이어야 한다.
//
// 계산은 06~10과 같은 mma.sync를 쓴다. Hopper 최대 성능에는 wgmma(warpgroup MMA, SMEM 피연산자 직접
// 사용)가 필요하며, CUTLASS 예제(cutlass/03_hopper_tma_ws.cu)가 그 경로를 보여 준다.

#include <cuda.h>  // CUtensorMap

#include "10_persistent_kernel.cuh"

namespace tma {

constexpr int BM = 128, BN = 128, BK = 64, STAGES = 4;
constexpr int CONSUMERS = 256, THREADS = CONSUMERS + 32;  // consumer warp 8 + producer warp 1
constexpr int TILE_BYTES = BM * BK * 2;                   // 16 KB
constexpr int STAGE_BYTES = 2 * TILE_BYTES;               // A + B = 32 KB
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES + 1024;   // + 1024B 정렬 여유

// ---- mbarrier / TMA PTX 래퍼 (sm_90) ----
__device__ __forceinline__ void mbar_init(uint64_t *bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint64_t *bar) {
  asm volatile("{\n .reg .b64 state;\n mbarrier.arrive.shared.b64 state, [%0];\n}\n" ::"r"(
                   smem_u32(bar))
               : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t *bar, int bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)),
               "r"(bytes)
               : "memory");
#endif
}
__device__ __forceinline__ void mbar_wait(uint64_t *bar, int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t done = 0;
  while (!done) {
    asm volatile(
        "{\n .reg .pred p;\n"
        " mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        " selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(smem_u32(bar)), "r"(parity)
        : "memory");
  }
#endif
}
// 2D box 복사: 좌표 (c0 = 안쪽 차원 = k, c1 = 행)
__device__ __forceinline__ void tma_load_2d(void *dst, const CUtensorMap *map, int c0, int c1,
                                            uint64_t *bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3}], [%4];\n" ::"r"(smem_u32(dst)),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(smem_u32(bar))
      : "memory");
#endif
}

// SWIZZLE_128B 타일에서 (row, 16B 조각 chunk)의 바이트 오프셋
__device__ __forceinline__ uint32_t swz(int row, int chunk) {
  return row * 128 + ((chunk ^ (row & 7)) << 4);
}

__global__ void __launch_bounds__(THREADS)
    hgemm_tma_ws(int M, int N, int K, const __grid_constant__ CUtensorMap tmA,
                 const __grid_constant__ CUtensorMap tmB, float *C) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  extern __shared__ uint8_t smem_raw[];
  __shared__ __align__(8) uint64_t full[STAGES], empty[STAGES];
  // SWIZZLE_128B는 1024B 정렬이 필요하다.
  const uint32_t raw = smem_u32(smem_raw);
  uint8_t *smem = smem_raw + (((raw + 1023) & ~1023u) - raw);

  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  const int KT = K / BK;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&full[s], 1);              // producer의 arrive.expect_tx 1번 + TMA 바이트
      mbar_init(&empty[s], CONSUMERS / 32);  // consumer warp마다 1번
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (warp == CONSUMERS / 32) {
    // ---------------- producer warp ----------------
    if (lane == 0) {
      for (int kt = 0; kt < KT; ++kt) {
        const int s = kt % STAGES;
        if (kt >= STAGES) mbar_wait(&empty[s], ((kt / STAGES) - 1) & 1);
        uint8_t *st = smem + s * STAGE_BYTES;
        mbar_arrive_expect_tx(&full[s], STAGE_BYTES);
        tma_load_2d(st, &tmA, kt * BK, bm, &full[s]);
        tma_load_2d(st + TILE_BYTES, &tmB, kt * BK, bn, &full[s]);
      }
    }
    return;
  }

  // ---------------- consumer warps ----------------
  const int warp_m = warp / 4, warp_n = warp % 4;  // warp 타일 64 x 32 (tc와 같음)
  tc::Acc acc;
  tc::zero_acc(acc);
  for (int kt = 0; kt < KT; ++kt) {
    const int s = kt % STAGES;
    mbar_wait(&full[s], (kt / STAGES) & 1);
    const uint8_t *sA = smem + s * STAGE_BYTES;
    const uint8_t *sB = sA + TILE_BYTES;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t a[tc::MI][4], b[tc::NI][2];
#pragma unroll
      for (int i = 0; i < tc::MI; ++i) {
        const int row = warp_m * tc::WM + i * 16 + (lane % 16);
        ldmatrix_x4(a[i], sA + swz(row, kk / 8 + lane / 16));
      }
#pragma unroll
      for (int jp = 0; jp < tc::NI / 2; ++jp) {
        const int n = warp_n * tc::WN + jp * 16 + (lane / 16) * 8 + (lane % 8);
        uint32_t r[4];
        ldmatrix_x4(r, sB + swz(n, kk / 8 + (lane / 8) % 2));
        b[2 * jp][0] = r[0];
        b[2 * jp][1] = r[1];
        b[2 * jp + 1][0] = r[2];
        b[2 * jp + 1][1] = r[3];
      }
#pragma unroll
      for (int i = 0; i < tc::MI; ++i)
#pragma unroll
        for (int j = 0; j < tc::NI; ++j) mma_16816(acc[i][j], a[i], b[j]);
    }
    __syncwarp();  // warp의 모든 lane이 stage s 읽기를 마친 뒤
    if (lane == 0) mbar_arrive(&empty[s]);
  }
  tc::store_acc(acc, C, N, bm + warp_m * tc::WM, bn + warp_n * tc::WN, lane);
#else
  __trap();
#endif
}

// cuTensorMapEncodeTiled는 driver API다. libcuda를 직접 링크하지 않도록 runtime에서 주소를 얻는다.
using EncodeTiledFn = decltype(&cuTensorMapEncodeTiled);
inline EncodeTiledFn get_encode_fn() {
  void *fn = nullptr;
  cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
  CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000,
                                              cudaEnableDefault, &q));
#else
  CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q));
#endif
  if (q != cudaDriverEntryPointSuccess || !fn) {
    fprintf(stderr, "cuTensorMapEncodeTiled 를 찾을 수 없습니다\n");
    exit(1);
  }
  return reinterpret_cast<EncodeTiledFn>(fn);
}

// row-major [rows, cols] FP16 행렬에서 [box_rows, box_cols] 타일을 읽는 tensor map
inline CUtensorMap make_tensor_map(const half *ptr, int rows, int cols, int box_rows,
                                   int box_cols) {
  static EncodeTiledFn encode = get_encode_fn();
  CUtensorMap map;
  const cuuint64_t dims[2] = {cuuint64_t(cols), cuuint64_t(rows)};  // 안쪽 차원부터
  const cuuint64_t strides[1] = {cuuint64_t(cols) * sizeof(half)};  // 바깥 차원 stride (바이트)
  const cuuint32_t box[2] = {cuuint32_t(box_cols), cuuint32_t(box_rows)};
  const cuuint32_t elem_strides[2] = {1, 1};
  const CUresult r = encode(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<half *>(ptr),
                            dims, strides, box, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "cuTensorMapEncodeTiled 실패: %d\n", int(r));
    exit(1);
  }
  return map;
}

inline void demo(const Options &opt) {
  printf("\n[11] TMA (cp.async.bulk.tensor + mbarrier, producer warp 1개 + consumer warp 8개)\n");
  if (!require_cc(90, "TMA")) return;
  const int M = opt.pick(opt.M, 4096), N = opt.pick(opt.N, 4096), K = opt.pick(opt.K, 4096);
  if (!harness::divisible(M, N, K, BM, BN, BK)) return;
  auto &p = tensor_core::hgemm_problem(opt);
  printf("  HGEMM C = A·B^T  M=%d N=%d K=%d, BK=%d, %d stages, SWIZZLE_128B\n", M, N, K, BK, STAGES);
  const CUtensorMap tmA = make_tensor_map(p.dA, M, K, BM, BK);
  const CUtensorMap tmB = make_tensor_map(p.dB, N, K, BN, BK);
  CUDA_CHECK(cudaFuncSetAttribute(hgemm_tma_ws, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  SMEM_BYTES));
  print_kernel_resources("TMA warp-specialized", hgemm_tma_ws, THREADS, SMEM_BYTES);
  harness::print_header();
  async_copy::prepare<4>();
  p.run("cp.async 4-stage (08)", [&] { async_copy::launch<4>(p); });
  p.run("TMA + mbarrier, 4-stage", [&] {
    hgemm_tma_ws<<<dim3(N / BN, M / BM), THREADS, SMEM_BYTES>>>(M, N, K, tmA, tmB, p.dC);
  });
}

}  // namespace tma
