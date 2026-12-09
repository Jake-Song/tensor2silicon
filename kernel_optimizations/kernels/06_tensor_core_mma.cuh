#pragma once
// 06. Tensor Core MMA
//
// CUDA core(SIMT)는 스레드마다 스칼라 FMA 하나를 실행한다. Tensor Core의 mma.sync는 warp 32개
// 스레드가 함께 16x8x16 행렬 곱 (FMA 2048개)을 명령 하나로 실행한다.
// 각 스레드는 A·B·C의 일부를 레지스터(fragment)로 들고 있으며 배치는 PTX가 정한다 (common.cuh 참고).
//
// 이 커널은 03과 같은 구조(SMEM 블록 타일 + 레지스터 누적)를 유지하고, 안쪽 계산만 바꾼다.
//   - SMEM -> 레지스터: ldmatrix.x4 한 번에 8x8 행렬 4개를 fragment 배치로 읽는다.
//   - 계산: warp 타일 64x32를 m16n8k16 mma 16개로 덮는다.
// 아직 global 복사와 계산이 겹치지 않는다 (load → sync → compute → sync). 07에서 겹친다.
//
// 비교 기준은 같은 FP16 입력을 float로 바꿔 CUDA core FMA로 계산하는 register-tiled 커널이다.

#include "05_occupancy.cuh"
#include "tc_common.cuh"

namespace tensor_core {

// ---- 기준: CUDA core FMA, 8x8 register tile (03과 같은 구조, FP16 입력) ----
__global__ void __launch_bounds__(256)
    hgemm_simt(int M, int N, int K, const half *A, const half *B, float *C) {
  constexpr int BM = 128, BN = 128, BK = 16, TM = 8, TN = 8;
  __shared__ __align__(16) float As[BK][BM];  // 둘 다 [k][m or n]로 전치 저장
  __shared__ __align__(16) float Bs[BK][BN];
  const int tid = threadIdx.x, tr = tid / 16, tc = tid % 16;
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  float acc[TM][TN] = {};

  for (int k0 = 0; k0 < K; k0 += BK) {
    const int row = tid / 2, c = tid % 2;  // 128행 x 16 half = 256개의 16B 조각
    const uint4 va = *reinterpret_cast<const uint4 *>(A + size_t(bm + row) * K + k0 + c * 8);
    const uint4 vb = *reinterpret_cast<const uint4 *>(B + size_t(bn + row) * K + k0 + c * 8);
    const half *ha = reinterpret_cast<const half *>(&va);
    const half *hb = reinterpret_cast<const half *>(&vb);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      As[c * 8 + i][row] = __half2float(ha[i]);
      Bs[c * 8 + i][row] = __half2float(hb[i]);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; ++k) {
      float a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < TM; i += 4)
        *reinterpret_cast<float4 *>(&a[i]) = *reinterpret_cast<const float4 *>(&As[k][tr * TM + i]);
#pragma unroll
      for (int j = 0; j < TN; j += 4)
        *reinterpret_cast<float4 *>(&b[j]) = *reinterpret_cast<const float4 *>(&Bs[k][tc * TN + j]);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; j += 4)
      *reinterpret_cast<float4 *>(&C[size_t(bm + tr * TM + i) * N + bn + tc * TN + j]) =
          make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
}

// ---- Tensor Core: ldmatrix + mma.sync, SMEM 버퍼 1개 ----
__global__ void __launch_bounds__(tc::THREADS)
    hgemm_mma(int M, int N, int K, const half *A, const half *B, float *C) {
  using namespace tc;
  __shared__ __align__(16) half sA[TILE_ELEMS];
  __shared__ __align__(16) half sB[TILE_ELEMS];
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int warp_m = warp / 4, warp_n = warp % 4;
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  const half *gA = A + size_t(bm) * K, *gB = B + size_t(bn) * K;

  Acc acc;
  zero_acc(acc);
  for (int k0 = 0; k0 < K; k0 += BK) {
    uint4 ra[CHUNKS / THREADS], rb[CHUNKS / THREADS];
    load_tile_regs<THREADS>(ra, gA + k0, K, tid);
    load_tile_regs<THREADS>(rb, gB + k0, K, tid);
    store_tile_smem<THREADS>(sA, ra, tid);  // global load가 끝날 때까지 여기서 멈춘다
    store_tile_smem<THREADS>(sB, rb, tid);
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) warp_mma_k16(acc, sA, sB, warp_m, warp_n, kk, lane);
    __syncthreads();
  }
  store_acc(acc, C, N, bm + warp_m * WM, bn + warp_n * WN, lane);
}

inline void launch_simt(const harness::HgemmProblem &p) {
  hgemm_simt<<<dim3(p.N / 128, p.M / 128), 256>>>(p.M, p.N, p.K, p.dA, p.dB, p.dC);
}
inline void launch_mma(const harness::HgemmProblem &p) {
  hgemm_mma<<<dim3(p.N / tc::BN, p.M / tc::BM), tc::THREADS>>>(p.M, p.N, p.K, p.dA, p.dB, p.dC);
}

inline harness::HgemmProblem &hgemm_problem(const Options &opt, int def = 4096) {
  // 여러 데모가 같은 크기를 쓰면 입력과 기준 결과를 다시 만들지 않는다.
  static harness::HgemmProblem *cached = nullptr;
  const int M = opt.pick(opt.M, def), N = opt.pick(opt.N, def), K = opt.pick(opt.K, def);
  if (!cached || cached->M != M || cached->N != N || cached->K != K) {
    delete cached;
    cached = new harness::HgemmProblem(M, N, K);
  }
  return *cached;
}

// Tensor Core 데모가 쓰는 크기가 타일의 배수인지 먼저 확인한다 (기준 결과를 만들기 전에).
inline bool tc_shape_ok(const Options &opt, int def = 4096) {
  return harness::divisible(opt.pick(opt.M, def), opt.pick(opt.N, def), opt.pick(opt.K, def),
                            tc::BM, tc::BN, tc::BK);
}

inline void demo(const Options &opt) {
  printf("\n[06] Tensor Core MMA (ldmatrix + mma.sync m16n8k16, FP16 in / FP32 acc)\n");
  if (!require_cc(75, "mma.sync f16")) return;
  if (!tc_shape_ok(opt)) return;
  auto &p = hgemm_problem(opt);
  printf("  HGEMM C = A·B^T  M=%d N=%d K=%d\n", p.M, p.N, p.K);
  print_kernel_resources("CUDA core FMA 8x8 tile", hgemm_simt, 256);
  print_kernel_resources("Tensor Core mma.sync", hgemm_mma, tc::THREADS);
  harness::print_header();
  p.run("CUDA core FMA (FP16->FP32)", [&] { launch_simt(p); });
  p.run("Tensor Core mma.sync", [&] { launch_mma(p); });
}

}  // namespace tensor_core
