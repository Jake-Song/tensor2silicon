#pragma once
// 07. Double Buffering
//
// 06은 "타일 복사 → 대기 → 계산 → 대기"를 반복하므로 복사 중에는 Tensor Core가 놀고,
// 계산 중에는 메모리가 논다. SMEM 버퍼를 2개 두고 역할을 번갈아 맡긴다.
//
//   prologue: 타일 0 → smem[0]
//   for kt:
//     타일 kt+1을 global에서 레지스터로 load 발행      (결과를 아직 쓰지 않으므로 기다리지 않는다)
//     smem[kt%2]로 mma 계산                         (그동안 위 load가 진행된다)
//     레지스터 → smem[(kt+1)%2] 저장
//     __syncthreads()                               (반복당 1번)
//
// smem[(kt+1)%2]는 직전 반복(kt-1)에서 읽던 버퍼다. 모든 스레드가 kt-1 끝의 barrier를 지났으므로
// 덮어써도 안전하다. 그래서 06의 barrier 2개가 1개로 줄어든다.
//
// sm_75에서도 동작하는 방식(레지스터 경유 prefetch)이다. 08은 같은 일을 cp.async로 하고
// stage 수를 늘린다. warp 안에서 다음 k16 fragment를 미리 ldmatrix하는 fragment double buffering도
// 같은 원리이며 ../tensor_core_gemm/kernels/07_frag_double_buffer.cuh 에 있다.

#include "06_tensor_core_mma.cuh"

namespace double_buffering {

__global__ void __launch_bounds__(tc::THREADS)
    hgemm_double_buffer(int M, int N, int K, const half *A, const half *B, float *C) {
  using namespace tc;
  __shared__ __align__(16) half smem[2][STAGE_ELEMS];  // [버퍼][A 타일 | B 타일]
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int warp_m = warp / 4, warp_n = warp % 4;
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  const half *gA = A + size_t(bm) * K, *gB = B + size_t(bn) * K;
  const int KT = K / BK;

  uint4 ra[CHUNKS / THREADS], rb[CHUNKS / THREADS];
  load_tile_regs<THREADS>(ra, gA, K, tid);
  load_tile_regs<THREADS>(rb, gB, K, tid);
  store_tile_smem<THREADS>(smem[0], ra, tid);
  store_tile_smem<THREADS>(smem[0] + TILE_ELEMS, rb, tid);
  __syncthreads();

  Acc acc;
  zero_acc(acc);
  for (int kt = 0; kt < KT; ++kt) {
    const int cur = kt % 2;
    const bool has_next = kt + 1 < KT;
    if (has_next) {  // 1) 다음 타일 load 발행
      load_tile_regs<THREADS>(ra, gA + (kt + 1) * BK, K, tid);
      load_tile_regs<THREADS>(rb, gB + (kt + 1) * BK, K, tid);
    }
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16)  // 2) 현재 버퍼로 계산
      warp_mma_k16(acc, smem[cur], smem[cur] + TILE_ELEMS, warp_m, warp_n, kk, lane);
    if (has_next) {  // 3) 다른 버퍼에 저장
      store_tile_smem<THREADS>(smem[cur ^ 1], ra, tid);
      store_tile_smem<THREADS>(smem[cur ^ 1] + TILE_ELEMS, rb, tid);
    }
    __syncthreads();
  }
  store_acc(acc, C, N, bm + warp_m * WM, bn + warp_n * WN, lane);
}

inline void launch(const harness::HgemmProblem &p) {
  hgemm_double_buffer<<<dim3(p.N / tc::BN, p.M / tc::BM), tc::THREADS>>>(p.M, p.N, p.K, p.dA,
                                                                         p.dB, p.dC);
}

inline void demo(const Options &opt) {
  printf("\n[07] Double Buffering (register-staged prefetch, 2 SMEM buffers)\n");
  if (!require_cc(75, "mma.sync f16")) return;
  if (!tensor_core::tc_shape_ok(opt)) return;
  auto &p = tensor_core::hgemm_problem(opt);
  printf("  HGEMM C = A·B^T  M=%d N=%d K=%d\n", p.M, p.N, p.K);
  print_kernel_resources("single buffer (06)", tensor_core::hgemm_mma, tc::THREADS);
  print_kernel_resources("double buffer", hgemm_double_buffer, tc::THREADS);
  harness::print_header();
  p.run("single buffer (06)", [&] { tensor_core::launch_mma(p); });
  p.run("double buffer", [&] { launch(p); });
}

}  // namespace double_buffering
