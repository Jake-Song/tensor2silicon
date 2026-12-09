#pragma once
// 08. Asynchronous Memory Copy (cp.async, Ampere sm_80+)
//
// 07은 global → 레지스터 → SMEM으로 복사하므로 데이터가 레지스터를 거치고,
// 레지스터에서 SMEM으로 저장하는 명령이 load 완료를 기다린다.
// cp.async는 global → SMEM을 레지스터 없이 직접 복사하고 명령을 내자마자 다음 명령으로 넘어간다.
// 완료는 그룹 단위로 확인한다.
//   cp.async ...            복사 발행
//   cp.async.commit_group   지금까지 발행한 복사를 그룹 하나로 묶는다
//   cp.async.wait_group N   가장 최근 N개 그룹을 제외한 모든 그룹이 끝날 때까지 기다린다
//
// 레지스터를 쓰지 않으므로 stage를 늘려 더 많은 타일을 미리 요청할 수 있다 (multistage pipeline).
//
//   prologue: 타일 0..S-2 복사 발행, 각각 commit
//   for kt:
//     wait_group<S-2>; __syncthreads()     타일 kt 도착 확인 + 모두 kt-1 계산을 끝냄
//     타일 kt+S-1 복사 발행 → stage (kt-1)%S   (방금 모두가 다 읽은 stage)
//     commit (빈 그룹이어도 commit해서 그룹 개수를 맞춘다)
//     stage kt%S로 계산
//
// STAGES=2는 cp.async 버전의 double buffering이다. sm_80 미만에서는 실행하지 않는다.

#include "07_double_buffering.cuh"

namespace async_copy {

template <int STAGES>
__global__ void __launch_bounds__(tc::THREADS)
    hgemm_cp_async(int M, int N, int K, const half *A, const half *B, float *C) {
  using namespace tc;
  extern __shared__ __align__(16) half smem[];  // STAGES x [A 타일 | B 타일]
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int warp_m = warp / 4, warp_n = warp % 4;
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  const half *gA = A + size_t(bm) * K, *gB = B + size_t(bn) * K;
  const int KT = K / BK;

  auto issue = [&](int kt) {
    half *s = smem + (kt % STAGES) * STAGE_ELEMS;
    cp_async_tile<THREADS>(s, gA + kt * BK, K, tid);
    cp_async_tile<THREADS>(s + TILE_ELEMS, gB + kt * BK, K, tid);
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) issue(s);
    cp_async_commit();
  }

  Acc acc;
  zero_acc(acc);
  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<STAGES - 2>();  // 타일 kt가 담긴 그룹까지 완료
    __syncthreads();              // 다른 스레드의 복사도 보이게 + stage (kt-1)%S 읽기 종료
    if (kt + STAGES - 1 < KT) issue(kt + STAGES - 1);
    cp_async_commit();
    const half *s = smem + (kt % STAGES) * STAGE_ELEMS;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) warp_mma_k16(acc, s, s + TILE_ELEMS, warp_m, warp_n, kk, lane);
  }
  cp_async_wait<0>();
  store_acc(acc, C, N, bm + warp_m * WM, bn + warp_n * WN, lane);
}

template <int STAGES> bool prepare() {
  const int bytes = STAGES * tc::STAGE_BYTES;
  if (bytes > int(device_prop().sharedMemPerBlockOptin)) return false;
  CUDA_CHECK(cudaFuncSetAttribute(hgemm_cp_async<STAGES>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  return true;
}

template <int STAGES> void launch(const harness::HgemmProblem &p) {
  hgemm_cp_async<STAGES><<<dim3(p.N / tc::BN, p.M / tc::BM), tc::THREADS,
                           STAGES * tc::STAGE_BYTES>>>(p.M, p.N, p.K, p.dA, p.dB, p.dC);
}

template <int STAGES> void run_stage(harness::HgemmProblem &p) {
  char name[64];
  snprintf(name, sizeof(name), "cp.async %d-stage", STAGES);
  if (!prepare<STAGES>()) {
    printf("    %-38s SMEM %d B 가 블록 한도를 넘어 건너뜀\n", name, STAGES * tc::STAGE_BYTES);
    return;
  }
  p.run(name, [&] { launch<STAGES>(p); });
}

inline void demo(const Options &opt) {
  printf("\n[08] Asynchronous Memory Copy (cp.async multistage pipeline)\n");
  if (!require_cc(80, "cp.async")) return;
  if (!tensor_core::tc_shape_ok(opt)) return;
  auto &p = tensor_core::hgemm_problem(opt);
  printf("  HGEMM C = A·B^T  M=%d N=%d K=%d\n", p.M, p.N, p.K);
  prepare<4>();
  print_kernel_resources("register-staged double buffer (07)",
                         double_buffering::hgemm_double_buffer, tc::THREADS);
  print_kernel_resources("cp.async 4-stage", hgemm_cp_async<4>, tc::THREADS, 4 * tc::STAGE_BYTES);
  harness::print_header();
  p.run("register-staged double buffer (07)", [&] { double_buffering::launch(p); });
  run_stage<2>(p);
  run_stage<3>(p);
  run_stage<4>(p);
}

}  // namespace async_copy
