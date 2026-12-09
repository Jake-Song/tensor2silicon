#pragma once
// 09. Warp Specialization (producer / consumer warps)
//
// 07·08에서는 모든 warp가 복사와 계산을 모두 한다. warp specialization은 역할을 나눈다.
//   producer warp (4개): global → SMEM 복사만 한다.
//   consumer warp (8개): SMEM → ldmatrix → mma 계산만 한다.
// 두 그룹은 STAGES개의 SMEM 버퍼(ring buffer)를 사이에 두고, stage마다 barrier 두 개로 신호를 주고받는다.
//   FULL[s]  : producer가 "stage s를 채웠다"고 알리고 (bar.arrive), consumer가 기다린다 (bar.sync)
//   EMPTY[s] : consumer가 "stage s를 다 읽었다"고 알리고, producer가 기다린다
// bar.arrive는 기다리지 않으므로, 신호를 보낸 쪽은 바로 다음 일을 한다.
// __syncthreads()와 달리 이름 있는 barrier(bar.sync id, count)는 참여 스레드 수를 지정할 수 있다.
// 여기서는 count = producer + consumer 전체 스레드 수다.
//
// 장점: consumer의 명령 흐름에 복사 명령과 주소 계산이 섞이지 않아 mma 발행이 고르게 되고,
//       복사 쪽 지연은 producer warp끼리 감당한다. 단계별로 레지스터 요구도 다르다
//       (Hopper는 setmaxnreg로 producer 레지스터를 줄이고 consumer에 몰아준다).
// 이 구현은 sm_75에서도 동작하도록 producer가 레지스터 경유로 복사한다.
// Hopper에서는 producer 스레드 하나가 TMA를 발행하고 mbarrier로 신호한다 → 11번.

#include "08_async_copy.cuh"

namespace warp_specialization {

constexpr int CONSUMERS = tc::THREADS;  // 256 (8 warps)
constexpr int PRODUCERS = 128;          // 4 warps
constexpr int TOTAL = CONSUMERS + PRODUCERS;

template <int STAGES>
__global__ void __launch_bounds__(TOTAL)
    hgemm_warp_specialized(int M, int N, int K, const half *A, const half *B, float *C) {
  using namespace tc;
  static_assert(2 * STAGES + 1 <= 16, "named barrier는 16개 (0은 __syncthreads)");
  extern __shared__ __align__(16) half smem[];
  auto FULL = [](int s) { return 1 + s; };
  auto EMPTY = [](int s) { return 1 + STAGES + s; };

  const int tid = threadIdx.x;
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  const half *gA = A + size_t(bm) * K, *gB = B + size_t(bn) * K;
  const int KT = K / BK;

  if (tid >= CONSUMERS) {
    // ---------------- producer ----------------
    const int ptid = tid - CONSUMERS;
    uint4 ra[CHUNKS / PRODUCERS], rb[CHUNKS / PRODUCERS];
    load_tile_regs<PRODUCERS>(ra, gA, K, ptid);
    load_tile_regs<PRODUCERS>(rb, gB, K, ptid);
    for (int kt = 0; kt < KT; ++kt) {
      const int s = kt % STAGES;
      if (kt >= STAGES) named_barrier_sync(EMPTY(s), TOTAL);  // consumer가 다 읽을 때까지
      half *st = smem + s * STAGE_ELEMS;
      store_tile_smem<PRODUCERS>(st, ra, ptid);
      store_tile_smem<PRODUCERS>(st + TILE_ELEMS, rb, ptid);
      named_barrier_arrive(FULL(s), TOTAL);  // "stage s 준비 완료"
      if (kt + 1 < KT) {                     // 다음 타일 load를 미리 발행 (EMPTY 대기와 겹친다)
        load_tile_regs<PRODUCERS>(ra, gA + (kt + 1) * BK, K, ptid);
        load_tile_regs<PRODUCERS>(rb, gB + (kt + 1) * BK, K, ptid);
      }
    }
    return;
  }

  // ---------------- consumer ----------------
  const int lane = tid % 32, warp = tid / 32;
  const int warp_m = warp / 4, warp_n = warp % 4;
  Acc acc;
  zero_acc(acc);
  for (int kt = 0; kt < KT; ++kt) {
    const int s = kt % STAGES;
    named_barrier_sync(FULL(s), TOTAL);  // stage s가 채워질 때까지
    const half *st = smem + s * STAGE_ELEMS;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16)
      warp_mma_k16(acc, st, st + TILE_ELEMS, warp_m, warp_n, kk, lane);
    // producer가 이 stage를 다시 채울 일이 남아 있을 때만 알린다
    // (기다리는 쪽이 없는 arrive를 남기지 않아 barrier 상태가 깨끗하게 끝난다).
    if (kt + STAGES < KT) named_barrier_arrive(EMPTY(s), TOTAL);
  }
  store_acc(acc, C, N, bm + warp_m * WM, bn + warp_n * WN, lane);
}

template <int STAGES> bool prepare() {
  const int bytes = STAGES * tc::STAGE_BYTES;
  if (bytes > int(device_prop().sharedMemPerBlockOptin)) return false;
  CUDA_CHECK(cudaFuncSetAttribute(hgemm_warp_specialized<STAGES>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  return true;
}

template <int STAGES> void run_stage(harness::HgemmProblem &p) {
  char name[64];
  snprintf(name, sizeof(name), "warp-specialized %d-stage", STAGES);
  if (!prepare<STAGES>()) {
    printf("    %-38s SMEM %d B 가 블록 한도를 넘어 건너뜀\n", name, STAGES * tc::STAGE_BYTES);
    return;
  }
  p.run(name, [&] {
    hgemm_warp_specialized<STAGES><<<dim3(p.N / tc::BN, p.M / tc::BM), TOTAL,
                                     STAGES * tc::STAGE_BYTES>>>(p.M, p.N, p.K, p.dA, p.dB, p.dC);
  });
}

inline void demo(const Options &opt) {
  printf("\n[09] Warp Specialization (4 producer warps + 8 consumer warps, named barriers)\n");
  if (!require_cc(75, "mma.sync f16")) return;
  if (!tensor_core::tc_shape_ok(opt)) return;
  auto &p = tensor_core::hgemm_problem(opt);
  printf("  HGEMM C = A·B^T  M=%d N=%d K=%d\n", p.M, p.N, p.K);
  prepare<3>();
  print_kernel_resources("double buffer (07)", double_buffering::hgemm_double_buffer, tc::THREADS);
  print_kernel_resources("warp-specialized 3-stage", hgemm_warp_specialized<3>, TOTAL,
                         3 * tc::STAGE_BYTES);
  harness::print_header();
  p.run("double buffer (07)", [&] { double_buffering::launch(p); });
  if (device_cc() >= 80) {
    async_copy::prepare<3>();
    p.run("cp.async 3-stage (08)", [&] { async_copy::launch<3>(p); });
  }
  run_stage<2>(p);
  run_stage<3>(p);
}

}  // namespace warp_specialization
