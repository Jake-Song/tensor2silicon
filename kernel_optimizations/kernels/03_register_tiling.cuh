#pragma once
// 03. Register Optimization (register tiling, 2D thread tile)
//
// 02의 스레드는 FMA 1번마다 SMEM을 2번 읽는다 (As, Bs). SMEM 대역폭이 병목이 된다.
// 스레드 하나가 TM x TN개의 C 원소를 레지스터에 누적하게 하면,
//   k 한 칸마다 As에서 TM개, Bs에서 TN개를 레지스터로 읽고 TM*TN번 FMA (외적)
// 를 하므로 SMEM 읽기 1회당 FMA가 TM*TN/(TM+TN)배 (8x8이면 4배) 늘어난다.
//
// 레지스터 최적화의 다른 면:
//   - 누적기 acc[TM][TN], a_frag[TM], b_frag[TN]은 모두 상수 인덱스로만 접근해야 레지스터에 남는다
//     (#pragma unroll). 동적 인덱스를 쓰면 local memory(spill)로 내려간다.
//   - As를 전치해 [BK][BM]으로 저장하면 a_frag를 float4로 읽을 수 있다 (LDS.128).
//   - 스레드당 레지스터가 늘면 SM에 올라가는 warp 수(occupancy)가 줄어든다 → 05에서 다룬다.
//   - print_kernel_resources로 regs/thread와 spill 바이트를 확인한다.

#include "02_shared_memory_tiling.cuh"

namespace register_tiling {

template <int BM, int BN, int BK, int TM, int TN, int MIN_BLOCKS = 1>
__global__ void __launch_bounds__((BM / TM) * (BN / TN), MIN_BLOCKS)
    sgemm_register_tiled(int M, int N, int K, const float *A, const float *B, float *C) {
  constexpr int THREADS = (BM / TM) * (BN / TN);
  static_assert(TM % 4 == 0 && TN % 4 == 0 && BK % 4 == 0, "float4 경로");
  __shared__ __align__(16) float As[BK][BM];  // 전치 저장: As[k][m]
  __shared__ __align__(16) float Bs[BK][BN];

  const int tid = threadIdx.x;
  const int tr = tid / (BN / TN);  // 스레드 타일의 행 위치
  const int tc = tid % (BN / TN);  // 스레드 타일의 열 위치
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

  float acc[TM][TN] = {};
  float a_frag[TM], b_frag[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    // global -> SMEM. A는 float4로 읽어 전치해 저장, B는 float4 그대로.
#pragma unroll
    for (int idx = tid; idx < BM * BK / 4; idx += THREADS) {
      const int row = idx / (BK / 4), c4 = idx % (BK / 4);
      const float4 v = *reinterpret_cast<const float4 *>(&A[(bm + row) * K + k0 + c4 * 4]);
      As[c4 * 4 + 0][row] = v.x;
      As[c4 * 4 + 1][row] = v.y;
      As[c4 * 4 + 2][row] = v.z;
      As[c4 * 4 + 3][row] = v.w;
    }
#pragma unroll
    for (int idx = tid; idx < BK * BN / 4; idx += THREADS) {
      const int row = idx / (BN / 4), c4 = idx % (BN / 4);
      *reinterpret_cast<float4 *>(&Bs[row][c4 * 4]) =
          *reinterpret_cast<const float4 *>(&B[(k0 + row) * N + bn + c4 * 4]);
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int i = 0; i < TM; i += 4)
        *reinterpret_cast<float4 *>(&a_frag[i]) =
            *reinterpret_cast<const float4 *>(&As[k][tr * TM + i]);
#pragma unroll
      for (int j = 0; j < TN; j += 4)
        *reinterpret_cast<float4 *>(&b_frag[j]) =
            *reinterpret_cast<const float4 *>(&Bs[k][tc * TN + j]);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a_frag[i], b_frag[j], acc[i][j]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; j += 4)
      *reinterpret_cast<float4 *>(&C[(bm + tr * TM + i) * N + bn + tc * TN + j]) =
          make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
}

template <int BM, int BN, int BK, int TM, int TN, int MIN_BLOCKS = 1>
void launch(int M, int N, int K, const float *A, const float *B, float *C) {
  dim3 grid(N / BN, M / BM);
  sgemm_register_tiled<BM, BN, BK, TM, TN, MIN_BLOCKS>
      <<<grid, (BM / TM) * (BN / TN)>>>(M, N, K, A, B, C);
}

inline void demo(const Options &opt) {
  printf("\n[03] Register Optimization (2D register tiling)\n");
  const int M = opt.pick(opt.M, 4096), N = opt.pick(opt.N, 4096), K = opt.pick(opt.K, 4096);
  if (!harness::divisible(M, N, K, 128, 128, 32)) return;
  printf("  SGEMM M=%d N=%d K=%d\n", M, N, K);
  print_kernel_resources("smem tile 32x32 (02)", smem_tiling::sgemm_smem_tiled<32>, 1024);
  print_kernel_resources("reg tile 4x4 (BM=BN=64)", sgemm_register_tiled<64, 64, 8, 4, 4>, 256);
  print_kernel_resources("reg tile 8x8 (BM=BN=128)", sgemm_register_tiled<128, 128, 8, 8, 8>, 256);

  harness::SgemmProblem p(M, N, K);
  harness::print_header();
  p.run("smem tile 32x32 (02)", [&] {
    dim3 block(32, 32), grid(N / 32, M / 32);
    smem_tiling::sgemm_smem_tiled<32><<<grid, block>>>(M, N, K, p.dA, p.dB, p.dC);
  });
  p.run("reg tile 4x4 (BM=BN=64)", [&] { launch<64, 64, 8, 4, 4>(M, N, K, p.dA, p.dB, p.dC); });
  p.run("reg tile 8x8 (BM=BN=128)",
        [&] { launch<128, 128, 8, 8, 8>(M, N, K, p.dA, p.dB, p.dC); });
}

}  // namespace register_tiling
