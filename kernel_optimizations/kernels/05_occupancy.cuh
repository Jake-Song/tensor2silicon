#pragma once
// 05. SM Occupancy Optimization
//
// occupancy = SM에 동시에 상주하는 warp 수 / SM 최대 warp 수.
// 블록 하나가 SM에 올라가려면 다음 자원이 모두 남아 있어야 하므로, 가장 빡빡한 자원이 상한을 정한다.
//   - 레지스터: 스레드당 레지스터 x 블록 스레드 수 <= SM 레지스터 파일 (64K x 32bit)
//   - SMEM:     블록당 SMEM <= SM SMEM 용량
//   - 블록 수:  SM당 최대 블록 수 (Turing 16, Ampere 32 등), 블록 크기가 작으면 이것이 한계
//   - 스레드 수: SM당 최대 스레드 수 (Turing 1024, Ampere 2048 등)
//
// (a) 지연을 TLP로만 숨기는 스트리밍 커널(ILP 1)에 SMEM을 일부러 할당해 SM당 블록 수를 제한한다.
// (b) 블록 크기만 바꾼다. 작은 블록은 "SM당 최대 블록 수"에 걸린다.
//     cudaOccupancyMaxPotentialBlockSize가 추천하는 크기도 함께 출력한다.
// (c) 03의 8x8 register-tiled SGEMM에 __launch_bounds__(256, MIN_BLOCKS)를 걸어
//     레지스터를 제한하면 occupancy는 오르지만 spill이 생길 수 있다. 연산 집약 커널은
//     occupancy보다 ILP·재사용이 중요하므로 occupancy가 높다고 항상 빠르지 않다.

#include "03_register_tiling.cuh"
#include "04_instruction_level_parallelism.cuh"

namespace occupancy {

// 스레드 하나가 원소 하나: load 1개 → 의존 연산 → store. 지연을 숨길 ILP가 없다.
__global__ void scale_kernel(const float *__restrict__ x, float *__restrict__ y, int n) {
  extern __shared__ float reserved[];  // 사용하지 않는다. 블록당 SMEM 크기만 차지한다.
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = 2.0f * x[i] + 1.0f;
}

inline void demo(const Options &opt) {
  printf("\n[05] SM Occupancy Optimization\n");
  const auto &prop = device_prop();
  printf("  GPU: %s, SM %d개, SM당 최대 %d 스레드, 최대 %d 블록, SMEM %zu KB, 레지스터 %d개\n",
         prop.name, prop.multiProcessorCount, prop.maxThreadsPerMultiProcessor,
         prop.maxBlocksPerMultiProcessor, prop.sharedMemPerMultiprocessor / 1024,
         prop.regsPerMultiprocessor);

  const int n = 1 << 26;
  float *x, *y;
  CUDA_CHECK(cudaMalloc(&x, sizeof(float) * n));
  CUDA_CHECK(cudaMalloc(&y, sizeof(float) * n));
  CUDA_CHECK(cudaMemset(x, 0, sizeof(float) * n));
  CUDA_CHECK(cudaFuncSetAttribute(scale_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  int(prop.sharedMemPerBlockOptin)));
  const int max_warps = prop.maxThreadsPerMultiProcessor / 32;

  auto run = [&](int threads, size_t smem) {
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, scale_kernel, threads, smem));
    const float ms =
        time_ms([&] { scale_kernel<<<CEIL_DIV(n, threads), threads, smem>>>(x, y, n); });
    const int warps = blocks * threads / 32;
    printf("    block=%4d  smem/block=%6zu B  blocks/SM=%2d  warps/SM=%2d  occupancy=%3d%%  "
           "%7.1f GB/s\n",
           threads, smem, blocks, warps, 100 * warps / max_warps,
           2.0 * sizeof(float) * n / (ms * 1e-3) / 1e9);
  };

  printf("  (a) SMEM 사용량으로 SM당 블록 수 제한 (block=256)\n");
  const size_t per_sm = prop.sharedMemPerMultiprocessor;
  const size_t reserve = prop.reservedSharedMemPerBlock;
  for (int target : {1, 2, 3, 4}) {
    size_t smem = (per_sm / target - reserve) & ~size_t(255);  // SMEM 할당 단위(256B)로 내림
    if (smem > prop.sharedMemPerBlockOptin) smem = prop.sharedMemPerBlockOptin;
    run(256, smem);
  }
  run(256, 0);

  printf("  (b) 블록 크기만 변경 (SMEM 0)\n");
  for (int threads : {32, 64, 128, 256, 512, 1024}) run(threads, 0);
  int min_grid = 0, best_block = 0;
  CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&min_grid, &best_block, scale_kernel, 0, 0));
  printf("    cudaOccupancyMaxPotentialBlockSize 추천: block=%d (grid >= %d)\n", best_block,
         min_grid);
  CUDA_CHECK(cudaFree(x));
  CUDA_CHECK(cudaFree(y));

  // (c) 레지스터 제한과 spill
  const int M = opt.pick(opt.M, 4096), N = opt.pick(opt.N, 4096), K = opt.pick(opt.K, 4096);
  if (!harness::divisible(M, N, K, 128, 128, 8)) return;
  printf("  (c) __launch_bounds__(256, MIN_BLOCKS) on 8x8 register-tiled SGEMM, M=%d N=%d K=%d\n",
         M, N, K);
  using namespace register_tiling;
  print_kernel_resources("MIN_BLOCKS=1", sgemm_register_tiled<128, 128, 8, 8, 8, 1>, 256);
  print_kernel_resources("MIN_BLOCKS=2", sgemm_register_tiled<128, 128, 8, 8, 8, 2>, 256);
  print_kernel_resources("MIN_BLOCKS=3", sgemm_register_tiled<128, 128, 8, 8, 8, 3>, 256);
  harness::SgemmProblem p(M, N, K);
  harness::print_header();
  p.run("MIN_BLOCKS=1", [&] { launch<128, 128, 8, 8, 8, 1>(M, N, K, p.dA, p.dB, p.dC); });
  p.run("MIN_BLOCKS=2", [&] { launch<128, 128, 8, 8, 8, 2>(M, N, K, p.dA, p.dB, p.dC); });
  p.run("MIN_BLOCKS=3", [&] { launch<128, 128, 8, 8, 8, 3>(M, N, K, p.dA, p.dB, p.dC); });
}

}  // namespace occupancy
