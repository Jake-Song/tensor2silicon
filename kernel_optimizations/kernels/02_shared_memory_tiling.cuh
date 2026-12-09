#pragma once
// 02. Shared Memory Tiling
//
// naive 커널은 C 원소마다 A의 행 하나와 B의 열 하나를 global에서 통째로 읽는다.
// 같은 블록의 스레드들은 같은 A 행·B 열을 반복해서 읽으므로, TILE x TILE 조각을 한 번만
// SMEM에 올려 두고 블록 안에서 TILE번 재사용한다. global 읽기가 1/TILE로 줄어든다.
//
//   for each k-tile:
//     As[ty][tx] = A[row, k0+tx]   Bs[ty][tx] = B[k0+ty, col]   (각 스레드가 하나씩, coalesced)
//     __syncthreads()              // 타일이 모두 올라올 때까지
//     acc += As[ty][:] · Bs[:][tx] // SMEM에서 TILE번 FMA
//     __syncthreads()              // 다음 타일로 덮어쓰기 전에 모두 다 읽었는지

#include "01_memory_coalescing.cuh"

namespace smem_tiling {

template <int TILE>
__global__ void sgemm_smem_tiled(int M, int N, int K, const float *A, const float *B, float *C) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * TILE + ty;
  const int col = blockIdx.x * TILE + tx;

  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += TILE) {
    As[ty][tx] = A[row * K + k0 + tx];
    Bs[ty][tx] = B[(k0 + ty) * N + col];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k) acc = fmaf(As[ty][k], Bs[k][tx], acc);  // As: broadcast, Bs: 연속
    __syncthreads();
  }
  C[row * N + col] = acc;
}

inline void demo(const Options &opt) {
  printf("\n[02] Shared Memory Tiling\n");
  const int M = opt.pick(opt.M, 2048), N = opt.pick(opt.N, 2048), K = opt.pick(opt.K, 2048);
  if (!harness::divisible(M, N, K, 32, 32, 32)) return;
  printf("  SGEMM M=%d N=%d K=%d\n", M, N, K);
  harness::SgemmProblem p(M, N, K);
  harness::print_header();
  p.run("naive coalesced (01)",
        [&] { coalescing::launch_naive_coalesced(M, N, K, p.dA, p.dB, p.dC); });
  p.run("smem tile 16x16", [&] {
    dim3 block(16, 16), grid(N / 16, M / 16);
    sgemm_smem_tiled<16><<<grid, block>>>(M, N, K, p.dA, p.dB, p.dC);
  });
  p.run("smem tile 32x32", [&] {
    dim3 block(32, 32), grid(N / 32, M / 32);
    sgemm_smem_tiled<32><<<grid, block>>>(M, N, K, p.dA, p.dB, p.dC);
  });
}

}  // namespace smem_tiling
