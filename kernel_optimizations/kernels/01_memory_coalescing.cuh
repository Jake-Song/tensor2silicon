#pragma once
// 01. Memory Coalescing
//
// warp의 32개 스레드가 같은 load 명령을 실행할 때, 주소가 연속된 128바이트 안에 모이면
// 메모리 트랜잭션(32B sector) 4개로 끝난다. 주소가 흩어지면 스레드마다 sector를 따로 읽는다.
//
// (a) stride 복사: in[i * stride] 를 읽는다. stride가 커질수록 유효 대역폭이 떨어진다.
// (b) naive SGEMM: 스레드 하나가 C 원소 하나를 계산한다. threadIdx.x를 행(row)에 붙이면
//     warp가 A를 K 간격으로 읽고 C를 N 간격으로 쓴다. 열(col)에 붙이면 B 읽기와 C 쓰기가
//     연속 주소가 되고 A는 warp 전체가 같은 주소(broadcast)를 읽는다.

#include "../gemm_harness.cuh"

namespace coalescing {

// 출력은 연속으로 쓰고, 입력은 stride 간격으로 읽는다.
__global__ void strided_read(const float *__restrict__ in, float *__restrict__ out, int n,
                             int stride) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[(size_t(i) * stride) % (size_t(n) * 32)];
}

// threadIdx.x -> row : 같은 warp의 스레드가 서로 다른 행을 맡는다 (uncoalesced)
__global__ void sgemm_naive_row_major_threads(int M, int N, int K, const float *A,
                                              const float *B, float *C) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k) acc = fmaf(A[row * K + k], B[k * N + col], acc);
  C[row * N + col] = acc;  // warp 안에서 N 간격의 쓰기
}

// threadIdx.x -> col : 같은 warp의 스레드가 연속된 열을 맡는다 (coalesced)
__global__ void sgemm_naive_coalesced(int M, int N, int K, const float *A, const float *B,
                                      float *C) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k) acc = fmaf(A[row * K + k], B[k * N + col], acc);
  C[row * N + col] = acc;  // warp 안에서 연속 쓰기
}

inline void launch_naive_coalesced(int M, int N, int K, const float *A, const float *B, float *C) {
  dim3 block(32, 8), grid(CEIL_DIV(N, 32), CEIL_DIV(M, 8));
  sgemm_naive_coalesced<<<grid, block>>>(M, N, K, A, B, C);
}

inline void demo(const Options &opt) {
  printf("\n[01] Memory Coalescing\n");

  // (a) stride에 따른 유효 대역폭
  const int n = 1 << 22;  // 출력 4M floats, 입력 버퍼는 32배
  float *in, *out;
  CUDA_CHECK(cudaMalloc(&in, sizeof(float) * size_t(n) * 32));
  CUDA_CHECK(cudaMalloc(&out, sizeof(float) * n));
  CUDA_CHECK(cudaMemset(in, 0, sizeof(float) * size_t(n) * 32));
  printf("  (a) out[i] = in[i * stride]  (유용한 바이트 기준 대역폭)\n");
  for (int stride : {1, 2, 4, 8, 16, 32}) {
    const float ms = time_ms([&] { strided_read<<<CEIL_DIV(n, 256), 256>>>(in, out, n, stride); });
    const double gbs = 2.0 * sizeof(float) * n / (ms * 1e-3) / 1e9;
    printf("    stride=%2d  %8.3f ms  %8.1f GB/s\n", stride, ms, gbs);
  }
  CUDA_CHECK(cudaFree(in));
  CUDA_CHECK(cudaFree(out));

  // (b) naive SGEMM에서 스레드 배치만 바꾼다.
  const int M = opt.pick(opt.M, 2048), N = opt.pick(opt.N, 2048), K = opt.pick(opt.K, 2048);
  printf("  (b) naive SGEMM  M=%d N=%d K=%d\n", M, N, K);
  harness::SgemmProblem p(M, N, K);
  harness::print_header();
  p.run("threadIdx.x -> row (uncoalesced)", [&] {
    dim3 block(32, 8), grid(CEIL_DIV(M, 32), CEIL_DIV(N, 8));
    sgemm_naive_row_major_threads<<<grid, block>>>(M, N, K, p.dA, p.dB, p.dC);
  });
  p.run("threadIdx.x -> col (coalesced)",
        [&] { launch_naive_coalesced(M, N, K, p.dA, p.dB, p.dC); });
}

}  // namespace coalescing
