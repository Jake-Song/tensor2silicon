#pragma once
// 04. Instruction-level Parallelism (ILP)
//
// GPU는 지연(latency)을 두 가지 방법으로 숨긴다.
//   TLP: warp가 기다리는 동안 스케줄러가 다른 warp를 실행한다 (occupancy, 05).
//   ILP: 한 warp 안에서 서로 의존하지 않는 명령을 연달아 발행한다.
// 이 데모는 일부러 SM당 warp를 적게 띄워 TLP를 없애고, ILP만으로 얼마나 빨라지는지 본다.
//
// (a) FMA 체인: x = fma(x, a, b)를 반복하면 다음 FMA는 이전 결과(약 4 cycle 지연)를 기다린다.
//     독립 체인 CHAINS개를 번갈아 돌리면 그 지연 동안 다른 체인의 FMA를 발행할 수 있다.
//     스레드당 전체 FMA 수는 같게 두고 체인 수만 바꾼다.
// (b) 메모리 ILP: load 하나를 쓰기 전에 독립 load ILP개를 먼저 발행해 두면
//     DRAM 지연(수백 cycle) 동안 진행 중인 요청 수가 ILP배가 된다.

#include "../common.cuh"

namespace ilp {

template <int CHAINS>
__global__ void fma_chains(float *out, int total_fma, float a, float b) {
  float x[CHAINS];
#pragma unroll
  for (int c = 0; c < CHAINS; ++c) x[c] = threadIdx.x + c;
  for (int i = 0; i < total_fma / CHAINS; ++i) {
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) x[c] = fmaf(x[c], a, b);  // 체인끼리 독립
  }
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < CHAINS; ++c) s += x[c];
  if (s == 1234.5f) out[0] = s;  // 결과를 쓰는 척해서 계산이 제거되지 않게 한다
}

// 스레드마다 ILP개의 원소를 먼저 모두 load한 뒤 더한다. grid-stride 루프.
template <int ILP>
__global__ void sum_ilp(const float *__restrict__ in, float *__restrict__ out, int n) {
  const int stride = gridDim.x * blockDim.x;
  float acc[ILP] = {};
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // 컴파일러가 루프를 펼쳐 load를 스스로 겹치지 못하게 막는다. ILP는 템플릿 인자로만 조절한다.
#pragma unroll 1
  for (; i + (ILP - 1) * stride < n; i += ILP * stride) {
    float v[ILP];
#pragma unroll
    for (int j = 0; j < ILP; ++j) v[j] = in[i + j * stride];  // 독립 load ILP개 발행
#pragma unroll
    for (int j = 0; j < ILP; ++j) acc[j] += v[j];
  }
#pragma unroll 1
  for (; i < n; i += stride) acc[0] += in[i];
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < ILP; ++j) s += acc[j];
  atomicAdd(out, s);
}

inline void demo(const Options &) {
  printf("\n[04] Instruction-level Parallelism\n");
  const int sms = sm_count();
  float *out;
  CUDA_CHECK(cudaMalloc(&out, sizeof(float)));

  // (a) SM마다 warp 1개만 띄운다 → warp 전환으로 지연을 숨길 수 없다.
  const int total_fma = 1 << 20;
  printf("  (a) FMA 체인, SM당 warp 1개 (grid=%d, block=32), 스레드당 FMA %d개\n", sms, total_fma);
  auto run_fma = [&](auto kernel, int chains) {
    const float ms = time_ms([&] { kernel<<<sms, 32>>>(out, total_fma, 1.0001f, 0.5f); }, 1, 5);
    const double cycles_per_fma =
        ms * 1e-3 * sm_clock_khz() * 1e3 / double(total_fma);
    printf("    chains=%d  %8.3f ms   %.2f cycles/FMA (warp 기준, 최대 클럭 가정)\n", chains, ms,
           cycles_per_fma);
  };
  run_fma(fma_chains<1>, 1);
  run_fma(fma_chains<2>, 2);
  run_fma(fma_chains<4>, 4);
  run_fma(fma_chains<8>, 8);

  // (b) SM당 블록 1개(128 스레드) → 진행 중인 load 수가 ILP에 비례한다.
  const int n = 1 << 26;
  float *in;
  CUDA_CHECK(cudaMalloc(&in, sizeof(float) * n));
  CUDA_CHECK(cudaMemset(in, 0, sizeof(float) * n));
  printf("  (b) 배열 합, SM당 블록 1개(128 스레드), %d MB 읽기\n", int(sizeof(float) * n >> 20));
  auto run_sum = [&](auto kernel, int ilp_v, int blocks_per_sm) {
    const float ms = time_ms([&] { kernel<<<sms * blocks_per_sm, 128>>>(in, out, n); });
    printf("    ILP=%d  blocks/SM=%d  %8.3f ms  %8.1f GB/s\n", ilp_v, blocks_per_sm, ms,
           sizeof(float) * double(n) / (ms * 1e-3) / 1e9);
  };
  run_sum(sum_ilp<1>, 1, 1);
  run_sum(sum_ilp<2>, 2, 1);
  run_sum(sum_ilp<4>, 4, 1);
  run_sum(sum_ilp<8>, 8, 1);
  printf("    비교: TLP로 숨기기 (ILP=1, SM당 블록 8개)\n");
  run_sum(sum_ilp<1>, 1, 8);

  CUDA_CHECK(cudaFree(in));
  CUDA_CHECK(cudaFree(out));
}

}  // namespace ilp
