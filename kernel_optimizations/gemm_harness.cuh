#pragma once
// GEMM 데모 공통 하네스: 입력 생성, 기준 결과, 정확도 검사, 시간·TFLOPS 출력.
//
// 두 가지 문제 형식을 쓴다.
//   SgemmProblem : C[M,N] = A[M,K] · B[K,N]          FP32, 모두 row-major (01~03, 05)
//   HgemmProblem : C[M,N] = A[M,K] · B[N,K]^T        FP16 입력, FP32 누적·출력 (06~11, CUTLASS)
// HGEMM의 B는 nn.Linear weight처럼 [N, K]로 저장한다. A와 B가 모두 K 방향으로 연속이므로
// 두 타일을 같은 복사·ldmatrix 코드로 다룰 수 있고, mma.sync의 row.col 배치와 바로 맞는다.

#include <cmath>
#include <functional>
#include <vector>

#include "common.cuh"

namespace harness {

// 결정적인 의사 난수 [-1, 1)
inline float rand_val(uint32_t &state) {
  state = state * 1664525u + 1013904223u;
  return static_cast<float>(state >> 8) / static_cast<float>(1u << 23) - 1.0f;
}

// 기준 커널: 출력 원소 하나를 스레드 하나가 계산한다. 최적화 없이 단순하게 둔다.
__global__ void ref_sgemm(int M, int N, int K, const float *A, const float *B, float *C) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k) acc = fmaf(A[row * K + k], B[k * N + col], acc);
  C[row * N + col] = acc;
}

__global__ void ref_hgemm_nt(int M, int N, int K, const half *A, const half *B, float *C) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k)
    acc = fmaf(__half2float(A[row * K + k]), __half2float(B[col * K + k]), acc);
  C[row * N + col] = acc;
}

struct Result {
  float ms = 0.f;
  double tflops = 0.0;
  float max_err = 0.f;
  bool ok = false;
};

inline void print_header() {
  printf("    %-38s %10s %10s %12s %6s\n", "kernel", "time(ms)", "TFLOPS", "max|err|", "check");
}

inline void print_row(const char *name, const Result &r) {
  printf("    %-38s %10.3f %10.2f %12.3e %6s\n", name, r.ms, r.tflops, r.max_err,
         r.ok ? "OK" : "FAIL");
}

// 공통 부분: 결과 버퍼, 기준 결과, 검사.
struct ProblemBase {
  int M, N, K;
  float *dC = nullptr;
  std::vector<float> ref;
  float ref_scale = 1.f;  // max|ref|, 허용 오차의 기준

  ProblemBase(int M_, int N_, int K_) : M(M_), N(N_), K(K_) {
    CUDA_CHECK(cudaMalloc(&dC, sizeof(float) * M * N));
  }
  ~ProblemBase() { cudaFree(dC); }
  ProblemBase(const ProblemBase &) = delete;
  ProblemBase &operator=(const ProblemBase &) = delete;

  void capture_reference() {
    ref.resize(size_t(M) * N);
    CUDA_CHECK(cudaMemcpy(ref.data(), dC, sizeof(float) * ref.size(), cudaMemcpyDeviceToHost));
    ref_scale = 0.f;
    for (float v : ref) ref_scale = fmaxf(ref_scale, fabsf(v));
  }

  // launch()로 C를 한 번 계산해 기준과 비교한 뒤 시간을 잰다.
  // C를 0xFF(NaN)로 채워 두므로 쓰지 않은 원소가 있으면 검사에서 드러난다.
  Result run(const char *name, const std::function<void()> &launch) {
    Result r;
    CUDA_CHECK(cudaMemset(dC, 0xFF, sizeof(float) * M * N));
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> out(size_t(M) * N);
    CUDA_CHECK(cudaMemcpy(out.data(), dC, sizeof(float) * out.size(), cudaMemcpyDeviceToHost));
    bool finite = true;
    for (size_t i = 0; i < out.size(); ++i) {
      if (!std::isfinite(out[i])) { finite = false; r.max_err = INFINITY; break; }
      r.max_err = fmaxf(r.max_err, fabsf(out[i] - ref[i]));
    }
    // 입력이 같으므로 차이는 누적 순서에서만 생긴다. 버그는 O(1) 이상의 오차를 낸다.
    r.ok = finite && r.max_err <= 1e-4f * ref_scale + 1e-3f;

    r.ms = time_ms(launch);
    r.tflops = 2.0 * M * N * double(K) / (r.ms * 1e-3) / 1e12;
    print_row(name, r);
    return r;
  }
};

struct SgemmProblem : ProblemBase {
  float *dA = nullptr, *dB = nullptr;

  SgemmProblem(int M_, int N_, int K_) : ProblemBase(M_, N_, K_) {
    std::vector<float> a(size_t(M) * K), b(size_t(K) * N);
    uint32_t s = 1;
    for (auto &v : a) v = rand_val(s);
    for (auto &v : b) v = rand_val(s);
    CUDA_CHECK(cudaMalloc(&dA, sizeof(float) * a.size()));
    CUDA_CHECK(cudaMalloc(&dB, sizeof(float) * b.size()));
    CUDA_CHECK(cudaMemcpy(dA, a.data(), sizeof(float) * a.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, b.data(), sizeof(float) * b.size(), cudaMemcpyHostToDevice));
    dim3 block(16, 16), grid(CEIL_DIV(N, 16), CEIL_DIV(M, 16));
    ref_sgemm<<<grid, block>>>(M, N, K, dA, dB, dC);
    CUDA_CHECK(cudaGetLastError());
    capture_reference();
  }
  ~SgemmProblem() { cudaFree(dA); cudaFree(dB); }
};

struct HgemmProblem : ProblemBase {
  half *dA = nullptr, *dB = nullptr;  // A[M,K], B[N,K]

  HgemmProblem(int M_, int N_, int K_) : ProblemBase(M_, N_, K_) {
    std::vector<half> a(size_t(M) * K), b(size_t(N) * K);
    uint32_t s = 7;
    for (auto &v : a) v = __float2half(rand_val(s));
    for (auto &v : b) v = __float2half(rand_val(s));
    CUDA_CHECK(cudaMalloc(&dA, sizeof(half) * a.size()));
    CUDA_CHECK(cudaMalloc(&dB, sizeof(half) * b.size()));
    CUDA_CHECK(cudaMemcpy(dA, a.data(), sizeof(half) * a.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, b.data(), sizeof(half) * b.size(), cudaMemcpyHostToDevice));
    dim3 block(16, 16), grid(CEIL_DIV(N, 16), CEIL_DIV(M, 16));
    ref_hgemm_nt<<<grid, block>>>(M, N, K, dA, dB, dC);
    CUDA_CHECK(cudaGetLastError());
    capture_reference();
  }
  ~HgemmProblem() { cudaFree(dA); cudaFree(dB); }
};

inline bool divisible(int M, int N, int K, int bm, int bn, int bk) {
  if (M % bm == 0 && N % bn == 0 && K % bk == 0) return true;
  printf("  [SKIP] M,N,K=%d,%d,%d 가 타일 %dx%dx%d 의 배수가 아닙니다\n", M, N, K, bm, bn, bk);
  return false;
}

}  // namespace harness
