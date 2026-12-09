#pragma once
// 모든 데모가 공유하는 도구: 오류 검사, 타이머, 장치 정보, PTX 래퍼.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(expr)                                                        \
  do {                                                                          \
    cudaError_t err_ = (expr);                                                  \
    if (err_ != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(err_),   \
              __FILE__, __LINE__, cudaGetErrorString(err_));                    \
      exit(1);                                                                  \
    }                                                                           \
  } while (0)

#define CEIL_DIV(a, b) (((a) + (b)-1) / (b))

// ---------------------------------------------------------------------------
// 호스트 도구
// ---------------------------------------------------------------------------

inline const cudaDeviceProp &device_prop() {
  static cudaDeviceProp prop = [] {
    cudaDeviceProp p;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    return p;
  }();
  return prop;
}

inline int device_cc() { return device_prop().major * 10 + device_prop().minor; }
inline int sm_count() { return device_prop().multiProcessorCount; }

// 최대 SM 클럭 (kHz). cudaDeviceProp::clockRate는 CUDA 13에서 빠졌으므로 attribute로 읽는다.
inline int sm_clock_khz() {
  int dev = 0, khz = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev));
  return khz;
}

// GPU가 필요한 compute capability를 지원하지 않으면 안내를 출력하고 false를 돌려준다.
inline bool require_cc(int need, const char *what) {
  if (device_cc() >= need) return true;
  printf("  [SKIP] %s 는 sm_%d 이상이 필요합니다 (현재 GPU: %s, sm_%d)\n", what, need,
         device_prop().name, device_cc());
  return false;
}

// launch()를 warmup번 실행한 뒤 iters번의 평균 시간(ms)을 잰다.
// 한 번 실행이 오래 걸리면 반복 횟수를 자동으로 줄인다.
template <class F> float time_ms(F &&launch, int warmup = 2, int iters = 10) {
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < warmup; ++i) launch();
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaGetLastError());
  float warm_ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&warm_ms, start, stop));
  if (warmup > 0 && warm_ms / warmup > 200.f) iters = 3;

  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i) launch();
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaGetLastError());
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return ms / iters;
}

// 커널의 레지스터 수, spill(local memory) 크기, SM당 동시 실행 블록 수를 출력한다.
template <class Kernel>
void print_kernel_resources(const char *name, Kernel kernel, int threads, size_t dyn_smem = 0) {
  cudaFuncAttributes attr;
  CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
  int blocks = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, dyn_smem));
  const int max_warps = device_prop().maxThreadsPerMultiProcessor / 32;
  const int warps = blocks * threads / 32;
  printf("    %-34s regs/thread=%3d  spill=%4zuB  smem/block=%6zuB  blocks/SM=%2d  occupancy=%3d%%\n",
         name, attr.numRegs, attr.localSizeBytes, attr.sharedSizeBytes + dyn_smem, blocks,
         100 * warps / max_warps);
}

// ---------------------------------------------------------------------------
// 장치 PTX 래퍼
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// 8x8 16비트 행렬 4개를 SMEM에서 읽어 mma fragment 배치로 나눠 준다 (sm_75+).
// lane 8i..8i+7 이 행렬 i의 8개 행 주소를 제공하고, 각 lane은 행렬마다
// (row = lane/4, col = 2*(lane%4), +1) 원소 두 개를 레지스터 하나로 받는다.
__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void *smem_row) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(smem_row)));
}

// D(16x8, f32) += A(16x16, f16, row) * B(16x8, f16, col)
// fragment 배치 (g = lane/4, t = lane%4):
//   A: a0=(g, 2t..2t+1)  a1=(g+8, 2t..)  a2=(g, 2t+8..)  a3=(g+8, 2t+8..)
//   B: b0=(k=2t..2t+1, n=g)  b1=(k=2t+8.., n=g)
//   D: d0,d1=(g, 2t..2t+1)  d2,d3=(g+8, 2t..2t+1)
// sm_80+는 m16n8k16 한 개, sm_75(Turing)는 같은 배치를 k로 반 나눈 m16n8k8 두 개로 실행한다.
__device__ __forceinline__ void mma_16816(float d[4], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
               "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(b[0]));
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
               "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
  __trap();  // Tensor Core mma.sync는 sm_75 이상
#endif
}

// Ampere 비동기 복사 (sm_80+): global -> shared 16바이트, 레지스터를 거치지 않는다.
__device__ __forceinline__ void cp_async_16(void *smem, const void *gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem)), "l"(gmem));
#else
  __trap();
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

// 가장 최근에 commit한 N개 그룹을 제외한 모든 cp.async 그룹이 끝날 때까지 기다린다.
template <int N> __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

// 이름 있는 barrier (bar 0은 __syncthreads가 사용한다).
// sync: count개 스레드가 도착할 때까지 기다린다. arrive: 도착만 알리고 기다리지 않는다.
// count는 이 barrier에 참여하는 전체 스레드 수(32의 배수)다.
__device__ __forceinline__ void named_barrier_sync(int id, int count) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ void named_barrier_arrive(int id, int count) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(count) : "memory");
}

// ---------------------------------------------------------------------------
// 데모 공통 옵션: 0이면 각 데모의 기본 크기를 쓴다.
// ---------------------------------------------------------------------------
struct Options {
  int M = 0, N = 0, K = 0;
  int pick(int v, int def) const { return v > 0 ? v : def; }
};
