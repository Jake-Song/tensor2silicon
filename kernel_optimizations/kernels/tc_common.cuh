#pragma once
// Tensor Core HGEMM(06~10)이 공유하는 타일 구성과 부품.
//
//   C[M,N] (f32) = A[M,K] (f16, row-major) · B[N,K]^T (f16, row-major [N,K])
//
// 블록 타일 128x128x32, 256 스레드 = warp 8개를 2(M) x 4(N)로 배치, warp 타일 64x32.
// warp 하나는 k16마다 m16 x 4개, n8 x 4개 = mma 16개를 실행하고 누적기 4*4*4 = 64 float를 가진다.
//
// SMEM 타일은 [128 행][BK 열] (K 방향 연속). 행 길이를 BK+8 half(80B)로 padding해서
// ldmatrix가 한 번에 읽는 8개 행(16B씩)이 서로 다른 bank에 놓이게 한다
// (80B = 16B x 5, 5는 8과 서로소라 8개 행의 16B 조각이 8개 bank 그룹에 고르게 퍼진다).

#include "../gemm_harness.cuh"

namespace tc {

constexpr int BM = 128, BN = 128, BK = 32;
constexpr int LDS = BK + 8;                     // padding된 SMEM 행 길이 (half)
constexpr int THREADS = 256;                    // 계산 warp 8개
constexpr int TILE_ELEMS = BM * LDS;            // A 또는 B 한 타일의 SMEM half 수 (BM == BN)
constexpr int STAGE_ELEMS = 2 * TILE_ELEMS;     // A + B
constexpr int STAGE_BYTES = STAGE_ELEMS * 2;    // 20480 B
constexpr int CHUNKS = BM * BK / 8;             // 타일 하나의 16B 조각 수 (512)
constexpr int WM = 64, WN = 32;                 // warp 타일
constexpr int MI = WM / 16, NI = WN / 8;        // warp당 mma 타일 수 (4 x 4)

static_assert(BM == BN, "A와 B 타일을 같은 복사 코드로 다룬다");

using Acc = float[MI][NI][4];

// ---- global -> 레지스터 -> SMEM (sm_75에서도 동작하는 경로) ----
// 128 x BK 타일을 NT개 스레드가 나눠 16B씩 읽는다. g는 타일의 (row0, k0) 위치.
template <int NT>
__device__ __forceinline__ void load_tile_regs(uint4 (&r)[CHUNKS / NT], const half *g, int ld,
                                               int tid) {
#pragma unroll
  for (int i = 0; i < CHUNKS / NT; ++i) {
    const int idx = tid + i * NT;
    const int row = idx / (BK / 8), c = idx % (BK / 8);
    r[i] = *reinterpret_cast<const uint4 *>(g + size_t(row) * ld + c * 8);
  }
}

template <int NT>
__device__ __forceinline__ void store_tile_smem(half *s, const uint4 (&r)[CHUNKS / NT], int tid) {
#pragma unroll
  for (int i = 0; i < CHUNKS / NT; ++i) {
    const int idx = tid + i * NT;
    const int row = idx / (BK / 8), c = idx % (BK / 8);
    *reinterpret_cast<uint4 *>(s + row * LDS + c * 8) = r[i];
  }
}

// ---- global -> SMEM 비동기 복사 (sm_80+) ----
template <int NT>
__device__ __forceinline__ void cp_async_tile(half *s, const half *g, int ld, int tid) {
#pragma unroll
  for (int i = 0; i < CHUNKS / NT; ++i) {
    const int idx = tid + i * NT;
    const int row = idx / (BK / 8), c = idx % (BK / 8);
    cp_async_16(s + row * LDS + c * 8, g + size_t(row) * ld + c * 8);
  }
}

// ---- warp 하나가 k16 한 단계를 계산: ldmatrix로 fragment를 읽고 mma 16개 ----
// sA, sB: 한 stage의 A, B 타일 [128][LDS]. kk: 타일 안의 k 위치 (0, 16).
__device__ __forceinline__ void warp_mma_k16(Acc &acc, const half *sA, const half *sB,
                                             int warp_m, int warp_n, int kk, int lane) {
  uint32_t a[MI][4], b[NI][2];
#pragma unroll
  for (int i = 0; i < MI; ++i) {
    // 16x16 A 조각: lane 0-15는 행 0-15의 k 0-7, lane 16-31은 행 0-15의 k 8-15 주소.
    // 결과 r0..r3 = (행 0-7,k 0-7) (행 8-15,k 0-7) (행 0-7,k 8-15) (행 8-15,k 8-15) = a0..a3
    const int row = warp_m * WM + i * 16 + (lane % 16);
    ldmatrix_x4(a[i], sA + row * LDS + kk + (lane / 16) * 8);
  }
#pragma unroll
  for (int jp = 0; jp < NI / 2; ++jp) {
    // B는 [n][k]로 저장되어 있으므로 8x8 블록의 행이 n이다. x4 한 번으로 n8 두 개를 읽는다.
    // 행렬 순서: (n 0-7,k 0-7) (n 0-7,k 8-15) (n 8-15,k 0-7) (n 8-15,k 8-15)
    const int n = warp_n * WN + jp * 16 + (lane / 16) * 8 + (lane % 8);
    uint32_t r[4];
    ldmatrix_x4(r, sB + n * LDS + kk + ((lane / 8) % 2) * 8);
    b[2 * jp][0] = r[0];
    b[2 * jp][1] = r[1];
    b[2 * jp + 1][0] = r[2];
    b[2 * jp + 1][1] = r[3];
  }
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NI; ++j) mma_16816(acc[i][j], a[i], b[j]);
}

__device__ __forceinline__ void zero_acc(Acc &acc) {
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NI; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
}

// 누적기를 C에 바로 쓴다. d0,d1은 같은 행의 이웃 열이라 float2 하나로 쓴다.
__device__ __forceinline__ void store_acc(const Acc &acc, float *C, int ldc, int row0, int col0,
                                          int lane) {
  const int g = lane / 4, t = lane % 4;
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NI; ++j) {
      float *p = C + size_t(row0 + i * 16 + g) * ldc + col0 + j * 8 + 2 * t;
      *reinterpret_cast<float2 *>(p) = make_float2(acc[i][j][0], acc[i][j][1]);
      *reinterpret_cast<float2 *>(p + 8 * size_t(ldc)) = make_float2(acc[i][j][2], acc[i][j][3]);
    }
}

}  // namespace tc
