// CUTLASS 예제 2: CuTe로 직접 쓰는 Tensor Core GEMM
//
// CuTe는 CUTLASS 3.x의 바탕이 되는 layout 대수 라이브러리다. kernels/ 06~08에서 손으로 계산한
// 인덱스(스레드 → 16B 조각, lane → fragment 원소, XOR swizzle)를 Layout 객체로 선언하고,
// copy()와 gemm()이 그 Layout을 따라 PTX(cp.async, ldmatrix, mma.sync)를 생성한다.
//
//   Layout / Swizzle    → SMEM 배치와 bank 충돌 회피 (06의 padding 대신 XOR swizzle)
//   TiledCopy (G2S)     → 01 Coalescing: 스레드마다 연속 16B를 읽도록 스레드·값 배치를 지정
//   TiledMMA            → 06 Tensor Core MMA + 03 warp 타일 (2x4 warps, warp마다 16x8 atom 반복)
//   S2R copy atom LDSM  → ldmatrix.x4
//   k 파이프라인         → 08 cp.async multistage (sm_80) / 동기 복사 (sm_75)
//                         + 07 fragment double buffering (k_block+1을 미리 ldmatrix)
//
// examples/cute/tutorial/sgemm_sm80.cu 를 FP32 누적·FP32 출력으로 바꾸고, sm_75 구성을 추가했다.
//
//   make cutlass && ./build/cute_gemm [M N K]

#include <cute/tensor.hpp>

#include "../gemm_harness.cuh"

using namespace cute;

template <class Config>
__global__ void __launch_bounds__(Config::kThreads)
    cute_gemm_kernel(int M, int N, int K, const half_t *A, const half_t *B, float *C) {
  using TiledMma = typename Config::TiledMma;
  using SmemLayoutA = typename Config::SmemLayoutA;
  using SmemLayoutB = typename Config::SmemLayoutB;
  typename Config::G2SCopy g2s;
  TiledMma mma;
  typename Config::CtaTiler cta_tiler;

  // 전체 텐서: (M,K) (N,K) (M,N). A, B는 K가 연속, C는 N이 연속.
  Tensor mA = make_tensor(make_gmem_ptr(A), make_shape(M, K), make_stride(K, Int<1>{}));
  Tensor mB = make_tensor(make_gmem_ptr(B), make_shape(N, K), make_stride(K, Int<1>{}));
  Tensor mC = make_tensor(make_gmem_ptr(C), make_shape(M, N), make_stride(N, Int<1>{}));

  // 이 블록의 타일: gA (BM,BK,k), gB (BN,BK,k), gC (BM,BN)
  auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);
  Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X, _1>{});
  Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step<X, _1, _1>{});
  Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1, _1, X>{});

  extern __shared__ __align__(128) char smem_buf[];
  half_t *smem_a = reinterpret_cast<half_t *>(smem_buf);
  half_t *smem_b = smem_a + cosize(SmemLayoutA{});
  Tensor sA = make_tensor(make_smem_ptr(smem_a), SmemLayoutA{});  // (BM,BK,PIPE)
  Tensor sB = make_tensor(make_smem_ptr(smem_b), SmemLayoutB{});  // (BN,BK,PIPE)

  // global -> SMEM 복사 분할: 각 스레드가 맡는 조각
  ThrCopy thr_g2s = g2s.get_slice(threadIdx.x);
  Tensor tAgA = thr_g2s.partition_S(gA);  // (CPY,CPY_M,CPY_K,k)
  Tensor tAsA = thr_g2s.partition_D(sA);  // (CPY,CPY_M,CPY_K,PIPE)
  Tensor tBgB = thr_g2s.partition_S(gB);
  Tensor tBsB = thr_g2s.partition_D(sB);

  constexpr int PIPE = Config::kStages;
  int k_tile_count = size<3>(tAgA);
  int k_tile_next = 0;

  // prologue: PIPE-1개 타일을 미리 요청
  CUTE_UNROLL
  for (int p = 0; p < PIPE - 1; ++p) {
    copy(g2s, tAgA(_, _, _, k_tile_next), tAsA(_, _, _, p));
    copy(g2s, tBgB(_, _, _, k_tile_next), tBsB(_, _, _, p));
    cute::cp_async_fence();  // sm_80: commit_group, sm_75: 아무 일도 하지 않음
    --k_tile_count;
    if (k_tile_count > 0) ++k_tile_next;
  }

  // MMA 분할: 각 스레드의 fragment와 누적기
  ThrMMA thr_mma = mma.get_slice(threadIdx.x);
  Tensor tCgC = thr_mma.partition_C(gC);                  // (MMA,MMA_M,MMA_N)
  Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, 0));  // (MMA,MMA_M,MMA_K)
  Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, 0));  // (MMA,MMA_N,MMA_K)
  Tensor tCrC = thr_mma.make_fragment_C(tCgC);            // float 누적기
  clear(tCrC);

  // SMEM -> 레지스터: ldmatrix를 TiledMMA의 fragment 배치에 맞춰 분할
  auto s2r_a = make_tiled_copy_A(typename Config::S2RAtom{}, mma);
  auto s2r_b = make_tiled_copy_B(typename Config::S2RAtom{}, mma);
  ThrCopy thr_s2r_a = s2r_a.get_slice(threadIdx.x);
  ThrCopy thr_s2r_b = s2r_b.get_slice(threadIdx.x);
  Tensor tXsA = thr_s2r_a.partition_S(sA);  // (CPY,MMA_M,MMA_K,PIPE)
  Tensor tXrA = thr_s2r_a.retile_D(tCrA);
  Tensor tXsB = thr_s2r_b.partition_S(sB);
  Tensor tXrB = thr_s2r_b.retile_D(tCrB);

  int pipe_read = 0, pipe_write = PIPE - 1;
  Tensor tXsA_p = tXsA(_, _, _, pipe_read);
  Tensor tXsB_p = tXsB(_, _, _, pipe_read);
  constexpr int K_BLOCK_MAX = size<2>(decltype(tCrA){});

  cute::cp_async_wait<PIPE - 2>();
  __syncthreads();
  copy(s2r_a, tXsA_p(_, _, Int<0>{}), tXrA(_, _, Int<0>{}));
  copy(s2r_b, tXsB_p(_, _, Int<0>{}), tXrB(_, _, Int<0>{}));

  CUTE_NO_UNROLL
  while (k_tile_count > -(PIPE - 1)) {
    CUTE_UNROLL
    for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
      if (k_block == K_BLOCK_MAX - 1) {
        // 다음 SMEM stage로 넘어가기 전: 해당 stage 도착 대기 + 모든 스레드 동기화
        tXsA_p = tXsA(_, _, _, pipe_read);
        tXsB_p = tXsB(_, _, _, pipe_read);
        cute::cp_async_wait<PIPE - 2>();
        __syncthreads();
      }
      // fragment double buffering: k_block+1을 먼저 ldmatrix
      auto k_next = (k_block + 1) % K_BLOCK_MAX;
      copy(s2r_a, tXsA_p(_, _, k_next), tXrA(_, _, k_next));
      copy(s2r_b, tXsB_p(_, _, k_next), tXrB(_, _, k_next));
      if (k_block == 0) {
        // 다음 global 타일을 비어 있는 stage로 요청
        copy(g2s, tAgA(_, _, _, k_tile_next), tAsA(_, _, _, pipe_write));
        copy(g2s, tBgB(_, _, _, k_tile_next), tBsB(_, _, _, pipe_write));
        cute::cp_async_fence();
        --k_tile_count;
        if (k_tile_count > 0) ++k_tile_next;
        pipe_write = pipe_read;
        pipe_read = (pipe_read == PIPE - 1) ? 0 : pipe_read + 1;
      }
      gemm(mma, tCrA(_, _, k_block), tCrB(_, _, k_block), tCrC);  // mma.sync
    }
  }
  copy(tCrC, tCgC);  // 누적기 → C (beta = 0)
}

// ---------------- 구성 ----------------
// sm_80: m16n8k16, BK=64 (128B 행) + Swizzle<3,3,3>, cp.async 3-stage = 96 KB SMEM
struct ConfigSm80 {
  static constexpr int kThreads = 256, kStages = 3;
  using CtaTiler = Shape<_128, _128, _64>;
  using SwizzleAtom = decltype(composition(Swizzle<3, 3, 3>{},
                                           Layout<Shape<_8, _64>, Stride<_64, _1>>{}));
  using SmemLayoutA = decltype(tile_to_shape(SwizzleAtom{}, Shape<_128, _64, Int<kStages>>{}));
  using SmemLayoutB = SmemLayoutA;
  // 256 스레드 = 32행 x 8스레드(K 방향), 스레드마다 16B(8 half)
  using G2SCopy = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, half_t>{},
      Layout<Shape<_32, _8>, Stride<_8, _1>>{}, Layout<Shape<_1, _8>>{}));
  // 2x4 warps, 순열 타일 32x64x16: warp마다 N을 16으로 늘려 ldmatrix.x4 한 번에 B 두 조각을 읽는다
  using TiledMma = decltype(make_tiled_mma(SM80_16x8x16_F32F16F16F32_TN{},
                                           Layout<Shape<_2, _4>>{}, Tile<_32, _64, _16>{}));
  using S2RAtom = Copy_Atom<SM75_U32x4_LDSM_N, half_t>;
};

// sm_75: m16n8k8, BK=32 (64B 행) + Swizzle<2,3,3>, 레지스터 경유 2-stage = 32 KB SMEM
struct ConfigSm75 {
  static constexpr int kThreads = 256, kStages = 2;
  using CtaTiler = Shape<_128, _128, _32>;
  using SwizzleAtom = decltype(composition(Swizzle<2, 3, 3>{},
                                           Layout<Shape<_8, _32>, Stride<_32, _1>>{}));
  using SmemLayoutA = decltype(tile_to_shape(SwizzleAtom{}, Shape<_128, _32, Int<kStages>>{}));
  using SmemLayoutB = SmemLayoutA;
  using G2SCopy = decltype(make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>, half_t>{},
                                           Layout<Shape<_64, _4>, Stride<_4, _1>>{},
                                           Layout<Shape<_1, _8>>{}));
  using TiledMma = decltype(make_tiled_mma(SM75_16x8x8_F32F16F16F32_TN{},
                                           Layout<Shape<_2, _4>>{}, Tile<_32, _64, _16>{}));
  using S2RAtom = Copy_Atom<SM75_U32x4_LDSM_N, half_t>;
};

template <class Config> void run(const char *name, harness::HgemmProblem &p) {
  constexpr int smem = int(sizeof(half_t)) *
                       (cosize_v<typename Config::SmemLayoutA> + cosize_v<typename Config::SmemLayoutB>);
  auto kernel = cute_gemm_kernel<Config>;
  CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  constexpr int BM = size<0>(typename Config::CtaTiler{});
  constexpr int BN = size<1>(typename Config::CtaTiler{});
  constexpr int BK = size<2>(typename Config::CtaTiler{});
  if (!harness::divisible(p.M, p.N, p.K, BM, BN, BK)) return;
  print_kernel_resources(name, kernel, Config::kThreads, smem);
  harness::print_header();
  const auto *A = reinterpret_cast<const half_t *>(p.dA);
  const auto *B = reinterpret_cast<const half_t *>(p.dB);
  p.run(name, [&] {
    kernel<<<dim3(p.M / BM, p.N / BN), Config::kThreads, smem>>>(p.M, p.N, p.K, A, B, p.dC);
  });
}

int main(int argc, char **argv) {
  const int M = argc > 3 ? atoi(argv[1]) : 4096;
  const int N = argc > 3 ? atoi(argv[2]) : 4096;
  const int K = argc > 3 ? atoi(argv[3]) : 4096;
  printf("GPU: %s (sm_%d)\n", device_prop().name, device_cc());
  printf("CuTe GEMM, HGEMM C = A·B^T  M=%d N=%d K=%d\n", M, N, K);
  harness::HgemmProblem p(M, N, K);
  run<ConfigSm75>("CuTe sm75 (ldmatrix + mma 16x8x8)", p);
  if (device_cc() >= 80)
    run<ConfigSm80>("CuTe sm80 (cp.async 3-stage, 16x8x16)", p);
  else
    printf("    (sm80 cp.async 구성은 sm_80 이상에서만 실행)\n");
  return 0;
}
