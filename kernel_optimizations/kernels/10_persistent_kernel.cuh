#pragma once
// 10. Persistent Kernel
//
// 보통 커널은 출력 타일마다 블록 하나를 띄운다. 블록이 끝나면 하드웨어가 다음 블록을 올리고,
// 새 블록은 prologue(첫 타일 load → 대기)부터 다시 시작한다. K가 작으면 타일당 k 반복이 적어서
// 이 파이프라인 채우기·비우기 비용과 블록 교체 비용의 비중이 커진다.
//
// persistent kernel은 SM이 동시에 실행할 수 있는 만큼만 블록을 띄우고 (grid = SM 수 x SM당 블록 수),
// 각 블록이 루프를 돌며 타일을 여러 개 처리한다.
//   tile = blockIdx.x, blockIdx.x + gridDim.x, ...   (정적 round-robin 스케줄)
// 이 구현은 (tile, kt) 반복 공간을 하나로 이어서 double buffering을 타일 경계 너머까지 유지한다.
// 현재 타일의 마지막 k 슬라이스를 계산하는 동안 다음 타일의 첫 k 슬라이스를 이미 load하고 있다.
// epilogue는 레지스터에서 global로 바로 쓰므로 SMEM 파이프라인과 충돌하지 않는다.
//
// 확장 방향: 타일 순서를 그룹 단위로 바꿔 L2 재사용 높이기, atomic 카운터로 동적 스케줄,
// Stream-K(K 방향까지 나눠 마지막 wave의 빈 SM 없애기), Hopper에서 epilogue와 다음 타일
// mainloop를 서로 다른 warp group이 겹쳐 실행하기 (CUTLASS의 persistent ping-pong).

#include "09_warp_specialization.cuh"

namespace persistent {

__global__ void __launch_bounds__(tc::THREADS)
    hgemm_persistent(int M, int N, int K, const half *A, const half *B, float *C) {
  using namespace tc;
  __shared__ __align__(16) half smem[2][STAGE_ELEMS];
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int warp_m = warp / 4, warp_n = warp % 4;
  const int tiles_n = N / BN, num_tiles = (M / BM) * tiles_n;
  const int KT = K / BK;

  int tile = blockIdx.x;
  if (tile >= num_tiles) return;
  // 07의 grid와 같은 순서(n이 빠르게 변함)로 타일을 방문한다.
  auto tile_A = [&](int t) { return A + size_t(t / tiles_n) * BM * K; };
  auto tile_B = [&](int t) { return B + size_t(t % tiles_n) * BN * K; };

  uint4 ra[CHUNKS / THREADS], rb[CHUNKS / THREADS];
  load_tile_regs<THREADS>(ra, tile_A(tile), K, tid);
  load_tile_regs<THREADS>(rb, tile_B(tile), K, tid);
  store_tile_smem<THREADS>(smem[0], ra, tid);
  store_tile_smem<THREADS>(smem[0] + TILE_ELEMS, rb, tid);
  __syncthreads();

  Acc acc;
  zero_acc(acc);
  int kt = 0, buf = 0;
  for (;;) {
    // 다음 (tile, kt): 타일의 마지막 k 슬라이스 다음은 다음 타일의 첫 k 슬라이스
    int next_kt = kt + 1, next_tile = tile;
    if (next_kt == KT) {
      next_kt = 0;
      next_tile = tile + gridDim.x;
    }
    const bool has_next = next_tile < num_tiles;
    if (has_next) {
      load_tile_regs<THREADS>(ra, tile_A(next_tile) + next_kt * BK, K, tid);
      load_tile_regs<THREADS>(rb, tile_B(next_tile) + next_kt * BK, K, tid);
    }
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16)
      warp_mma_k16(acc, smem[buf], smem[buf] + TILE_ELEMS, warp_m, warp_n, kk, lane);

    if (kt == KT - 1) {  // 타일 완료: epilogue 후 누적기 초기화
      store_acc(acc, C, N, (tile / tiles_n) * BM + warp_m * WM, (tile % tiles_n) * BN + warp_n * WN,
                lane);
      zero_acc(acc);
    }
    if (!has_next) break;
    store_tile_smem<THREADS>(smem[buf ^ 1], ra, tid);
    store_tile_smem<THREADS>(smem[buf ^ 1] + TILE_ELEMS, rb, tid);
    __syncthreads();
    buf ^= 1;
    tile = next_tile;
    kt = next_kt;
  }
}

inline int persistent_grid(int num_tiles) {
  int blocks_per_sm = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, hgemm_persistent,
                                                           tc::THREADS, 0));
  const int g = sm_count() * blocks_per_sm;
  return g < num_tiles ? g : num_tiles;
}

inline void launch(const harness::HgemmProblem &p) {
  const int num_tiles = (p.M / tc::BM) * (p.N / tc::BN);
  hgemm_persistent<<<persistent_grid(num_tiles), tc::THREADS>>>(p.M, p.N, p.K, p.dA, p.dB, p.dC);
}

inline void demo(const Options &opt) {
  printf("\n[10] Persistent Kernel (grid = SM 수 x SM당 블록 수, 타일 경계를 넘는 prefetch)\n");
  if (!require_cc(75, "mma.sync f16")) return;
  // 기본: K가 작아 타일당 k 반복이 적은 경우와 큰 정방 행렬을 함께 본다.
  struct Shape { int M, N, K; };
  std::vector<Shape> shapes;
  if (opt.M || opt.N || opt.K)
    shapes.push_back({opt.pick(opt.M, 4096), opt.pick(opt.N, 4096), opt.pick(opt.K, 4096)});
  else
    shapes = {{4096, 4096, 128}, {4096, 4096, 512}, {4096, 4096, 4096}};

  for (const auto &s : shapes) {
    if (!harness::divisible(s.M, s.N, s.K, tc::BM, tc::BN, tc::BK)) continue;
    Options o;
    o.M = s.M, o.N = s.N, o.K = s.K;
    auto &p = tensor_core::hgemm_problem(o);
    const int num_tiles = (p.M / tc::BM) * (p.N / tc::BN);
    printf("  HGEMM M=%d N=%d K=%d  tiles=%d  persistent grid=%d\n", p.M, p.N, p.K, num_tiles,
           persistent_grid(num_tiles));
    harness::print_header();
    p.run("one block per tile (07)", [&] { double_buffering::launch(p); });
    p.run("persistent", [&] { launch(p); });
  }
}

}  // namespace persistent
