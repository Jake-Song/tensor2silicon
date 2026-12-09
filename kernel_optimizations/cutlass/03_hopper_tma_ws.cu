// CUTLASS 예제 3: Hopper(sm_90a) TMA + warp-specialized + persistent GEMM (CUTLASS 3.x)
//
// CollectiveBuilder에 타입과 타일만 주면 CUTLASS가 Hopper 최적화를 모두 조립한다.
// kernels/ 9~11에서 손으로 구현한 기법과 Hopper 전용 기능의 대응:
//
//   mainloop: TMA로 A·B 타일을 SMEM에 복사 (11), mbarrier 파이프라인, SMEM 128B swizzle
//   wgmma: warpgroup(4 warp) 단위 MMA. SMEM의 A·B를 레지스터를 거치지 않고 직접 읽는다
//   KernelTmaWarpSpecializedCooperative:
//       producer warpgroup 1개(TMA 발행) + consumer warpgroup 2개가 같은 타일을 반씩 계산 (09, 11)
//       setmaxnreg로 producer 레지스터를 줄이고 consumer에 몰아준다 (03, 05)
//   KernelTmaWarpSpecializedPingpong:
//       consumer warpgroup 2개가 서로 다른 타일을 맡아, 한쪽의 epilogue와 다른 쪽의 mainloop가 겹친다
//   PersistentScheduler: grid = SM 수, 블록이 타일을 돌며 처리 (10)
//   ClusterShape 2x1x1: 이웃 블록 2개가 B 타일을 TMA multicast로 한 번만 읽어 나눠 받는다
//
// 이 파일은 sm_90a(H100/H200) 전용이다. 다른 GPU에서는 실행하지 않고 안내만 출력한다.
//
//   make build/hopper_tma_ws && ./build/hopper_tma_ws [M N K]

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/device_memory.h>
#include <cutlass/util/packed_stride.hpp>

#include "../gemm_harness.cuh"

using namespace cute;

using ElementA = cutlass::half_t;
using ElementB = cutlass::half_t;
using ElementC = float;
using ElementAcc = float;
using LayoutA = cutlass::layout::RowMajor;     // [M,K]
using LayoutB = cutlass::layout::ColumnMajor;  // [K,N] column-major = [N,K] row-major
using LayoutC = cutlass::layout::RowMajor;
constexpr int AlignA = 8, AlignB = 8, AlignC = 4;  // 16B 단위

template <class MainloopSchedule, class EpilogueSchedule, class TileShape, class ClusterShape>
struct HopperGemm {
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAcc, ElementAcc,
      ElementC, LayoutC, AlignC,  // C (beta=0이라 읽지 않는다)
      ElementC, LayoutC, AlignC,  // D
      EpilogueSchedule>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, ElementA, LayoutA, AlignA, ElementB,
      LayoutB, AlignB, ElementAcc, TileShape, ClusterShape,
      // epilogue가 쓰는 SMEM을 빼고 남는 만큼 stage를 자동으로 잡는다
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      MainloopSchedule>::CollectiveOp;

  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>,  // M,N,K,batch
                                                      CollectiveMainloop, CollectiveEpilogue,
                                                      cutlass::gemm::PersistentScheduler>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

using Cooperative = HopperGemm<cutlass::gemm::KernelTmaWarpSpecializedCooperative,
                               cutlass::epilogue::TmaWarpSpecializedCooperative,
                               Shape<_128, _128, _64>, Shape<_2, _1, _1>>::Gemm;
using Pingpong = HopperGemm<cutlass::gemm::KernelTmaWarpSpecializedPingpong,
                            cutlass::epilogue::TmaWarpSpecialized, Shape<_64, _128, _64>,
                            Shape<_2, _1, _1>>::Gemm;

template <class Gemm> void run(const char *name, harness::HgemmProblem &p) {
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  const auto sA = cutlass::make_cute_packed_stride(StrideA{}, make_shape(p.M, p.K, 1));
  const auto sB = cutlass::make_cute_packed_stride(StrideB{}, make_shape(p.N, p.K, 1));
  const auto sC = cutlass::make_cute_packed_stride(StrideC{}, make_shape(p.M, p.N, 1));
  const auto sD = cutlass::make_cute_packed_stride(StrideD{}, make_shape(p.M, p.N, 1));

  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {p.M, p.N, p.K, 1},
      {reinterpret_cast<const ElementA *>(p.dA), sA, reinterpret_cast<const ElementB *>(p.dB), sB},
      {{1.0f, 0.0f}, p.dC, sC, p.dC, sD},
      hw};

  Gemm gemm;
  auto check = [&](cutlass::Status s, const char *what) {
    if (s != cutlass::Status::kSuccess) {
      fprintf(stderr, "%s %s: %s\n", name, what, cutlassGetStatusString(s));
      exit(1);
    }
  };
  check(gemm.can_implement(args), "can_implement");
  cutlass::device_memory::allocation<uint8_t> workspace(Gemm::get_workspace_size(args));
  check(gemm.initialize(args, workspace.get()), "initialize");
  p.run(name, [&] { check(gemm.run(), "run"); });
}

int main(int argc, char **argv) {
  const int M = argc > 3 ? atoi(argv[1]) : 4096;
  const int N = argc > 3 ? atoi(argv[2]) : 4096;
  const int K = argc > 3 ? atoi(argv[3]) : 4096;
  printf("GPU: %s (sm_%d)\n", device_prop().name, device_cc());
  if (device_cc() != 90) {
    printf("  [SKIP] 이 예제는 sm_90a(H100/H200)용으로만 빌드됩니다\n");
    return 0;
  }
  printf("CUTLASS 3.x Hopper GEMM, HGEMM C = A·B^T  M=%d N=%d K=%d\n", M, N, K);
  harness::HgemmProblem p(M, N, K);
  harness::print_header();
  run<Cooperative>("TMA WS Cooperative 128x128x64 c2x1", p);
  run<Pingpong>("TMA WS Pingpong 64x128x64 c2x1", p);
  return 0;
}
