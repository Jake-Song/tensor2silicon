// CUTLASS 예제 1: CUTLASS 2.x device API (cutlass::gemm::device::Gemm)
//
// 템플릿 인자 하나하나가 kernels/의 최적화 기법에 대응한다.
//
//   OpClassTensorOp                     → 06 Tensor Core MMA
//   ThreadblockShape 128x128x32         → 02 Shared Memory Tiling (블록 타일)
//   WarpShape 64x64x32                  → 03 Register Optimization (warp가 레지스터에 누적하는 타일)
//   InstructionShape 16x8x8 / 16x8x16   → 06 mma.sync 명령 모양 (Turing / Ampere)
//   Stages = 2 (Sm75)                   → 07 Double Buffering
//   Stages = 3, 4 (Sm80)                → 08 cp.async multistage pipeline
//   ThreadblockSwizzle<8>               → 블록 실행 순서를 바꿔 L2 재사용을 늘린다 (10 확장 방향)
//   AlignmentA/B = 8 half (128bit)      → 01 Coalescing, 16B 벡터 load
//   SMEM 배치                            → CUTLASS가 XOR swizzle을 골라 ldmatrix bank 충돌을 없앤다
//
// 레이아웃: A RowMajor [M,K], B ColumnMajor [K,N] (= row-major [N,K]), C RowMajor [M,N].
// kernels/의 HGEMM(C = A·B^T, B는 [N,K])과 같은 메모리 배치라 같은 하네스로 검사한다.
//
//   make cutlass && ./build/cutlass_device_gemm [M N K]

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>

#include "../gemm_harness.cuh"

using ElementA = cutlass::half_t;
using ElementB = cutlass::half_t;
using ElementC = float;
using ElementAcc = float;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;
// 에필로그: D = alpha * acc + beta * C, float4(128bit) 단위로 쓴다
using Epilogue = cutlass::epilogue::thread::LinearCombination<ElementC, 128 / 32, ElementAcc, ElementAcc>;

// Turing (sm_75): mma.sync m16n8k8, SMEM 2-stage (레지스터 경유 double buffering)
using GemmSm75 = cutlass::gemm::device::Gemm<
    ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, ElementAcc,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<128, 128, 32>,  // ThreadblockShape
    cutlass::gemm::GemmShape<64, 64, 32>,    // WarpShape → 2x2 warps = 128 스레드
    cutlass::gemm::GemmShape<16, 8, 8>,      // InstructionShape
    Epilogue, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>,
    2>;  // Stages

// 위와 같고 블록 실행 순서만 8개 단위로 묶는다 (L2 재사용)
using GemmSm75Swizzle = cutlass::gemm::device::Gemm<
    ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, ElementAcc,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75, cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 8>, Epilogue,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, 2>;

// Ampere (sm_80+): mma.sync m16n8k16, cp.async multistage
template <int Stages>
using GemmSm80 = cutlass::gemm::device::Gemm<
    ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, ElementAcc,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>, Epilogue,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, Stages>;

static void check(cutlass::Status s, const char *what) {
  if (s != cutlass::Status::kSuccess) {
    fprintf(stderr, "%s: %s\n", what, cutlassGetStatusString(s));
    exit(1);
  }
}

template <class Gemm> void run(const char *name, harness::HgemmProblem &p) {
  const auto *A = reinterpret_cast<const ElementA *>(p.dA);
  const auto *B = reinterpret_cast<const ElementB *>(p.dB);
  typename Gemm::Arguments args({p.M, p.N, p.K},  // problem size
                                {A, p.K},         // A, lda
                                {B, p.K},         // B (column-major [K,N]), ldb
                                {p.dC, p.N},      // C (beta=0이라 읽지 않는다)
                                {p.dC, p.N},      // D
                                {1.0f, 0.0f});    // alpha, beta
  Gemm gemm;
  check(gemm.can_implement(args), name);
  // 이 구성은 workspace가 필요 없다 (split-K serial 등에서만 사용)
  check(gemm.initialize(args, nullptr), name);
  p.run(name, [&] { check(gemm.run(), name); });
}

int main(int argc, char **argv) {
  const int M = argc > 3 ? atoi(argv[1]) : 4096;
  const int N = argc > 3 ? atoi(argv[2]) : 4096;
  const int K = argc > 3 ? atoi(argv[3]) : 4096;
  printf("GPU: %s (sm_%d)\n", device_prop().name, device_cc());
  printf("CUTLASS device::Gemm, HGEMM C = A·B^T  M=%d N=%d K=%d\n", M, N, K);
  harness::HgemmProblem p(M, N, K);
  harness::print_header();
  run<GemmSm75>("Sm75 TensorOp 2-stage", p);
  run<GemmSm75Swizzle>("Sm75 TensorOp 2-stage + swizzle<8>", p);
  if (device_cc() >= 80) {
    run<GemmSm80<3>>("Sm80 TensorOp cp.async 3-stage", p);
    run<GemmSm80<4>>("Sm80 TensorOp cp.async 4-stage", p);
  } else {
    printf("    (Sm80 cp.async 구성은 sm_80 이상에서만 실행)\n");
  }
  return 0;
}
