# Triton 코드에서 H100 GPU 구조까지 — 20분 발표 초안

> 구성: Triton 기초와 행렬곱을 아는 청중, **20분, 본편 13장 + 참고 자료 1장**. 질의응답은 별도다.
> 흐름: **타일링 입문 → Triton 코드·타일 예시 → 퓨전 입문·예시 → Triton swizzling → program·실행 설정 → Triton 컴파일 파이프라인 → H100 전체 구조 → 자원과 정리**.
> `---`로 슬라이드를 구분한다. 인용문은 핵심 메시지이고, HTML 주석은 발표·전환·시각화 메모다.
> 하드웨어 기준은 **NVIDIA H100 SXM / Hopper, compute capability 9.0**. 타일·warp 설정은 설명용 예시이며 H100에서 새로 컴파일하거나 측정한 결과가 아니다.
> 문서 확인일: 2026-11-13. Swizzling의 입력 타일 수는 설명용 모델이다.

<!--
시간 배분 — 총 20분
- 01~04: 타일링 입문·Triton 코드·타일 예시, 5분 15초
- 05~06: 퓨전 입문·예시, 2분 15초
- 07~08: 프로그램 swizzling의 방법과 의의, 3분 45초
- 09: program·GROUP_SIZE_M·num_warps·num_stages, 2분
- 10: Triton 컴파일 파이프라인, 2분
- 11: H100 전체 구조, 1분 30초
- 12~13: 자원 한도·마무리 정리, 3분 15초
- 참고 자료: 발표 시간에 포함하지 않음

편집 방향
- 타일링과 퓨전은 각각 해당 예시 바로 앞에서 뜻과 의의를 소개한다.
- 이후 각 장은 코드 구조, 작업 분할, 입력 재사용, 연산 결합,
  ID 매핑과 L2 재사용, 실행 설정, 컴파일 단계, 칩 배치, 자원 한도,
  마지막 정리라는 서로 다른 역할을 맡는다.
- A는 파랑, B는 주황, 출력·중간값은 초록으로 유지한다.
-->

---

## 01. 타일링: 큰 계산을 작은 블록으로 나눠 처리하기

<!-- 발표 시간: 60초 · 누적 00:00–01:00 -->

> 타일링은 큰 행렬을 작은 블록인 **타일**로 나누어 계산하는 방법이다.

```text
큰 행렬 → 작은 타일들 → 타일 단위로 반복 계산
```

- **왜 나눌까?** Shared memory는 HBM보다 빠르지만 용량이 작다.
- **어떻게 쓸까?** 들어갈 크기의 입력 타일을 올리고, 여러 계산에 재사용한 뒤 다음 타일로 바꾼다.
- **무엇이 좋아질까?** 같은 값을 HBM에서 반복해서 읽는 일을 줄여 연산기에 데이터를 공급한다.

<!-- 그림: 큰 행렬을 격자로 나누고 타일 하나만 작은 온칩 저장 공간으로 옮기는 모습을 보여 준다. 전환: 이 타일 단위 계산이 Triton 코드에서 어떻게 표현되는지 보자. -->

---

## 02. Triton 커널에서 읽기 → 누적 → 쓰기를 찾는다

<!-- 발표 시간: 90초 · 누적 01:00–02:30 -->

> 이 계산의 데이터는 어디에 있고, 누가 처리할까?

```python
# Week7 커널의 공통 계산 구조. 포인터·마스크 계산은 생략.
accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)

for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
    a = tl.load(a_ptrs, mask=a_mask, other=0.0)
    b = tl.load(b_ptrs, mask=b_mask, other=0.0)
    accumulator = tl.dot(a, b, accumulator)
    a_ptrs += BLOCK_SIZE_K * stride_ak
    b_ptrs += BLOCK_SIZE_K * stride_bk

c = accumulator.to(tl.float16)
tl.store(c_ptrs, c, mask=c_mask)
```

- A·B 입력은 FP16, 중간 누적은 FP32, 출력은 FP16.
- `tl.load`와 `tl.dot`은 **타일 전체에 대한 연산**이다.

근거: [저장소의 원본 커널](artifacts/export_compile.py), [Triton 행렬곱 튜토리얼](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html).

<!-- 발표: 설명용 발췌다. a_mask/b_mask는 원본의 K 경계 조건을 짧게 이름 붙인 것이다. 전환: 이 코드가 맡는 출력 범위를 먼저 확인한다. -->

---

## 03. 프로그램 하나가 출력 타일 하나를 맡는다

<!-- 발표 시간: 75초 · 누적 02:30–03:45 -->

| 항목 | H100용 설명 설정 |
|---|---|
| 전체 계산 | `1024×1024 @ 1024×1024` |
| 출력 타일 `BM×BN` | `128×128` |
| K축 타일 폭 `BK` | `64` |
| 프로그램 수 | `(1024/128) × (1024/128) = 64` |

> 이 예시는 프로그램 하나가 CTA 하나로 실행되며, 서로 다른 출력 타일을 맡는다.

근거: [Triton Config](https://triton-lang.org/main/python-api/generated/triton.Config.html), [Triton MatMul](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html).

<!-- 그림: C를 8×8 타일로 나눈다. CTA cluster를 쓰지 않는 예시다. -->

---

## 04. 예시: 전체 입력 4 MiB를 타일 쌍 32 KiB씩 처리한다

<!-- 발표 시간: 90초 · 누적 03:45–05:15 -->

```text
HBM: 전체 A·B 입력 · FP16 합계 4 MiB
                  ↓ 필요한 부분만 옮기기
Shared memory: A[128×64] + B[64×128] · 타일 쌍 32 KiB
                  ↓ 같은 입력을 여러 곱셈에 재사용
행렬곱 → 레지스터의 acc[128×128]에 누적
                  ↑ 다음 K 타일을 올려 총 16단계 반복
```

출력 타일은 고정한 채 K축 입력을 바꾼다. 각 단계에서 A 원소는 128개 출력 열에, B 원소는 128개 출력 행에 재사용된다.

근거: [Triton 블록 행렬곱](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html), [Hopper shared memory](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#unified-shared-memory-l1-texture-cache).

<!-- 발표: 여기서는 shared memory를 사용하는 행렬곱 경로를 설명한다. 4 MiB는 두 입력 전체의 크기, 32 KiB는 한 K 단계의 A·B 타일 데이터 합계다. 실제 shared 할당에는 복수 버퍼·배치 등이 반영될 수 있다. 핵심은 쪼개는 것에 더해, HBM에서 가져온 값을 온칩에서 재사용하여 반복 읽기를 줄이는 것이다. 전환: 중간 합을 가까이 유지했으니, 다음 연산도 저장 전에 처리할 수 있을까? -->

---

## 05. 퓨전: 이어지는 연산을 한 커널로 묶어 처리하기

<!-- 발표 시간: 60초 · 누적 05:15–06:15 -->

> 퓨전은 여러 연산을 하나의 GPU 커널로 묶어, 중간 결과를 온칩에서 다음 연산에 바로 사용하는 방법이다.

```text
분리: 연산 A → HBM에 중간값 저장 → 다시 읽기 → 연산 B → 출력
결합: [연산 A → 온칩 중간값 → 연산 B] → 출력
```

- **왜 묶을까?** 커널이 나뉘면 중간값을 메모리에 저장하고 다시 읽는 비용이 생긴다.
- **어떻게 쓸까?** 레지스터 등 온칩에 있는 결과를 다음 연산에서 바로 사용한다.
- **무엇이 좋아질까?** 중간값의 HBM 왕복과 별도 커널 실행 비용을 줄인다.

<!-- 그림: 두 커널 사이의 중간값 저장·읽기를 지우고 하나의 상자로 합친다. 전환: 앞에서 계산한 MatMul의 누산 결과에 활성화를 바로 적용해 보자. -->

---

## 06. 예시: MatMul 결과에 활성화를 바로 적용한다

<!-- 발표 시간: 75초 · 누적 06:15–07:30 -->

```python
# 앞의 K 루프가 끝난 뒤, 출력 변환·저장 전에 추가
accumulator = leaky_relu(accumulator)
```

- 행렬곱의 FP32 누산 결과에 활성화 함수를 적용한다.
- 활성화까지 끝낸 결과를 FP16으로 변환해 저장한다.

> 앞의 MatMul 코드에서 출력 직전에 후처리를 넣는 것이 퓨전의 한 예다.

근거: [원본의 선택적 후처리](artifacts/export_compile.py), [Triton MatMul의 활성화 결합](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html).

<!-- 발표: leaky_relu는 원본의 tl.where(x >= 0, x, 0.01*x) 함수다. 전환: 연산 사이의 중간값 왕복을 줄였다. 이번에는 출력 타일들 사이의 입력 재사용을 높여 보자. -->

---

## 07. Triton swizzling의 방법: ID를 그룹 단위로 매핑한다

<!-- 발표 시간: 105초 · 누적 07:30–09:15 -->

> 프로그램 swizzling은 **프로그램 ID가 맡는 출력 타일 좌표를 재배열**하는 방법이다.

`GROUP_SIZE_M=2`라면:

1. 출력 타일의 행을 2개씩 묶는다.
2. 같은 열에서 두 행에 ID를 배정한 뒤, 다음 열로 이동한다.
3. 그룹의 모든 열을 배정하면 다음 두 행으로 넘어간다.

```python
# 출력 타일 4×4, GROUP_SIZE_M=2에 한정한 간단한 매핑
pid = tl.program_id(0)
pid_m = (pid // 8) * 2 + pid % 2
pid_n = (pid % 8) // 2
```

예: `pid 0, 1, 2, 3 → (0,0), (1,0), (0,1), (1,1)`.

근거: [Week7 그룹핑](README.md#②-프로그램-실행-순서와-l2-캐시grouped-ordering), [Triton 그룹 매핑](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html#l2-cache-optimizations).

<!-- 발표: 앞의 8×8 출력 grid 대신 4×4의 작은 예시로 매핑만 설명한다. 8은 그룹당 프로그램 수인 2행×4열이다. 일반 커널은 마지막 그룹의 행 수가 부족한 경우도 처리해야 하므로 원본의 group_size_m 계산을 사용한다. 전환: 왜 이웃한 ID들이 이런 모양의 출력 영역을 맡게 하는 걸까? -->

---

## 08. Swizzling의 의의: L2에서 입력을 다시 쓸 기회를 높인다

<!-- 발표 시간: 120초 · 누적 09:15–11:15 -->

각 칸은 출력 타일을 맡는 **프로그램 ID**다.

```text
행 우선 매핑             그룹 매핑 · GROUP_SIZE_M=2
 0  1  2  3               0  2  4  6
 4  5  6  7               1  3  5  7
 8  9 10 11               8 10 12 14
12 13 14 15               9 11 13 15
```

같은 K 구간에서 **ID 0~3이 맡은 출력**에 필요한 서로 다른 입력 타일:

| 매핑 | A 입력 | B 입력 | 합계 |
|---|---:|---:|---:|
| 행 우선: 한 행의 출력 4개 | 1 | 4 | 5 |
| 그룹: 2×2 영역의 출력 4개 | 2 | 2 | 4 |

> 좁은 출력 영역을 함께 다루면 A·B 입력이 겹치고, L2에서 퇴출되기 전에 다시 요청할 기회가 생긴다.

- 타일 크기·계산량·논리적 load 수는 유지하고, **입력 재사용 간격**을 바꾼다.
- L2 적중률을 높이면 HBM 재읽기와 데이터 공급 비용을 줄일 수 있다.

근거: [Triton L2 재사용](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html#l2-cache-optimizations), [Week7 입력 타일 수의 해석](README.md#②-프로그램-실행-순서와-l2-캐시grouped-ordering).

<!-- 발표: 5→4는 이 출력 4개에 필요한 고유 입력 타일 수이며 전체 HBM 트래픽이나 실행 시간이 20% 줄어든다는 뜻은 아니다. 실제 CTA 실행 순서는 GPU 스케줄러가 정한다. 이 매핑은 인접 ID의 데이터 재사용을 유도하며 실행 순서를 강제하지 않는다. 입력 전체가 L2에 들어가는 경우나 캐시 재사용이 전혀 없는 경우에는 전체 HBM 입력 트래픽 차이가 없을 수 있다. 전환: ID 매핑을 바꾸는 GROUP_SIZE_M을 다른 실행 설정과 함께 정리해 보자. -->

---

## 09. Program과 실행 설정: 서로 다른 네 가지 단위

<!-- 발표 시간: 120초 · 누적 11:15–13:15 -->

| 항목 | 의미 | 이번 예에서 읽는 법 |
|---|---|---|
| **program** | 커널의 실행 인스턴스 | 출력 타일 하나를 담당. `grid=(64,)`이면 총 64개 |
| **`GROUP_SIZE_M`** | ID 매핑에서 묶는 출력 타일 행 수 | `2`이면 두 행을 묶어 L2 재사용을 유도 |
| **`num_warps`** | 프로그램이 함께 사용하는 warp 수 | `4`이면 `4×32=128 threads`가 협력 |
| **`num_stages`** | K 루프의 소프트웨어 파이프라인 단계 수 | `3`이면 입력 준비와 계산을 겹치도록 컴파일러에 지정 |

```python
# 타일 크기 등 나머지 설정은 생략
config = triton.Config({"GROUP_SIZE_M": 2},
                       num_warps=4, num_stages=3)
grid = (64,)
```

> Program은 작업 단위, GROUP_SIZE_M은 작업 좌표 매핑, num_warps는 참여 스레드, num_stages는 루프 파이프라인을 정한다.

근거: [program_id](https://triton-lang.org/main/python-api/generated/triton.language.program_id.html), [Triton Config](https://triton-lang.org/main/python-api/generated/triton.Config.html), [MatMul 그룹 매핑](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html#l2-cache-optimizations).

<!-- 발표: program은 설정 키가 아니라 실행 인스턴스다. 이 덱은 num_ctas=1, 한 program=한 CTA=한 출력 타일인 커널을 상정한다. 프로그램 수는 grid가 정하지만 동시 상주 수는 자원과 스케줄링이 정한다. GROUP_SIZE_M은 작성자가 정의한 constexpr 인자이고, num_warps·num_stages는 Triton의 컴파일 설정이다. GROUP_SIZE_M=2가 program 2개를 뜻하지 않는다. 4×4 타일 예시에서는 그룹당 program이 2×4=8개다. num_stages=3은 program 3개나 정확히 shared 버퍼 3개를 뜻하지 않으며 실제 버퍼 구성은 컴파일 결과에 따라 달라진다. 이 장은 커널 실행 옵션의 num_stages를 설명하며 tl.range의 루프별 옵션과 구분한다. 전환: 이 코드와 설정을 H100이 실행할 수 있는 형태로 바꾸는 과정을 보자. -->

---

## 10. Triton 컴파일 파이프라인: 타일 코드에서 실행 파일로

<!-- 발표 시간: 120초 · 누적 13:15–15:15 -->

```text
Triton 코드 + constexpr 인자 + 컴파일 설정
          ↓ Python 구문 트리(AST) 분석
TTIR      타일 단위 load·dot·store와 제어 흐름
          ↓
TTGIR     스레드별 데이터 배치·shared memory·파이프라인 구체화
          ↓
LLVM IR   저수준 주소 계산·제어 흐름·GPU 연산으로 변환
          ↓
PTX       NVIDIA GPU의 가상 명령어 표현
          ↓ ptxas
CUBIN     H100용 기계어를 담은 실행 바이너리
          ↓ CUDA 런타임에서 로드·grid로 실행
H100 GPU
```

> 개발자가 정한 타일과 실행 설정을 컴파일러가 데이터 배치·명령·실행 파일로 구체화한다.

- `GROUP_SIZE_M` 등 constexpr 값은 특수화된 타일 좌표 계산에 반영된다.
- `num_warps`·`num_stages`는 GPU 배치와 루프 파이프라이닝에 영향을 준다.
- `grid`는 컴파일된 커널의 실행 인스턴스를 몇 개 배치할지 정한다.

근거: [Triton NVIDIA backend의 컴파일 단계](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/compiler.py), [TritonGPU 변환](https://github.com/triton-lang/triton/blob/main/include/triton/Conversion/TritonToTritonGPU/Passes.td).

<!-- 발표: NVIDIA backend의 개략도다. H100은 compute capability 9.0 대상이며 이 덱에서 새 컴파일 산출물을 수집한 것은 아니다. 첫 컴파일 뒤에는 캐시된 실행 파일을 재사용할 수 있다. 각 단계의 코드나 명령을 분석하기보다 추가되는 실행 정보만 설명한다. 전환: 이 실행 파일의 프로그램들이 H100의 SM에 어떻게 배치되는지 본다. -->

---

## 11. H100 전체: L2를 공유하는 여러 SM

<!-- 발표 시간: 90초 · 누적 15:15–16:45 -->

```text
                  H100의 연산 칩
        ┌──────────────────────────────┐
        │ SM 0     SM 1     ... SM n   │
        │ CTA들    CTA들        CTA들  │
        │             ↕                │
        │          L2 cache · 50 MB    │
        └─────────────┬────────────────┘
                      ↕
              HBM3 · 패키지 내 메모리
```

- 출력 타일을 맡은 프로그램들을 SM에 배치한다.
- SM 하나에 여러 CTA가 함께 상주할 수 있다.

> 프로그램 ID는 작업 좌표를 정하고, 실행할 SM은 GPU 스케줄러가 정한다.

근거: [NVIDIA Hopper 튜닝 가이드](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html).

<!-- 그림: 실제 die 배치나 SM 개수의 축척을 재현하지 않는 개념도. program_id가 특정 SM 번호에 고정되는 것처럼 그리지 않는다. 전환: 같은 SM에 여러 CTA를 함께 올리려면 각 CTA가 쓰는 온칩 자원을 따져야 한다. -->

---

## 12. 타일과 퓨전을 키우면 온칩 공간이 더 필요하다

<!-- 발표 시간: 105초 · 누적 16:45–18:30 -->

| 선택 | 더 필요한 저장 공간 |
|---|---|
| 큰 MatMul 타일 | 누산기 레지스터 |
| 입력 버퍼를 더 준비 | Shared memory |

> 온칩 공간은 한정돼 있어, 재사용·퓨전·동시 실행의 균형을 잡아야 한다.

- H100의 shared memory는 최대 **228 KB/SM**이며, CTA 하나의 최대는 **227 KB**다.
- 자원 사용이 커지면 같은 SM에 함께 상주할 프로그램 수가 줄 수 있다.
- 레지스터 spill은 값을 device memory에 내보내는 접근을 추가할 수 있다.

근거: [Hopper 자원 제한](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#occupancy).

<!-- 발표: NVIDIA 문서 표기 KB를 따른다. L1/shared 결합 용량 256 KB와 구분하며, 한 CTA가 자동으로 최대 용량을 얻는다는 뜻은 아니다. 전환: 이 자원 한도 안에서 지금까지의 선택이 무엇을 바꿨는지 한 장으로 정리한다. -->

---

## 13. 정리: 데이터를 가까이 두고, 이동을 줄인다

<!-- 발표 시간: 90초 · 누적 18:30–20:00 -->

| 오늘 본 선택 | GPU에서의 의미 |
|---|---|
| 타일링 | 입력을 작은 shared memory에 나누어 올리고 재사용 |
| 퓨전 | 온칩 중간값을 다음 연산에 바로 사용해 HBM 왕복 감소 |
| 프로그램 swizzling | 타일 좌표 매핑을 바꿔 L2 입력 재사용을 유도 |
| 실행 설정 | 참여 스레드와 파이프라인을 정하고 온칩 자원과 균형 |
| 컴파일 | 타일 코드와 설정을 GPU 데이터 배치·명령·실행 파일로 구체화 |

> 커널 최적화는 한정된 온칩 공간에서 데이터를 재사용하고, 연산기에 꾸준히 공급하는 설계다.

**작게 나누고 → 연산을 묶고 → 재사용에 맞춰 배치한다.**

근거: [Triton MatMul](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html), [실행 설정](https://triton-lang.org/main/python-api/generated/triton.Config.html), [NVIDIA backend](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/compiler.py).

<!-- 발표: 새 개념을 추가하지 않고 각 선택이 줄이려는 데이터 이동과 연결해 마무리한다. 타일링은 입력 재사용, 퓨전은 중간값 왕복, swizzling은 타일 간 재사용에 대응한다. -->

---

## 참고 자료. Week6·Week7 코드와 H100 구조

- [Week6: 블록·마스크·퓨전·측정](../week6/README.md), [Week6 실습 노트북](../notebooks/week6_triton.ipynb).
- [Week7: MatMul·L2 그룹핑](README.md), [공통 MatMul 소스](artifacts/export_compile.py). 이 소스의 계산 구조를 참고하며 기존 장치의 자원 기록을 H100 결과로 사용하지 않는다.
- [MatMul·L2 재사용](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html), [program_id](https://triton-lang.org/main/python-api/generated/triton.language.program_id.html), [Config](https://triton-lang.org/main/python-api/generated/triton.Config.html).
- [Triton NVIDIA backend](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/compiler.py), [TritonGPU 변환](https://github.com/triton-lang/triton/blob/main/include/triton/Conversion/TritonToTritonGPU/Passes.td).
- [NVIDIA Hopper 가이드: L2·shared memory·자원 제한](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html).

<!-- 발표 종료 후 참고용. 20분 본편은 코드 발췌와 구조 그림으로 설명하며 실시간 데모는 포함하지 않는다. -->
