# Term Project Plan: 2D 도면 기반 3D B-Rep 생성을 위한 VLM 강화학습

* **교과목:** 고급강화학습 (Reinforcement Learning) Term Project
* **하드웨어:** RTX A6000 (48GB). **실험 1개 = GPU 1장**, 여러 장은 실험별 독립 병렬 실행에만 사용 (공유 서버이므로 비어 있는 GPU 사용)
* **목표:** 2D 3면도 이미지와 프롬프트를 입력받은 오픈웨이트 VLM(`Qwen2.5-VL-3B-Instruct`)이 실행 가능한 CadQuery 코드를 생성하도록 강화학습(GRPO)을 적용하고, 정답 B-Rep과의 3D IoU를 극대화한다.

---

## 1. 문제 정의 (MDP & 알고리즘)

* **State ($s_t$):** 2D 3면도 이미지 + 프롬프트 + 현재까지 생성된 코드 토큰
* **Action ($a_t$):** 다음 코드 토큰 선택 (이산 행동 공간, Softmax Policy)
* **Transition:** 결정적 (생성 토큰을 시퀀스 뒤에 붙임). 종료 = EOS 또는 최대 길이
* **Reward ($R$):** 에피소드 종료 시 1회. 생성 코드를 격리 실행해 얻은 Solid와 정답 B-Rep의 비교 (실행 성공 여부, 3D IoU 기반)
* **Algorithm (GRPO):**
  * Critic 네트워크 없이 동일 입력에서 생성한 $G$개 응답의 평균 보상을 Baseline으로 사용: $A_i = (R_i - \text{mean}(R)) / \text{std}(R)$ (**REINFORCE with Baseline**).
  * 정책 비율 클리핑($\epsilon = 0.2$)과 Reference 모델 대비 KL 페널티($\beta$) 적용 (**PPO / Trust Region**).
  * LoRA를 쓰므로 Reference 모델 = Adapter를 끈 모델 (추가 메모리 없음). SFT에서 시작하는 2차 실험은 SFT 어댑터를 병합한 모델이 Reference.

---

## 2. 디렉토리 구조

```text
.
├── README.md
├── docs/
│   └── term_project_plan_vlm_rl_for_2d_to_3d_b_rep_generation.md
├── data/
│   ├── templates.py         # 형상 템플릿 5종 (파라미터 → CadQuery 코드 문자열)
│   ├── drawing.py           # HLR 기반 3각법 3면도 렌더링 + 치수 / NOTES
│   ├── generate_dataset.py  # 합성 B-Rep + 3면도 이미지 생성
│   ├── train/               # (.gitignore, 생성물)
│   └── test/                # (.gitignore, 생성물)
├── env/
│   ├── prompt.py            # 시스템 프롬프트 / 이미지 해상도 / 코드 블록 추출
│   ├── cad_executor.py      # subprocess 격리 실행 (타임아웃/메모리/크래시 방어)
│   ├── _cad_worker.py       # 서브프로세스 안에서 실행 + IoU 계산
│   └── reward.py            # Sparse / Shaped / Sharp Reward
├── tests/test_env.py        # 실행기 · 보상 단위 테스트
├── train/
│   ├── train_sft.py         # 정답 코드 50개 LoRA SFT (GRPO 시작점)
│   └── train_grpo.py        # 단일 GPU GRPO 학습 (TRL + LoRA + TensorBoard, --init_adapter)
├── eval/
│   ├── evaluate.py          # Test Set 정량 평가 (Base / RL 어댑터)
│   ├── plot_results.py      # 학습 곡선 / Test 막대 그래프 / 표
│   ├── visualize.py         # [2D 도면 | GT 3D | 모델별 3D] 비교 그림
│   ├── render3d.py          # Z-buffer CPU 렌더러 (CAD 뷰어 스타일 음영 + 모서리 선)
│   └── style.py             # 그림 공통 스타일 (모델별 고정 색)
├── scripts/
│   ├── run_experiments.sh   # 1차: Base에서 GRPO (GPU별 백그라운드 실행)
│   ├── run_sft_experiments.sh  # 2차: SFT → GRPO
│   └── eval_all.sh          # 학습 후 평가 + 그림 일괄 생성
└── outputs/                 # 어댑터 · 로그 · 평가 · 그림 (.gitignore)
```

---

## 3. 구현 단계

### Step 1. 환경 세팅
* conda env `26-2_rl` (Python 3.10, torch 2.14) 에 `transformers 5.20`, `trl 1.14.2`, `peft 0.21`, `accelerate`, `qwen-vl-utils`, `cadquery 2.7`, `trimesh`, `torchvision 0.29 (cu130)` 설치.
* `Qwen/Qwen2.5-VL-3B-Instruct` (`bf16`) 는 HF 캐시에 이미 있음 → 로드 및 추론 1회 확인.

### Step 2. 합성 데이터셋 생성 (`data/`)
* **형상 템플릿 5종 (정수 mm, 난이도 혼합):**

  | 템플릿 | 파라미터 | 난이도 |
  | :--- | :--- | :---: |
  | `Box` | W, D, H ∈ [10, 80] | 쉬움 |
  | `Cylinder` | Ø ∈ [10, 80], H ∈ [10, 80], 축 = Z 고정 | 쉬움 |
  | `BlockWithHole` | Box + 중앙 관통홀 Ø ≤ 0.6·min(W, D) | 중간 |
  | `LBracket` | L자 단면 (가로, 세로, 두께) × 폭 | 어려움 |
  | `Flange` | 원판 + 중앙홀 + 볼트홀 4/6개 (PCD) | 어려움 |

  쉬운 템플릿은 Base 모델 보상이 0이 되지 않게, 어려운 템플릿은 RL 향상 여지를 남기기 위함. (그룹 내 $G$개 보상이 모두 0이면 Advantage가 0이 되어 GRPO 그래디언트가 사라짐)
* **기존 데이터셋 대신 직접 생성하는 이유:** 기존 공개 데이터(CADExpert, CAD-Recode 등)는 형상이 복잡해 3B 모델 Zero-shot 보상이 거의 0이고, 형식 변환 비용이 큼. 이들 역시 CadQuery 코드를 절차적으로 생성해 만든 데이터이므로 같은 방식을 소규모 · 난이도 제어로 적용.
* **3면도 렌더링 (템플릿 무관 자동 생성, `data/drawing.py`):** OpenCASCADE HLR(Hidden Line Removal)로 Front(XZ) / Top(XY) / Right(YZ) 투영 → 3각법 배치(Top 위, Right 오른쪽). 원통 실루엣까지 그려지고 숨은선은 점선. 768×768 PNG.
* **치수는 숫자로 직접 표기:** Front 아래 W, Front 왼쪽 H, Top 왼쪽 D. 피처 치수(홀 Ø, 두께, 볼트홀 개수/PCD)는 NOTES 박스. 눈금 판독은 3B VLM에게 사실상 불가능하여 보상이 0 근처에 머무를 위험이 큼.
  * 검증: Qwen2.5-VL-3B에게 도면의 숫자를 받아쓰게 했을 때 치수 숫자 재현율 **99%** (이미지 토큰 ~484개 설정).
* **규모:** Train 500 / Test 100 (템플릿당 100 / 20, seed 0 / 1, Train과 파라미터 중복 없음). 각 샘플: `image.png`, `gt_code.py`, `gt.step`, `meta.json`. 생성 6초.
  * `python -m data.generate_dataset --split train --per_template 100 --seed 0`
  * `python -m data.generate_dataset --split test --per_template 20 --seed 1 --exclude data/train/index.jsonl`

### Step 3. 실행기 · 보상 모듈 (`env/`)
* **출력 포맷 고정 (`env/prompt.py`):** 시스템 프롬프트에 좌표계 규약(뷰 ↔ 평면 대응, 단위 mm) + 템플릿에 없는 도형의 CadQuery 1-shot 예시 포함. 응답의 ` ```python ` 블록을 추출하고, 최종 형상은 `result` 변수로 받음.
* **격리 실행 (`env/cad_executor.py`, `env/_cad_worker.py`):** 코드 실행 + IoU 계산을 subprocess 하나에서 수행 (`timeout=15s`, 메모리 8GB 제한, OpenCASCADE Segfault 방어). 여러 응답은 스레드 풀로 병렬 처리 (샘플당 ~3s, 32개 병렬 시 100개 9.5s). `result` 변수가 없으면 마지막 형상 변수를 사용.
* **3D IoU:** 비교 전 예측 · 정답 Solid를 각자의 BBox 중심이 원점이 되도록 **평행이동**(회전 · 크기는 그대로 평가) → 원점 규약 실수로 인한 0점 제거. B-Rep Boolean 교집합으로 정확 계산: $\text{IoU} = V_{A \cap B} / (V_A + V_B - V_{A \cap B})$. Boolean 실패 시 0 처리 (Voxel fallback 생략).
* **보상함수 3종:**
  * **Sparse Reward:** 유효 Solid 생성 시 `R = IoU` ($[0, 1]$), 실패 시 `0.0`.
  * **Shaped Reward (최대 `1.0`):** 문법 통과(`compile()`, `+0.10`) + 유효 Solid 생성(`+0.20`) + 부피 유사도 $\min(V_p, V_g) / \max(V_p, V_g)$ (`+0.15`) + BBox IoU(`+0.15`) + 3D IoU(`+0.40`).
  * **Sharp Reward (1차 실험 후 추가):** 문법(`+0.10`) + 유효 Solid(`+0.10`) + $0.80 \cdot \text{IoU}^3$. 원통 자리에 BBox 크기의 직육면체를 내면 IoU $= \pi/4$ 인데, Shaped에서는 0.88을 받지만 Sharp에서는 0.59 (정답 원통은 1.0).
* **단위 테스트 (`python -m tests.test_env`, 통과):** GT 코드 → IoU 1.0 / 평행이동 무관 / 높이 2배 → IoU 0.5 / 회전 시 감점 / 문법 · 런타임 오류, Solid 없음, `sys.exit`, Segfault, 무한루프 → 0점 처리. 전체 600개 GT 코드 IoU = 1.0 확인.

### Step 4. Baseline 평가
* `python -m eval.evaluate --name base` (Test 100개, Greedy, 80초).

  | 템플릿 | Valid | Mean IoU | Success@0.75 |
  | :--- | :---: | :---: | :---: |
  | 전체 | 0.53 | 0.119 | 0.02 |
  | Box | 0.55 | 0.147 | 0.05 |
  | Cylinder | 0.45 | 0.139 | 0.05 |
  | BlockWithHole | 0.75 | 0.259 | 0.00 |
  | LBracket | 0.90 | 0.048 | 0.00 |
  | Flange | 0.00 | 0.000 | 0.00 |

* **주요 실패 유형** (RL로 고칠 여지가 큰 것들):
  * 모듈 최상단 `return result` → SyntaxError (22%)
  * 치수 숫자는 읽지만 W/D/H 축 배정이 틀림 (예: GT 27×18×42 → 18×42×27)
  * 프롬프트 예시의 `.hole(8)`을 그대로 복사해 없는 구멍을 뚫음
  * 잘못된 API 인자 (`box()` 인자 누락, `union()` 인자 개수 등)
* 실행 성공률 53% > 20% 이므로 1차 실험은 **SFT 없이** Base에서 바로 GRPO. → 직육면체 편법으로 수렴하여 2차 실험에서 짧은 SFT를 추가 (Step 6).

### Step 5. 단일 GPU GRPO 학습 (`train/train_grpo.py`)
* **설정:** `Qwen2.5-VL-3B-Instruct` (`bf16`), `gradient_checkpointing=True`, LoRA(`r=16`, `alpha=32`, 언어모델 Linear만, 비전 인코더 고정), Group Size $G = 4$, 스텝당 32 응답(= 프롬프트 8개), `max_completion_length = 384`, `temperature = 1.0`, `lr = 3e-5` (warmup 5), `epsilon = 0.2`, KL $\beta = 0.04$, `loss_type = "grpo"`, 그룹 내 std 정규화, 이미지 토큰 ~484개.
* **PPO 클리핑이 실제로 작동하도록:** 한 번 생성한 롤아웃(64 응답)을 옵티마이저 2 스텝에 나눠 사용 (`steps_per_generation = 2 × grad_accum`). 두 번째 스텝은 Off-policy → ratio 클리핑 의미 있음. (1 롤아웃 = 1 스텝이면 ratio ≡ 1이라 클리핑이 무의미)
* **구현:** `TRL 1.14` `GRPOTrainer` + 커스텀 reward function (실행기 호출, IoU · Valid율 · 템플릿별 IoU · 양쪽 보상을 TensorBoard에 함께 로깅). 생성은 HF `generate`.
* **스모크 테스트 통과:** 생성 → 보상 → KL → 업데이트 → 어댑터 저장 → 어댑터로 평가까지 동작 확인.
* **실측 비용 (A6000, 4개 실험 동시 실행):** 피크 할당 메모리 **19.4GB** (nvidia-smi 기준 ~24.5GB, 64개 동시 생성이 지배적). 스텝당 ~40~70s → 300 step 3.4~4.1시간, 200 step ~2.5시간.
* **스텝 수:** `max_steps = 300` + `--max_hours`로 시간 초과 시 저장 후 종료.
* **로깅 / 저장:** TensorBoard (`outputs/<run>/runs/`), 50 step마다 어댑터(126MB) 저장, 종료 시 `outputs/<run>/final`.

### Step 6. 실험 결과 (Test 100개, Greedy)

**1차: Base에서 바로 GRPO** (`scripts/run_experiments.sh`, GPU 4장 동시, 300 step)

| 실험 | Valid | Mean IoU | IoU≥0.75 | IoU≥0.9 | Box | Cylinder | Block+Hole | L-bracket | Flange |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (Zero-shot) | 0.53 | 0.119 | 0.02 | 0.01 | 0.15 | 0.14 | 0.26 | 0.05 | 0.00 |
| Exp1 Sparse | 1.00 | **0.747** | 0.65 | 0.39 | 1.00 | 0.785 | 0.99 | 0.27 | 0.69 |
| Exp2 Shaped | 0.96 | 0.726 | 0.65 | 0.39 | 1.00 | 0.785 | 0.99 | 0.19 | 0.66 |
| Exp3 Shaped, β=0 | 1.00 | 0.724 | 0.60 | 0.32 | 1.00 | 0.785 | 0.92 | 0.26 | 0.65 |
| Exp4 Shaped, G=8 | 0.73 | 0.636 | 0.63 | 0.39 | 1.00 | 0.785 | 0.99 | 0.01 | 0.39 |
| Exp5 Sharp (100 step) | 0.99 | 0.718 | 0.59 | 0.37 | 1.00 | 0.779 | 0.95 | 0.27 | 0.59 |

* **배운 것:** 치수 판독과 축 배정. Box IoU 0.15 → **1.00**, 실행 성공률 0.53 → 1.00. 구멍 뚫기(프롬프트 예시에 있던 동작)도 강화되어 Block+Hole 0.99.
* **Reward Hacking: 모든 실험이 "도면의 전체 치수로 만든 직육면체" 하나로 수렴.** Test 100개 출력이 모두 `box(W, D, H)`에 일부 `hole`을 더한 형태 (`circle` · `polyline` 0회). Cylinder IoU가 정확히 $\pi/4 = 0.785$, L-bracket은 L 단면 / BBox 면적비(~0.27).
  * ~75 step 안에 정책 엔트로피 0.5 → 0.05 이하 (β=0은 0.002), 응답 길이 → 36~70 토큰, 그룹 내 보상이 모두 같은 비율 0.2 → 0.5~0.98 (Advantage = 0 → 학습 신호 소멸).
* **원인 1, 보상 지형:** BBox 직육면체는 원통에서 IoU 0.785, Shaped 보상 0.88을 받는 강한 Local Optimum.
* **원인 2, 탐색 (더 근본적):** Base 정책은 원통 코드를 거의 샘플링하지 못함 (Test 원통 도면 20개 중 `circle` 시도 15회, 그중 11회 실행 실패, 나머지도 직육면체와 결합), L 단면(`polyline`) 코드는 0회. GRPO는 **샘플링된 행동 중 상대적으로 나은 것을 강화**할 뿐이라 정답이 정책의 지지집합 밖이면 찾을 수 없음.
  * 근거: 보상을 Sharp($\text{IoU}^3$)로 바꾼 Exp5도 같은 직육면체로 수렴 (Cylinder 0.779). 보상 스케일만으로는 해결 불가.
* **Ablation:** KL $\beta = 0$ 은 수렴 양상에 차이 없음 (β=0.04에서도 KL ~0.2로 작음). $G = 8$ 은 학습 후반 같은 줄을 반복하는 퇴화 출력이 생겨 Valid 0.73.

**2차: SFT → GRPO** (`scripts/run_sft_experiments.sh`, 200 step)
* **SFT 시작점:** Train 정답 코드 템플릿당 10개(총 50개)로 LoRA SFT 2 epoch (36초, `train/train_sft.py`). 응답 부분만 학습. GRPO는 이 어댑터를 병합한 모델에서 새 LoRA로 시작 (KL Reference = SFT 모델).

| 실험 | Valid | Mean IoU | IoU≥0.75 | IoU≥0.9 | Box | Cylinder | Block+Hole | L-bracket | Flange |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SFT (50 demos) | 0.99 | 0.653 | 0.51 | 0.42 | 0.87 | 0.95 | 0.78 | 0.19 | 0.48 |
| **Exp7 SFT → Shaped** | 1.00 | **0.802** | **0.78** | **0.57** | 1.00 | **1.00** | 0.92 | 0.26 | **0.83** |
| Exp6 SFT → Sharp | 1.00 | 0.794 | 0.77 | 0.56 | 0.96 | 1.00 | 0.92 | 0.26 | 0.83 |
| Exp8 SFT → Sparse | 1.00 | 0.771 | 0.75 | 0.54 | 0.91 | 1.00 | 0.88 | 0.26 | 0.80 |
| Exp9 SFT → Sharp, T=1.3 | 1.00 | 0.802 | 0.78 | 0.57 | 1.00 | 1.00 | 0.92 | 0.26 | 0.83 |

* **SFT 대비 GRPO 효과:** Mean IoU 0.653 → 0.802, IoU≥0.9 0.42 → 0.57. Flange 0.48 → 0.83, Box 0.87 → 1.00 (치수 판독 개선). 원통을 실제 원통으로 생성 (1차의 0.785 → 1.00).
* **IoU≥0.9 (거의 정확) 지표로 보면 차이가 분명:** 1차 GRPO 0.39 vs SFT → GRPO 0.57. IoU≥0.75 기준은 원통 자리의 직육면체(0.785)도 성공으로 세므로 편법을 가려내지 못함.
* **보상 종류 차이는 작음** (0.77~0.80, Test 100개라 유의하다고 보기 어려움). 시작 정책이 보상 설계보다 결과를 크게 좌우.
* **남은 편법, 구멍 생략:** SFT 모델부터 `hole` 0회이고 GRPO 후에도 0회. Block+Hole은 구멍 없는 직육면체(0.92), Flange는 구멍 없는 원판(0.83). 구멍 부피가 작아 IoU 손해가 5~15%뿐이라, 3D IoU 보상은 작은 내부 피처를 거의 구분하지 못함.
* **한계:** L-bracket은 모든 실험에서 직육면체(0.26)로 남음. SFT 정책의 L 출력이 대부분 직육면체이거나 좌표가 틀린 polyline이고, SFT 후 엔트로피가 0.085로 낮아 GRPO 중 곧 0.005로 붕괴 (그룹 내 보상 동일 비율 ~0.95). Temperature 1.3(Exp9)도 결과가 같음. 
* **향후 과제:** L 단면 시연 확대 / 템플릿별 커리큘럼, 엔트로피 보너스 · 더 큰 $G$ 로 탐색 유지, 피처 단위 부분 보상 (구멍 수, 단면 형상 일치 등).

### Step 7. 평가 및 시각화 (`eval/`)
* **정량 지표:** `Valid Rate`, `Mean 3D IoU`, `Success Rate (IoU ≥ 0.5 / 0.75 / 0.9)`, 템플릿별 Mean IoU, `Avg Completion Tokens`.
* **결과 그림 (`outputs/figures/`, `scripts/eval_all.sh <gpu>`로 일괄 생성):**
  * `training_curves.png`: 학습 중 Mean IoU / 원통 IoU ($\pi/4$ 기준선) / Valid율 / 엔트로피 (1차 Sparse · Shaped · Sharp vs 2차 SFT → Shaped)
  * `test_metrics.png`, `test_iou_per_template.png`: Base / GRPO / SFT / SFT → GRPO 비교 막대
  * `qualitative_main.png`: [도면 | 정답 | GRPO | SFT | SFT → GRPO] 3D (원통 · 플랜지 · 구멍 블록 · L-bracket)
  * `test_table.md`: 전체 실험 표
