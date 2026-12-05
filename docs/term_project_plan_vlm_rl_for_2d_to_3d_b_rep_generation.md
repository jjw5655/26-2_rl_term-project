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
  * LoRA를 쓰므로 Reference 모델 = Adapter를 끈 Base 모델 (추가 메모리 없음).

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
│   └── reward.py            # Sparse / Shaped Reward
├── tests/test_env.py        # 실행기 · 보상 단위 테스트
├── train/
│   └── train_grpo.py        # 단일 GPU GRPO 학습 (TRL + LoRA + TensorBoard)
├── eval/
│   ├── evaluate.py          # Test Set 정량 평가 (Base / RL 어댑터)
│   ├── plot_results.py      # 학습 곡선 / Test 막대 그래프 / 표
│   ├── visualize.py         # [2D 도면 | GT 3D | Base 3D | RL 3D] 비교 렌더링
│   └── style.py             # 그림 공통 스타일 (모델별 고정 색)
├── scripts/
│   ├── run_experiments.sh   # GPU별 실험 백그라운드 실행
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
* **보상함수 2종:**
  * **Sparse Reward:** 유효 Solid 생성 시 `R = IoU` ($[0, 1]$), 실패 시 `0.0`.
  * **Shaped Reward (최대 `1.0`):** 문법 통과(`compile()`, `+0.10`) + 유효 Solid 생성(`+0.20`) + 부피 유사도 $\min(V_p, V_g) / \max(V_p, V_g)$ (`+0.15`) + BBox IoU(`+0.15`) + 3D IoU(`+0.40`).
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
* 실행 성공률 53% > 20% 이므로 **SFT 생략**, Zero-shot에서 바로 GRPO.

### Step 5. 단일 GPU GRPO 학습 (`train/train_grpo.py`)
* **설정:** `Qwen2.5-VL-3B-Instruct` (`bf16`), `gradient_checkpointing=True`, LoRA(`r=16`, `alpha=32`, 언어모델 Linear만, 비전 인코더 고정), Group Size $G = 4$, 스텝당 32 응답(= 프롬프트 8개), `max_completion_length = 384`, `temperature = 1.0`, `lr = 3e-5` (warmup 5), `epsilon = 0.2`, KL $\beta = 0.04$, `loss_type = "grpo"`, 그룹 내 std 정규화, 이미지 토큰 ~484개.
* **PPO 클리핑이 실제로 작동하도록:** 한 번 생성한 롤아웃(64 응답)을 옵티마이저 2 스텝에 나눠 사용 (`steps_per_generation = 2 × grad_accum`). 두 번째 스텝은 Off-policy → ratio 클리핑 의미 있음. (1 롤아웃 = 1 스텝이면 ratio ≡ 1이라 클리핑이 무의미)
* **구현:** `TRL 1.14` `GRPOTrainer` + 커스텀 reward function (실행기 호출, IoU · Valid율 · 템플릿별 IoU · 양쪽 보상을 TensorBoard에 함께 로깅). 생성은 HF `generate`.
* **스모크 테스트 통과:** 생성 → 보상 → KL → 업데이트 → 어댑터 저장 → 어댑터로 평가까지 동작 확인.
* **실측 비용 (A6000 1장 단독):** 피크 메모리 **~19GB** (64개 동시 생성이 지배적) → GPU에 20GB 이상 여유 필요. 스텝당 ~50~60s → 300 step ≈ 4~5시간.
* **스텝 수:** `max_steps = 300` + `--max_hours`로 시간 초과 시 저장 후 종료.
* **로깅 / 저장:** TensorBoard (`outputs/<run>/runs/`), 50 step마다 어댑터(126MB) 저장, 종료 시 `outputs/<run>/final`.

### Step 6. 비교 실험 (실험당 GPU 1장, 동시 실행)

| 우선순위 | 실험명 | 핵심 설정 | 비교 목적 |
| :---: | :--- | :--- | :--- |
| 필수 | **Exp 0: Baseline** | Zero-Shot (또는 SFT-only) | RL 적용 전 기준 성능 |
| 필수 | **Exp 1: Sparse RL** | GRPO + Sparse Reward | 희소 보상 한계 관찰 |
| 필수 | **Exp 2: Shaped RL** | GRPO + Shaped Reward | Reward Shaping 효과 검증 |
| 선택 | **Exp 3: KL Ablation** | Shaped Reward + $\beta = 0$ | KL 페널티 안정성 비교 |
| 선택 | **Exp 4: Group Size** | Shaped Reward + $G = 8$ | Advantage 분산 감소 비교 |

* 선택 실험은 같은 스크립트의 인자만 다르므로, Exp 1/2 시작 시점에 GPU가 비어 있으면 함께 띄우고 아니면 생략. Seed는 1개. Exp 4는 스텝당 응답 수(32)를 같게 두어 계산량 동일 조건에서 비교 (프롬프트 4개 × G 8).
* **비교 기준은 학습 보상이 아닌 Test Set IoU / 성공률** (Sparse와 Shaped는 보상 스케일이 다름). 학습 곡선도 두 보상을 모두 로깅하므로 같은 축에서 비교 가능.
* **실행:** `scripts/run_experiments.sh <max_hours> <gpu> ...` → 우선순위 순으로 GPU 하나씩 배정 (예: `scripts/run_experiments.sh 8 0 1 2`).

### Step 7. 평가 및 시각화 (`eval/`)
* **정량 지표:** `Valid Rate`, `Mean 3D IoU`, `Success Rate (IoU >= 0.75 / 0.5)`, 템플릿별 Mean IoU, `Avg Completion Tokens`.
* **정성 비교:** `[2D 3면도 | GT 3D | Base 3D | RL 3D]` 비교 이미지 (`eval/visualize.py`, 템플릿별로 IoU 향상이 가장 큰 샘플 자동 선택).
* **결과 그림 (`eval/plot_results.py`):** 학습 곡선 2×2 (IoU / Valid율 / Shaped 보상 / KL), Test 지표 막대, 템플릿별 IoU 막대, 마크다운 표 → `outputs/figures/`.
* **한 번에:** `scripts/eval_all.sh <gpu>` (모든 `outputs/exp*/final` 평가 → 그림 → 정성 비교).
