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
│   ├── generate_dataset.py  # 합성 B-Rep + 3면도 이미지 생성
│   ├── train/               # (.gitignore, 생성물)
│   └── test/                # (.gitignore, 생성물)
├── env/
│   ├── prompt.py            # 시스템 프롬프트 / 코드 블록 추출
│   ├── cad_executor.py      # subprocess 격리 실행 + IoU 계산 (타임아웃/크래시 방어)
│   └── reward.py            # Sparse / Shaped Reward
├── train/
│   └── train_grpo.py        # 단일 GPU GRPO 학습 (TRL + LoRA + TensorBoard)
├── eval/
│   ├── evaluate.py          # Test Set 정량 평가 (Base / RL 어댑터)
│   └── visualize.py         # [2D 도면 | GT 3D | Base 3D | RL 3D] 비교 렌더링
├── scripts/                 # 실험 실행 셸 스크립트 (설정은 CLI 인자로)
└── outputs/                 # LoRA 어댑터 및 로그 (.gitignore, 어댑터만 저장)
```

---

## 3. 구현 단계

### Step 1. 환경 세팅
* conda env `26-2_rl` (Python 3.10, torch 2.14) 에 `transformers`, `trl`, `peft`, `accelerate`, `qwen-vl-utils`, `cadquery`, `trimesh` 설치.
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
* **3면도 렌더링 (템플릿 무관 자동 생성):** CadQuery 형상의 Edge를 샘플링해 Front(XZ) / Top(XY) / Right(YZ) 평면에 투영 후 `matplotlib`으로 한 장에 배치 (숨은선도 실선 표시).
* **치수는 숫자로 직접 표기:** 각 뷰에 외곽 치수(W/D/H) 화살표 + 원형 피처는 `Ø10` 노트. 눈금 판독은 3B VLM에게 사실상 불가능하여 보상이 0 근처에 머무를 위험이 큼.
* **규모:** Train 500 / Test 100 (템플릿당 20, 고정 seed). 각 샘플: `image.png`, `gt_code.py`, `gt.step`, `meta.json` (template, params, volume, bbox).

### Step 3. 실행기 · 보상 모듈 (`env/`)
* **출력 포맷 고정 (`env/prompt.py`):** 시스템 프롬프트에 좌표계 규약(뷰 ↔ 평면 대응, 단위 mm) + 템플릿에 없는 도형의 CadQuery 1-shot 예시 포함. 응답의 ` ```python ` 블록을 추출하고, 최종 형상은 `result` 변수로 받음.
* **격리 실행 (`env/cad_executor.py`):** 코드 실행 + IoU 계산을 subprocess 하나에서 수행 (`timeout=10s`, OpenCASCADE Segfault 방어). 여러 응답은 스레드 풀로 병렬 처리 (CPU 64코어).
* **3D IoU:** 비교 전 예측 · 정답 Solid를 각자의 BBox 중심이 원점이 되도록 **평행이동**(회전 · 크기는 그대로 평가) → 원점 규약 실수로 인한 0점 제거. B-Rep Boolean 교집합으로 정확 계산: $\text{IoU} = V_{A \cap B} / (V_A + V_B - V_{A \cap B})$. Boolean 실패 시 0 처리 (Voxel fallback 생략).
* **보상함수 2종:**
  * **Sparse Reward:** 유효 Solid 생성 시 `R = IoU` ($[0, 1]$), 실패 시 `0.0`.
  * **Shaped Reward (최대 `1.0`):** 문법 통과(`compile()`, `+0.10`) + 유효 Solid 생성(`+0.20`) + 부피 유사도 $\min(V_p, V_g) / \max(V_p, V_g)$ (`+0.15`) + BBox IoU(`+0.15`) + 3D IoU(`+0.40`).
* **단위 테스트:** GT 코드를 생성 코드 자리에 넣으면 IoU = 1.0, 잘못된 코드 / 무한루프 / 빈 응답은 0점 + 타임아웃 내 반환.

### Step 4. Baseline 평가
* Test 100개에 Base 모델 Greedy 디코딩으로 평가.
* 실행 성공률 20% 미만이면 → 먼저 프롬프트 예시 추가 (가장 쌈). 그래도 낮으면 Train 100개로 1 Epoch LoRA SFT 후 SFT 모델을 RL 시작점으로 사용.
* 기본은 SFT 생략 (Zero-shot → GRPO가 학습 곡선 변화가 가장 뚜렷함).

### Step 5. 단일 GPU GRPO 학습 (`train/train_grpo.py`)
* **설정:** `Qwen2.5-VL-3B-Instruct` (`bf16`), `gradient_checkpointing=True`, LoRA(`r=16`, `alpha=32`), Group Size $G = 4$, 스텝당 프롬프트 8개, `max_completion_length = 384`, 샘플링 `temperature = 1.0`, `clip_range = 0.2`, KL $\beta = 0.04$, 이미지 해상도 상한(`max_pixels`)으로 비전 토큰 절약.
* **구현:** `TRL` `GRPOTrainer` (VLM 입력 지원) + 커스텀 reward function. 생성은 HF `generate` (vLLM은 공유 GPU 메모리 부담으로 생략).
* **스텝 수:** 목표 200~300 step, 시간 예산을 넘기면 그 시점 어댑터를 저장하고 종료.
* **실측 비용 (A6000 1장, 최악 조건 32응답 × 384토큰):** 생성 12.5s + Policy fwd/bwd + Ref fwd 31.5s + 보상 ~5s ≈ **스텝당 ~50s**, 피크 메모리 19GB → 300 step ≈ 4~5시간. GPU 4장이 비어 있으면 Exp 1~4 동시 실행 가능.
* **로깅:** TensorBoard (`reward`, `iou`, `valid_exec_rate`, `kl`, `completion_length`), 50 step마다 어댑터 저장.

### Step 6. 비교 실험 (실험당 GPU 1장, 동시 실행)

| 우선순위 | 실험명 | 핵심 설정 | 비교 목적 |
| :---: | :--- | :--- | :--- |
| 필수 | **Exp 0: Baseline** | Zero-Shot (또는 SFT-only) | RL 적용 전 기준 성능 |
| 필수 | **Exp 1: Sparse RL** | GRPO + Sparse Reward | 희소 보상 한계 관찰 |
| 필수 | **Exp 2: Shaped RL** | GRPO + Shaped Reward | Reward Shaping 효과 검증 |
| 선택 | **Exp 3: KL Ablation** | Shaped Reward + $\beta = 0$ | KL 페널티 안정성 비교 |
| 선택 | **Exp 4: Group Size** | Shaped Reward + $G = 8$ | Advantage 분산 감소 비교 |

* 선택 실험은 같은 스크립트의 인자만 다르므로, Exp 1/2 시작 시점에 GPU가 비어 있으면 함께 띄우고 아니면 생략. Seed는 1개.
* **비교 기준은 학습 보상이 아닌 Test Set IoU / 성공률** (Sparse와 Shaped는 보상 스케일이 다름).

### Step 7. 평가 및 시각화 (`eval/`)
* **정량 지표:** `Valid Execution Rate (%)`, `Mean 3D IoU`, `Success Rate (IoU >= 0.75)`, 템플릿별 Mean IoU, `Avg Completion Length`.
* **정성 비교:** `[2D 3면도 | GT 3D | Base 3D | RL 3D]` 4단 비교 이미지 3~5개 (`trimesh` 메쉬 → `matplotlib` 3D, 헤드리스 서버에서 렌더링 가능).
