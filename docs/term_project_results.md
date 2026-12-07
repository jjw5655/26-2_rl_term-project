# Term Project 결과: 2D 도면 기반 3D B-Rep 생성을 위한 VLM 강화학습

설계와 구현 과정은 [계획 문서](term_project_plan_vlm_rl_for_2d_to_3d_b_rep_generation.md)에 있고, 이 문서는 최종 결과만 정리한다.

## 요약

* `Qwen2.5-VL-3B-Instruct`에 LoRA + GRPO를 적용해 3면도 이미지에서 CadQuery 코드를 생성하도록 학습했다. 보상은 생성 코드를 실행해 얻은 Solid와 정답 B-Rep의 3D IoU.
* **Base에서 바로 GRPO (1차):** Mean IoU 0.12 → 0.75, 실행 성공률 0.53 → 1.00. 그러나 모든 출력이 도면 외곽 치수의 직육면체로 수렴했다 (Reward Hacking). 원기둥 IoU가 정확히 $\pi/4 = 0.785$.
* **원인은 탐색:** Base 정책이 원기둥 · L 단면 코드를 거의 샘플링하지 못해 GRPO가 강화할 대상이 없었다. 보상만 바꾼 실험(IoU³)도 같은 직육면체로 수렴.
* **SFT → GRPO (2차):** 정답 코드 50개로 짧게 SFT한 뒤 GRPO. Mean IoU **0.80**, 거의 정확(IoU ≥ 0.9) **0.57**로 최고. 같은 SFT 모델 대비 IoU +0.15, 원기둥 0.785 → 1.00, 플랜지 0.48 → 0.83.

## 1. 설정

| 항목 | 값 |
| :--- | :--- |
| 모델 | `Qwen2.5-VL-3B-Instruct` (bf16), LoRA r=16 / α=32 (언어모델 Linear만, 비전 인코더 고정) |
| 데이터 | 합성 3면도 (상자 · 원기둥 · 구멍 뚫린 블록 · L자 브래킷 · 플랜지), Train 500 / Test 100 (형태당 20) |
| MDP | 상태 = 이미지 + 프롬프트 + 생성한 토큰, 행동 = 다음 토큰, 보상 = 종료 시 1회 |
| 보상 | **Sparse** = IoU (실행 실패 시 0) / **Shaped** = 문법 0.1 + Solid 0.2 + 부피 0.15 + BBox 0.15 + IoU 0.4 / **Sharp** = 문법 0.1 + Solid 0.1 + 0.8·IoU³ |
| GRPO | G=4, 스텝당 32 응답, ε=0.2, KL β=0.04, lr 3e-5, temperature 1.0, 롤아웃 1회당 업데이트 2회 (두 번째는 Off-policy) |
| SFT 시작점 | Train 정답 코드 형태당 10개(50개), LoRA 2 epoch (36초). GRPO는 병합한 SFT 모델에서 새 LoRA로 시작 (KL Reference = SFT 모델) |
| 평가 | Test 100개, Greedy. Valid(유효 Solid 비율), Mean 3D IoU, Success@0.5 / 0.75 / 0.9 |
| 하드웨어 | RTX A6000, 실험당 GPU 1장 (4개 동시). GRPO 300 step ≈ 3.4~4.1시간 |

## 2. 실험 목록

| 실험 | 시작점 | 보상 | 바꾼 것 | Step |
| :--- | :--- | :--- | :--- | :---: |
| `base` | – | – | 학습 없음 (Zero-shot) | – |
| `exp1_sparse` | Base | Sparse | – | 300 |
| `exp2_shaped` | Base | Shaped | – | 300 |
| `exp3_shaped_beta0` | Base | Shaped | KL 없음 (β=0) | 300 |
| `exp4_shaped_g8` | Base | Shaped | G=8 (프롬프트 4 × 8, 스텝당 응답 수 동일) | 300 |
| `exp5_sharp` | Base | Sharp | – | 100 (200 예정, 중간 중단) |
| `sft_k10` | Base | – | SFT만, 정답 50개 | – |
| `exp6_sft_sharp` | `sft_k10` | Sharp | – | 200 |
| `exp7_sft_shaped` | `sft_k10` | Shaped | – | 200 |
| `exp8_sft_sparse` | `sft_k10` | Sparse | – | 200 |
| `exp9_sft_sharp_t13` | `sft_k10` | Sharp | temperature 1.3 | 200 |
| `sft_k20` (참고) | Base | – | SFT만, 정답 100개, 3 epoch | – |

## 3. 결과 (Test 100개, Greedy)

| 모델 | Valid | Mean IoU | IoU≥0.5 | IoU≥0.75 | IoU≥0.9 | 평균 토큰 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (Zero-shot) | 0.53 | 0.119 | 0.05 | 0.02 | 0.01 | 99.8 |
| Exp1 GRPO, Sparse | 1.00 | 0.747 | 0.80 | 0.65 | 0.39 | 48.4 |
| Exp2 GRPO, Shaped | 0.96 | 0.726 | 0.79 | 0.65 | 0.39 | 94.5 |
| Exp3 GRPO, Shaped, β=0 | 1.00 | 0.724 | 0.78 | 0.60 | 0.32 | 35.9 |
| Exp4 GRPO, Shaped, G=8 | 0.73 | 0.636 | 0.71 | 0.63 | 0.39 | 190.9 |
| Exp5 GRPO, Sharp | 0.99 | 0.718 | 0.76 | 0.59 | 0.37 | 44.0 |
| SFT (50개) | 0.99 | 0.653 | 0.67 | 0.51 | 0.42 | 45.5 |
| Exp6 SFT → GRPO, Sharp | 1.00 | 0.794 | 0.79 | 0.77 | 0.56 | 31.1 |
| **Exp7 SFT → GRPO, Shaped** | **1.00** | **0.802** | **0.80** | **0.78** | **0.57** | 31.1 |
| Exp8 SFT → GRPO, Sparse | 1.00 | 0.771 | 0.76 | 0.75 | 0.54 | 31.2 |
| Exp9 SFT → GRPO, Sharp, T=1.3 | 1.00 | 0.802 | 0.80 | 0.78 | 0.57 | 31.1 |
| SFT (100개, 참고) | 1.00 | 0.972 | 1.00 | 0.97 | 0.89 | 53.5 |

형태별 Mean IoU:

| 모델 | 상자 | 원기둥 | 구멍 뚫린 블록 | L자 브래킷 | 플랜지 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base (Zero-shot) | 0.15 | 0.14 | 0.26 | 0.05 | 0.00 |
| Exp1 GRPO, Sparse | 1.00 | 0.785 | 0.99 | 0.27 | 0.69 |
| Exp2 GRPO, Shaped | 1.00 | 0.785 | 0.99 | 0.19 | 0.66 |
| Exp3 GRPO, Shaped, β=0 | 1.00 | 0.785 | 0.92 | 0.26 | 0.65 |
| Exp4 GRPO, Shaped, G=8 | 1.00 | 0.785 | 0.99 | 0.01 | 0.39 |
| Exp5 GRPO, Sharp | 1.00 | 0.779 | 0.95 | 0.27 | 0.59 |
| SFT (50개) | 0.87 | 0.95 | 0.78 | 0.19 | 0.48 |
| Exp6 SFT → GRPO, Sharp | 0.96 | 1.00 | 0.92 | 0.26 | 0.83 |
| **Exp7 SFT → GRPO, Shaped** | **1.00** | **1.00** | 0.92 | 0.26 | **0.83** |
| Exp8 SFT → GRPO, Sparse | 0.91 | 1.00 | 0.88 | 0.26 | 0.80 |
| Exp9 SFT → GRPO, Sharp, T=1.3 | 1.00 | 1.00 | 0.92 | 0.26 | 0.83 |
| SFT (100개, 참고) | 1.00 | 1.00 | 0.99 | 0.98 | 0.89 |

![Test 지표](figures/test_metrics.png)

![형태별 IoU](figures/test_iou_per_template.png)

## 4. 분석

### 4.1 1차: 직육면체로 수렴 (Reward Hacking)

* GRPO가 배운 것은 치수 판독과 축 배정이다. 상자 IoU 0.15 → 1.00, 실행 성공률 0.53 → 1.00.
* 하지만 다섯 실험 모두 Test 100개 출력 전부가 `box(W, D, H)`에 일부 `hole`을 더한 형태다. 원기둥 도면에서 `circle`은 0회, L 단면용 `polyline`은 전체 0회. 원기둥 IoU는 원기둥을 감싸는 직육면체의 값 $\pi/4 = 0.785$, L자 브래킷은 L 단면과 BBox의 면적비(~0.27).
* ~75 step 안에 정책 엔트로피가 0.5 → 0.05 이하로 떨어지고, 그룹 내 보상이 모두 같은 비율이 0.2 → 0.5~0.98로 오른다. Advantage가 0이 되어 학습 신호가 사라진다.

![학습 곡선](figures/training_curves.png)

### 4.2 원인: 보상보다 탐색

* **보상 지형:** 원기둥 자리의 직육면체는 IoU 0.785, Shaped 보상 0.88을 받는 강한 Local Optimum이다.
* **탐색 (더 근본적):** Base 정책은 원기둥 도면 20개에서 `circle`을 15번 시도해 11번 실행에 실패했고, L 단면(`polyline`) 코드는 한 번도 쓰지 않았다. GRPO는 샘플링된 응답 중 상대적으로 나은 것을 강화할 뿐이라, 정답이 정책이 뽑는 범위 밖이면 찾을 수 없다.
* **근거:** 직육면체가 0.59만 받도록 보상을 IoU³로 바꾼 Exp5도 같은 직육면체로 수렴했다 (원기둥 0.779).
* **Ablation:** KL β=0은 수렴 양상에 차이가 없다 (β=0.04에서도 KL ~0.2로 작음). G=8은 학습 후반 같은 줄을 반복하는 퇴화 출력이 생겨 Valid 0.73.

### 4.3 2차: SFT 시작점 + GRPO

* 정답 50개로 SFT만 한 모델은 원기둥을 실제로 그리지만 (0.95) 치수 실수가 많다 (상자 0.87, 플랜지 0.48).
* 여기서 GRPO를 돌리면 Mean IoU 0.653 → 0.802, IoU≥0.9 0.42 → 0.57. 원기둥 1.00, 플랜지 0.83, 상자 1.00.
* IoU≥0.75 기준은 원기둥 자리의 직육면체(0.785)도 성공으로 세므로 편법을 가려내지 못한다. IoU≥0.9로 보면 1차 GRPO 0.39 vs SFT → GRPO 0.57로 차이가 분명하다.
* 보상 종류에 따른 차이는 작다 (0.77~0.80, Test 100개 · seed 1개라 유의하다고 보기 어려움). 시작 정책이 보상 설계보다 결과를 크게 좌우했다.

![정성 비교: 도면 | 정답 | 1차 GRPO | SFT | SFT → GRPO](figures/qualitative_main.png)

### 4.4 남은 편법: 구멍 생략

* SFT 모델부터 구멍을 그리지 않고 (`hole` 0회), GRPO 후에도 0회다. 구멍 뚫린 블록은 구멍 없는 직육면체(0.92), 플랜지는 구멍 없는 원판(0.83)으로 낸다.
* 구멍 부피가 작아 IoU 손해가 5~15%뿐이라, 3D IoU 보상으로는 구멍을 추가할 유인이 작다. 작은 내부 피처는 IoU가 거의 구분하지 못한다.

## 5. 한계

* **L자 브래킷:** 모든 GRPO 실험에서 직육면체(0.26)로 남았다. SFT 모델은 `polyline`을 31회 썼지만 좌표가 틀린 경우가 많아 직육면체보다 점수가 낮았고, GRPO 후에는 0회가 되었다. 엔트로피도 GRPO 중 곧 0.005로 붕괴한다 (temperature 1.3도 같은 결과).
* **SFT 데이터 양:** 정답 100개로 3 epoch SFT한 모델은 RL 없이 IoU 0.972 (L자 브래킷 0.98)를 낸다. RL의 이득은 시연이 50개뿐인 저데이터 조건에서 확인한 결과다.
* **실험 규모:** seed 1개, Test 100개, 단순한 합성 형태 5종.
* **구멍 개수 보상 (미완):** 관통 구멍 수(genus, 오일러 특성수로 계산)를 맞추면 보상을 더 주는 `topo` 보상을 구현하고 단위 테스트까지 했으나, 학습 실험은 진행하지 않았다.

## 6. 향후 과제

* L 단면 시연 확대 또는 형태별 커리큘럼
* 엔트로피 보너스 · 더 큰 G로 탐색 유지
* 피처 단위 부분 보상 (구멍 개수, 단면 형상 일치)

## 7. 재현

학습 없이 공개 체크포인트(`exp7_sft_shaped`, `sft_k10`, `exp1_sparse`)로 추론과 Test 평가만 재현하는 방법은 [README](../README.md#체크포인트로-추론-재현-학습-없이)에 있다. 처음부터 학습하는 순서:

```bash
python -m data.generate_dataset --split train --per_template 100 --seed 0
python -m data.generate_dataset --split test --per_template 20 --seed 1 --exclude data/train/index.jsonl
python -m tests.test_env
CUDA_VISIBLE_DEVICES=0 python -m eval.evaluate --name base
scripts/run_experiments.sh 7 0 1 2 3 4        # 1차: Exp1~5
scripts/run_sft_experiments.sh 5 0 1 2 3      # 2차: SFT 50개 → Exp6~9
scripts/eval_all.sh 0                         # Test 평가 + 그림
```

결과 파일 (`outputs/`, git에는 포함하지 않음):

| 내용 | 위치 |
| :--- | :--- |
| 모델별 Test 결과 (샘플별 생성 코드 · IoU 포함) | `outputs/eval/<모델>.json` |
| 그림 · 표 | `outputs/figures/` (이 문서의 그림은 `docs/figures/`에 복사본) |
| 학습 로그 | `outputs/logs/<실험>.log`, TensorBoard `outputs/<실험>/runs/` |
| LoRA 어댑터 | `outputs/<실험>/final` (Exp5는 `checkpoint-100`). 위 3개는 GitHub Release의 `checkpoints.zip` |
