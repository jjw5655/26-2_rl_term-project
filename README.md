# VLM 강화학습을 통한 2D 도면 → 3D CAD 코드 생성

26-2 고급강화학습 텀프로젝트. `Qwen2.5-VL-3B-Instruct`에 LoRA와 GRPO를 적용해, 치수가 적힌 3면도(TOP / FRONT / RIGHT) 이미지를 보고 실행 가능한 [CadQuery](https://github.com/CadQuery/cadquery) 코드를 생성하도록 학습했다. 생성된 코드를 샌드박스에서 실행해 얻은 Solid와 정답 B-Rep의 3D IoU가 보상이다.

![정성 비교: 도면 | 정답 | Base에서 GRPO | SFT | SFT → GRPO](docs/figures/qualitative_main.png)

* 설계와 구현 과정: [docs/term_project_plan_vlm_rl_for_2d_to_3d_b_rep_generation.md](docs/term_project_plan_vlm_rl_for_2d_to_3d_b_rep_generation.md)
* 전체 결과와 분석 (12개 모델, 학습 곡선, 한계): [docs/term_project_results.md](docs/term_project_results.md)

## 핵심 결과

Test 100개 (형태 5종 × 20), Greedy 디코딩. Valid = 유효한 Solid를 만든 비율.

| 모델 | 체크포인트 | Valid | Mean IoU | IoU ≥ 0.9 |
| :--- | :--- | :---: | :---: | :---: |
| Base (Zero-shot) | – | 0.53 | 0.119 | 0.01 |
| Base에서 바로 GRPO, Sparse 보상 (`exp1_sparse`) | `exp1_sparse` | 1.00 | 0.747 | 0.39 |
| SFT, 정답 코드 50개 (`sft_k10`) | `sft_k10` | 0.99 | 0.653 | 0.42 |
| **SFT → GRPO, Shaped 보상 (`exp7_sft_shaped`)** | `sft_k10` + `exp7_sft_shaped` | **1.00** | **0.802** | **0.57** |

* **Base에서 바로 GRPO:** 치수 판독과 실행 성공률은 크게 좋아졌지만, 모든 출력이 도면 외곽 치수의 직육면체로 수렴했다 (Reward Hacking). 원기둥 IoU가 정확히 π/4 = 0.785다. Base 정책이 원기둥 · L 단면 코드를 거의 샘플링하지 못해 GRPO가 강화할 대상이 없었던 것이 원인이고, 보상을 IoU³로 바꿔도 같은 결과였다.
* **SFT → GRPO:** 정답 코드 50개로 짧게 SFT한 뒤 GRPO를 돌리면, 같은 SFT 모델 대비 Mean IoU 0.653 → 0.802, 원기둥 0.95 → 1.00, 플랜지 0.48 → 0.83.
* **한계:** L자 브래킷은 모든 GRPO 실험에서 직육면체로 남았고, 구멍은 그리지 않는다 (IoU 손해가 작아서). 정답 100개로 SFT만 한 모델이 IoU 0.972라, RL의 이득은 시연이 적은 조건에서 확인한 결과다. 자세한 내용은 결과 문서 참고.

## 방법

| 항목 | 내용 |
| :--- | :--- |
| 데이터 | 합성 3면도. 상자 · 원기둥 · 구멍 뚫린 블록 · L자 브래킷 · 플랜지, Train 500 / Test 100. 정답 CadQuery 코드와 STEP 파일 포함 |
| MDP | 상태 = 이미지 + 프롬프트 + 지금까지 생성한 토큰, 행동 = 다음 토큰, 보상 = 응답이 끝날 때 1회 |
| 보상 | **Sparse** = IoU (실행 실패 시 0) / **Shaped** = 문법 0.1 + Solid 0.2 + 부피 0.15 + BBox 0.15 + IoU 0.4 / **Sharp** = 문법 0.1 + Solid 0.1 + 0.8 · IoU³ |
| 학습 | TRL GRPO, 그룹 크기 G = 4, 스텝당 응답 32개, KL β = 0.04, lr 3e-5, LoRA r = 16 (언어모델만, 비전 인코더 고정) |
| SFT 시작점 | Train 정답 코드 50개로 LoRA SFT 2 epoch. GRPO는 SFT를 병합한 모델에서 새 LoRA로 시작 |

## 저장소 구조

```
data/      합성 데이터셋: 형태 템플릿(templates.py), 3면도 렌더링(drawing.py), 생성(generate_dataset.py)
env/       생성 코드 샌드박스 실행 · 3D IoU 측정(cad_executor.py), 보상 함수(reward.py), 프롬프트(prompt.py)
train/     GRPO 학습(train_grpo.py), SFT 시작점 학습(train_sft.py)
eval/      Test 평가(evaluate.py), 몇 장 추론 + 그림(infer.py), 결과 그림(plot_results.py, visualize.py)
scripts/   실험 일괄 실행(run_experiments.sh, run_sft_experiments.sh), 전체 평가(eval_all.sh)
tests/     실행기 · 보상 테스트
docs/      계획 문서, 결과 문서, 그림
```

## 설치

NVIDIA GPU (bf16) 1장이 필요하다. 추론은 GPU 메모리 약 9GB(`eval.infer`) ~ 13GB(`eval.evaluate`, 배치 25), GRPO 학습은 약 20~25GB를 쓴다. Python 3.10에서 실행했다.

```bash
conda create -n cad_rl python=3.10 -y && conda activate cad_rl
pip install torch==2.14.0 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130   # CUDA 버전에 맞게
pip install -r requirements.txt
```

베이스 모델 `Qwen/Qwen2.5-VL-3B-Instruct` (약 7.5GB)는 처음 실행할 때 Hugging Face Hub에서 자동으로 받는다.

## 체크포인트로 추론 재현 (학습 없이)

**1. 데이터 생성 (약 10초).** 시드가 고정되어 있어 결과 표와 같은 Test 100개가 다시 만들어진다. Test는 Train과 겹치지 않게 만들기 때문에 Train도 먼저 생성해야 한다.

```bash
python -m data.generate_dataset --split train --per_template 100 --seed 0
python -m data.generate_dataset --split test --per_template 20 --seed 1 --exclude data/train/index.jsonl
```

**2. 체크포인트 받기.** [Releases](https://github.com/jjw5655/26-2_rl_term-project/releases)의 `checkpoints.zip` (330MB)을 저장소 루트에 풀면 `checkpoints/` 폴더가 생긴다.

```bash
wget https://github.com/jjw5655/26-2_rl_term-project/releases/latest/download/checkpoints.zip
unzip checkpoints.zip
```

| 폴더 | 내용 | 사용법 |
| :--- | :--- | :--- |
| `checkpoints/sft_k10` | SFT LoRA (정답 50개) | 단독으로 SFT 모델 |
| `checkpoints/exp7_sft_shaped` | `sft_k10` 위에서 학습한 GRPO LoRA (최종 모델) | `sft_k10` 다음에 병합 |
| `checkpoints/exp1_sparse` | Base에서 바로 학습한 GRPO LoRA (직육면체로 수렴한 모델) | 단독 |

LoRA는 `--adapter`에 적은 순서대로 베이스 모델에 병합된다. 최종 모델은 반드시 `sft_k10`, `exp7_sft_shaped` 순서로 넣는다.

**3. 몇 장 추론해 보기 (약 40초).** 형태별 Test 도면 1장씩, 총 5장에 대해 생성 코드와 IoU를 출력하고 `outputs/infer/<모델>.png`에 [도면 | 정답 | 예측] 그림을 저장한다.

```bash
CUDA_VISIBLE_DEVICES=0 python -m eval.infer                                       # 최종 모델 (SFT → GRPO)
CUDA_VISIBLE_DEVICES=0 python -m eval.infer --adapter checkpoints/exp1_sparse     # Base에서 바로 GRPO
CUDA_VISIBLE_DEVICES=0 python -m eval.infer --adapter checkpoints/sft_k10         # SFT만
CUDA_VISIBLE_DEVICES=0 python -m eval.infer --adapter                             # Base (Zero-shot)
CUDA_VISIBLE_DEVICES=0 python -m eval.infer --ids 0021_cylinder 0085_flange       # 다른 Test 도면 (data/test/index.jsonl의 id)
```

최종 모델의 출력 예:

```
=== 0027_cylinder  IoU 1.000  valid solid
import cadquery as cq

result = cq.Workplane("XY").circle(6).extrude(70)

=== 0092_flange  IoU 0.934  valid solid
import cadquery as cq

result = cq.Workplane("XY").circle(22).extrude(18)
...
mean IoU over 5 drawings: 0.868
```

**4. Test 100개 전체 평가 (모델당 약 1분).** 결과 표의 숫자를 재현한다. 결과는 `outputs/eval/<name>.json` (샘플별 생성 코드 · IoU 포함)에 저장되고 요약 표가 출력된다. GPU 메모리가 부족하면 `--batch_size 5`를 붙인다.

```bash
CUDA_VISIBLE_DEVICES=0 python -m eval.evaluate --name exp7_sft_shaped --adapter checkpoints/sft_k10 checkpoints/exp7_sft_shaped
CUDA_VISIBLE_DEVICES=0 python -m eval.evaluate --name exp1_sparse --adapter checkpoints/exp1_sparse
CUDA_VISIBLE_DEVICES=0 python -m eval.evaluate --name sft_k10 --adapter checkpoints/sft_k10
CUDA_VISIBLE_DEVICES=0 python -m eval.evaluate --name base
```

위 체크포인트로 4개 모델을 다시 평가해, 결과 표와 같은 값이 나오고 100개 샘플의 생성 코드까지 모두 같은 것을 확인했다 (RTX A6000, `requirements.txt`의 버전). GPU나 라이브러리 버전이 다르면 Greedy 디코딩 결과가 일부 달라질 수 있다.

## 학습부터 재현

`outputs/` 아래에 어댑터, 로그, 평가 결과가 저장된다 (git에는 포함하지 않음). RTX A6000 기준 GRPO 300 step에 약 3.4~4.1시간이 걸린다.

```bash
# 1. 데이터 (위와 동일) + 실행기 · 보상 테스트
python -m tests.test_env

# 2. Base에서 바로 GRPO: 적은 GPU 순서대로 Exp1, Exp2, ... 를 하나씩 실행 (GPU 1장 = 실험 1개, 실험당 7시간 제한)
scripts/run_experiments.sh 7 0 1 2 3 4
tensorboard --logdir outputs

# 3. SFT 시작점 (정답 50개, 약 1분) → GRPO (Exp6~9, 같은 방식)
scripts/run_sft_experiments.sh 5 0 1 2 3

# 4. 모든 실험의 Test 평가 + 결과 그림 (outputs/figures/)
scripts/eval_all.sh 0
```

실험별 설정은 [결과 문서의 실험 목록](docs/term_project_results.md#2-실험-목록)에 있다.
