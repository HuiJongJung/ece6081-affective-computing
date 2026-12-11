# ECE6081 감성컴퓨팅 프로젝트

**생체신호 융합을 이용한 스트레스 조건 분류와 결과 분석**

WESAD의 손목 EDA(4 Hz)와 BVP(64 Hz)로 스트레스 조건(Stress = 1 / Baseline · Amusement = 0)을 분류한다.
세 모델을 EDA / BVP / 특징 융합 / 예측 융합 네 조건에서 LOSO 15-fold로 비교하고, RQ1~RQ4를 검증한다.

| 모델 | 구성 |
|---|---|
| M0 | 과제 제공 기준 모델: 신호별 통계 7개 특징 + Logistic Regression (C = 1, balanced, max_iter = 2000 고정) |
| M1 | 1D-ResNet 인코더 + Linear, 라벨로 함께 학습 |
| M2 | 교차 모달 JEPA로 인코더 사전학습(라벨 미사용) → 인코더 동결 + Linear (제안 모델) |

- 제출 마감: 2026-12-13(일) 23:59:59, iClass
- 저장소: https://github.com/HuiJongJung/ece6081-affective-computing
- 실험 계획: [docs/experiment_plan.pptx](docs/experiment_plan.pptx) · 결정 기록: [docs/decisions.md](docs/decisions.md)

## 디렉터리 구조

```
configs/common.yaml       데이터·구간·평가·M0 설정 (모든 실험 공통)
configs/experiments.yaml  M1·M2 학습 설정, RQ1~RQ4 설정 (실험 전에 고정, 탐색하지 않음)
scripts/                  실행 진입점 (아래 "실행")
src/data/wesad.py         WESAD 로드, 60초 구간 생성
src/features/handcrafted.py  M0 EDA·BVP 특징 (과제 제공 시작 코드의 특징 명세)
src/models/               M0(baseline.py), M1(deep.py), M2(jepa.py), ResNet 인코더(resnet.py)
src/eval/                 LOSO(loso.py), 지표·오류표(metrics.py), RQ2 잡음(noise.py)
src/fusion/weights.py     RQ3 가중치 선택
data/                     WESAD 원본·전처리 (git 제외)
outputs/models/           fold별 학습된 모델 (git 제외, RQ2·RQ3가 재사용)
results/                  결과 CSV (M2 기준 RQ), results/baseline_m0/ (M0 기준 RQ), results/submission/ (제출 CSV 01~06)
logs/                     실제 실행 스크립트(run_main.sh, run_m0_rq.sh)와 단계별 로그
```

## 환경 설정

```bash
conda env create -f environment.yml
conda activate ece6081
```

M2 사전학습은 CPU에서 epoch당 약 10초(fold당 60 epoch)라 GPU를 권장한다.

실제 결과(커밋 07bd9e1)를 낸 환경: RTX 5090 1장, Ubuntu 22.04, Python 3.11.18, torch 2.11.0+cu128.
버전 전체는 `environment.lock.yml`. 9단계 실행 합계 39분 30초 (RQ3 16분 32초, M2 8분 51초, M2 seed 43 10분 3초).

실제 실행은 아래 명령을 `--set` 덮어쓰기 없이, 저장소의 설정 파일 값 그대로 돌렸다.
실행 스크립트와 단계별 출력은 `logs/`에 있다 (`logs/run_main.sh` → `logs/main.log`, `logs/main/*.log` / `logs/run_m0_rq.sh` → `logs/m0_rq.log` / 합성 데이터 점검 `logs/synth.log`).
M2 관련 결과(M2 공통 실험, RQ2, RQ3, RQ4의 seed 43)는 사전학습 crop을 세 조건 구간으로 제한한 뒤 다시 돌린 것이다
(커밋 7b2de04, `logs/rerun_m2_conditions.sh` → `logs/rerun_conditions.log`, `logs/rerun_conditions/*.log`, 합계 약 50분).
M1 결과와 구간·분할은 첫 실행 그대로이며, 재실행에서 다시 만든 구간 파일도 첫 실행과 같다.
M0와 M0 기준 RQ는 과제 제공 기준 특징으로 바꾼 뒤 다시 돌렸다 (커밋 51cc0ae, `logs/rerun_m0_provided.sh` → `logs/rerun_m0_provided.log`).
513개 구간 2,052개 예측이 제공 저장소(https://github.com/bhyungk/ECE6081-CourseProject)의 `results/baseline/predictions.csv`와 일치한다.

## 데이터 준비

1. [WESAD 공식 페이지](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html)에서 `WESAD.zip`(약 2 GB)을 받는다.
2. `data/raw/WESAD/S2/S2.pkl … S17/S17.pkl`이 되도록 압축을 푼다. (S1, S12는 원본에 없음)

## 실행

순서대로 실행한다. 모든 스크립트는 `--set key=value`로 설정을 덮어쓸 수 있다 (예: `--set m2.pretrain.epochs=30`).

```bash
python scripts/make_windows.py                    # 공통 60초 구간 (모든 모델·RQ가 같은 구간 사용)

python scripts/run_common.py --model m0           # 공통 실험: 모델별 4조건 × LOSO 15-fold
python scripts/run_common.py --model m1
python scripts/run_common.py --model m2
python scripts/make_tables.py                     # 결과표 ① 공통 실험, ② RQ1

python scripts/run_rq2.py                         # 결과표 ③ RQ2 (저장된 M2 fold 모델에 잡음 BVP, 재학습 없음)
python scripts/run_rq3.py                         # 결과표 ④ RQ3 (학습 참가자 내부 3-fold로 w* 선택)
python scripts/run_common.py --model m2 --seed 43 # RQ4 두 번째 구성원 (rq4.bootstrap: true면 --bootstrap 추가)
python scripts/run_rq4.py                         # 결과표 ⑤ RQ4


# 기준 모델(M0)의 RQ1~RQ4 — M2 결과를 덮지 않도록 results/baseline_m0/에 쓴다 (CPU, 1분 안쪽)
mkdir -p results/baseline_m0/predictions && cp results/predictions/m0_seed42.csv results/baseline_m0/predictions/
python scripts/make_tables.py  --results-dir results/baseline_m0 --set rq1.model=m0
python scripts/run_rq2.py --model m0 --results-dir results/baseline_m0
python scripts/run_rq3.py --model m0 --results-dir results/baseline_m0
python scripts/run_common.py --model m0 --seed 43 --bootstrap --results-dir results/baseline_m0
python scripts/run_rq4.py --model m0 --results-dir results/baseline_m0 --set rq4.bootstrap=true

python scripts/make_submission_csv.py             # 제출 CSV 01~06 -> results/submission/
```

RQ4의 교차 신호 쌍 `EDA #1 + BVP #2`, `EDA #2 + BVP #1`과 RQ1 상관 분석(`results/scores/rq1_overlap_vs_gain.csv`)은
저장된 예측 확률만으로 계산한다 (재학습 없음). `run_rq4.py`, `make_tables.py`를 다시 실행하면 같은 값이 나온다.

| 계획서 결과표 | 파일 |
|---|---|
| ① 공통 실험 | `results/tables/table1_common.csv` |
| ② RQ1 | `results/tables/table2_rq1.csv` |
| ③ RQ2 | `results/tables/table3_rq2.csv` |
| ④ RQ3 | `results/tables/table4_rq3.csv` |
| ⑤ RQ4 | `results/tables/table5_rq4.csv` |

안내서가 요구하는 CSV (제출 묶음의 최상위 01~06 = `results/submission/`, `make_submission_csv.py`가 아래 결과 파일에서 만든다):

| 요구 사항 | 제출 CSV | 원본 결과 파일 |
|---|---|---|
| 모델별 구간 예측 | `01_모델별_구간_예측.csv` (공통 실험, RQ2~RQ4 전체, RQ4 구성원 확률 포함) | `results/predictions/`, `results/baseline_m0/predictions/` |
| 참가자별 점수 | `02_참가자별_점수.csv` | `results/scores/scores_per_subject.csv` 등 |
| 융합 성능 차이 (EDA 대비, BVP 대비) | `03_융합_성능_차이.csv` | `results/scores/fusion_diff.csv` |
| 조건별 오류표 (n / N) | `04_조건별_오류표.csv` | `results/scores/error_table.csv`, `error_table_per_subject.csv` |
| RQ1 오류 중복과 융합 이득 | `05_RQ1_오류중복.csv` | `results/scores/rq1_per_subject.csv`, `rq1_overlap_vs_gain.csv` |
| 제외 구간 수와 이유 | `06_구간_채택_제외.csv` | `results/windows/window_summary.csv`, `window_log.csv` |
| 참가자 분할 | — | `results/splits/<run>.csv`, `results/splits/rq3_inner_<run>.csv` |

01의 `실험` 열: 공통 / RQ2_weak(10 dB) / RQ2_strong(0 dB) / RQ3 / RQ4. RQ4의 `eda_2`·`bvp_2`는 두 번째 구성원,
`seed`의 `boot`는 학습 참가자 복원 추출, `EDA_선택가중치`는 RQ3에서 학습 참가자 내부 검증으로 고른 w*다.

### 합성 데이터로 실행 확인

WESAD 없이 전체 흐름이 돌아가는지만 확인한다. **이 결과는 보고서에 쓰지 않는다.**

```bash
python scripts/make_synthetic_wesad.py
SYN="--raw-dir data/synthetic/raw/WESAD --processed-dir data/synthetic/processed --results-dir results/synthetic --models-dir outputs/synthetic/models"
FAST="m1.epochs=2 m2.pretrain.epochs=1 m2.pretrain.crops_per_subject=16 m2.head.epochs=10"
python scripts/make_windows.py $SYN
python scripts/run_common.py --model m0 $SYN
python scripts/run_common.py --model m2 $SYN --set $FAST
python scripts/make_tables.py $SYN
```

## 평가 규칙 요약

- 60초 길이, 60초 간격의 겹치지 않는 구간을 기록 시작점부터 만든다. 구간 안의 원래 라벨이 모두 같은 경우만 사용한다.
- 모든 모델과 조건은 같은 구간을 평가한다. 특징 계산이 실패해도 구간을 빼지 않고 학습 자료 중앙값으로 대체한다.
- 외부 평가는 LOSO(15명). RQ3 가중치는 외부 학습 참가자 내부의 참가자 단위 3-fold로만 정한다.
- 정규화, 결측 대체, 클래스 가중치, 임곗값(0.5 고정)에 평가 참가자 정보를 쓰지 않는다.
- M2 사전학습은 학습 참가자 기록 중 Baseline·Stress·Amusement 단일 조건 구간 안에서만 60초 구간을 무작위로 뽑는다. 조건 라벨은 구간 선택에만 쓰고 학습 목표로 쓰지 않으며, 평가 참가자의 기록은 쓰지 않는다.
- 하이퍼파라미터는 `configs/experiments.yaml` 값으로 실험 전에 고정했고 내부 검증이나 평가 결과로 탐색하지 않았다. 내부 3-fold는 RQ3 가중치 선택에만 쓴다.
- 참가자 ID, 시간, 구간 ID, 정답 라벨은 입력 특징에 넣지 않는다.

## 팀원별 기여

| 이름 | 담당 |
|---|---|
| 22251042 김자연 | WESAD 손목 신호와 조건 라벨의 시간을 맞추고 60초 구간의 채택·제외 기준을 적용했다. 과제 제공 기준 모델(M0)을 명세대로 구현해 제공 결과와 예측이 일치함을 검증하고 조건별 오탐·누락을 점검했다. |
| 22261569 정휘종 | 1D-ResNet 지도학습 모델(M1)과 교차 모달 JEPA 모델(M2)을 구현했다. 양방향 사전학습과 인코더 동결을 점검하고 단일 신호·융합 조건별 모델 학습을 담당했다. |
| 22261724 정역하 | 참가자 단위 LOSO와 내부 검증을 구성했다. RQ1~RQ4에서 오류 중복, BVP 잡음, 융합 가중치, 앙상블을 비교하고 참가자별 결과를 보고서 표와 제출 CSV로 정리했다. |

## 외부 코드·도구 사용 범위

- M0 특징과 평가 절차는 과제 제공 시작 코드(https://github.com/bhyungk/ECE6081-CourseProject)의 명세를 따라 구현했다. 결측 대체·표준화·로지스틱 회귀·내부 분할은 scikit-learn, 신호 처리는 SciPy·NumPy, 신경망은 PyTorch, 결과 집계는 pandas를 사용했다.
- Claude(Anthropic)는 팀이 설계한 모델 구조(M0~M2)와 실험 계획에 따라 데이터 처리·학습·평가 코드를 작성하는 데 사용했다.
