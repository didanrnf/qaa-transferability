# qaa-transferability

경량화(저비트 양자화) 모델을 대체 모델로 쓰는 전이 공격 **QAA(Quantization Aware Attack)** 에서,
양자화 인지 미세조정의 학습률 조건이 공격 성공률에 미치는 영향과 그 원인을 분석한 저장소입니다.

> 국립한밭대학교 사물인터넷 Project 2 · 주제: 경량화 기법과 보안

## 1. 주제와 선정 논문

| 항목 | 내용 |
|---|---|
| 주제 | 경량화(저비트 양자화) 모델이 적대적 공격에 미치는 영향 |
| 선정 논문 | Y. Yang et al., "Quantization Aware Attack: Enhancing Transferable Adversarial Attacks by Model Quantization," *IEEE Transactions on Information Forensics and Security*, 2024. [arXiv:2305.05875](https://arxiv.org/abs/2305.05875) |
| 원본 저장소 | https://github.com/yyl-github-1896/QAA (MIT License) |

QAA는 저비트 양자화 모델(CIFAR-10에서는 ResNet-56, 2-bit APoT)을 대체 모델로 삼고,
활성값을 저비트와 32-bit로 번갈아 쓰는 미세조정(1 epoch)을 거쳐 전이 공격의 성공률을 높인다.

## 2. 이 저장소가 한 일과 결과

**무엇을 바꿨나.** 원 코드의 CIFAR-10 기본 설정은 1 epoch 미세조정 동안 학습률 0.04를 그대로 쓴다(스케줄러가 epoch 단위로만 갱신된다).
이 저장소는 다른 조건은 그대로 두고 미세조정 학습률의 크기와 스케줄만 바꿔 비교했다.

**무엇이 좋아졌나.** 수치는 PGD(ε=8/255) 전이 공격 성공률(%), 타겟 5종 평균, 평균 ± 표준편차이다.

| 대체 모델 비트폭 | 미세조정 없음 | 기본값 (0.04 고정) | cos_iter (0.04 → 0) | 0.001 고정 |
|---|---|---|---|---|
| 2-bit (시드 5개) | 66.39 | 70.97 ± 1.79 | 77.35 ± 0.88 | **79.43 ± 0.47** |
| 3-bit (시드 3개) | 66.59 | 66.84 ± 1.21 | **71.63 ± 1.49** | 71.14 ± 0.56 |
| 4-bit (시드 3개) | 54.45 | 61.07 ± 3.87 | **63.12 ± 1.56** | 57.18 ± 0.16 |

1. 기본 설정은 2-bit에서 공격 성공률을 6.4 ~ 8.5%p 낮게 만든다. 학습 비용은 같다(1 epoch).
2. 끝 학습률이 0.004 이하이면 감쇠 모양(코사인·직선·지수·계단)과 시작 학습률(×0.25 ~ ×2)은 결과에 거의 영향을 주지 않는다.
3. 원인은 큰 학습률이 마지막 가중치에 남기는 SGD 노이즈이다. 기본 설정으로 다시 학습하면서(시드 1~3) 마지막 195번 업데이트의 가중치를 평균하기만 해도, 같은 학습의 최종 가중치 대비 69.22 → 78.59로 회복된다(+9.37%p, p=0.003). 공개 설정 모델(시드 1~5)에 BN 통계 재계산만 하면 70.97 → 74.05(+3.08%p, p=0.030)이다.
4. 최적 고정 학습률은 비트폭에 따라 다르다(2-bit는 0.001이 최고, 4-bit에서는 너무 작다). 크게 시작해 0으로 줄이는 cos_iter는 세 비트폭 모두에서 기본값보다 높다.
5. 2-bit QAA 전 모델은 32-bit 활성값 모드 정확도가 10.45%이다. 미세조정 없이 BN 통계만 재계산해도 70.26%로, 기본 설정 QAA(70.97%, 시드 1~5)와 비슷한 수준이 된다.

![고정 학습률에 따른 전이 공격 성공률과 대체 모델 정확도](figures/fig_const_lr.png)

![비트폭별 비교](figures/fig_bitwidth.png)

전체 수치와 실험 ID는 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)에 있다.

**한계.** CIFAR-10, ResNet-56 대체 모델 하나, 1 ~ 3단계는 PGD 공격만 사용했다. 3·4-bit는 시드 3개이고, 3·4-bit의 QAA 전 모델은 이 연구에서 30 epoch로 직접 학습했다(2-bit는 원 저자 제공). 시드를 고정해도 cuDNN 비결정성 때문에 재실행 결과가 조금 달라질 수 있다(학습률이 큰 설정에서 같은 시드 재학습 시 최대 약 3.1%p).

## 3. 실행 방법

### 3.1 환경

| 항목 | 실험에 사용한 버전 |
|---|---|
| OS | Windows, Anaconda (가상환경 이름 `qaa_env`) |
| Python | 3.10.22 |
| PyTorch / torchvision | 2.7.1+cu118 / 0.22.1+cu118 (CUDA 11.8) |
| GPU | NVIDIA GeForce RTX 4070 SUPER 1장 |

그 밖의 패키지는 원 저장소의 Requirements(numpy, pandas, Pillow, robustbench, tqdm)를 따른다.
그림 생성 스크립트(`analysis/`)는 pandas, numpy, matplotlib 만 필요하다.

설치 중 겪은 문제와 해결(위 환경 기준):
- robustbench 설치가 빌드 단계에서 실패하면 먼저 `pip install "setuptools<70"`을 실행한다.
- `autoattack`은 PyPI 대신 `pip install https://github.com/fra31/auto-attack/archive/master.zip`으로 설치한다.

소요 시간(위 GPU 기준): 1 epoch 미세조정 약 40초, 대체 모델 하나의 PGD 공격 + 타겟 5종 평가 약 4분.

### 3.2 데이터와 사전학습 모델

1. 원 저장소를 받는다: `git clone https://github.com/yyl-github-1896/QAA`
2. 원 저장소 README의 CIFAR-10 사전학습 모델을 받아 `QAA/CIFAR-10/checkpoints/`에 푼다. 다음 경로가 있어야 한다.
   - `checkpoints/apot/resnet56_2bit/model_best.pth.tar` (QAA 전 2-bit 대체 모델)
   - `checkpoints/apot/resnet56_32bit/model_best.pth.tar` (32-bit 대체 모델)
   - `checkpoints/fp/resnet18.pt`, `resnet50.pt`, `vgg19_bn.pt`, `densenet121.pt`, `mobilenet_v2.pt` (타겟 모델)
3. CIFAR-10 데이터는 처음 실행할 때 `CIFAR-10/data/`에 자동으로 내려받아진다.

### 3.3 이 저장소 파일 설치

`code/` 안의 `.py` 파일 5개를 원 저장소의 `CIFAR-10/` 폴더에 복사한다. `train.py`는 원본을 덮어쓰므로 먼저 백업한다
(원본 대비 변경분은 `code/train.py.patch`). 일괄 실행을 쓰려면 `scripts/` 아래의 `.bat` 파일도 `CIFAR-10/`에 복사한다.

| 파일 | 역할 |
|---|---|
| `train.py` | 원본 + 학습률 옵션. 추가 옵션을 주지 않으면 원본과 같은 학습을 한다 |
| `run_matrix.py` | 대체 모델별 공격(`attack.py`) → 타겟별 평가(`evaluate.py`) → CSV |
| `bn_recal.py` | 가중치는 그대로 두고 BN 통계만 다시 계산해 `<ID>bn`으로 저장 |
| `analyze_stage2.py`, `s2_common.py` | 대체 모델의 모드별 정확도, 입력 기울기 정렬, 가중치 변화 측정 |

`train.py`에 추가한 옵션

| 옵션 | 의미 |
|---|---|
| `--sched {cosine,const,cos_iter,linear_iter,step_iter,exp_iter}` | `cosine`: 원본(epoch 단위, 1 epoch에서는 0.04 고정) · `const`: 고정 · `*_iter`: 반복(iteration) 단위 감쇠 |
| `--lr_scale X` | 세 파라미터 그룹(가중치 0.04, act_alpha 0.1, wgt_alpha 0.02)의 학습률에 모두 곱하는 배율 |
| `--end_ratio R`, `--drop_at P` | 감쇠의 끝 학습률 비율, 계단식 감쇠의 지점 |
| `--seed N` | 난수 시드 고정 |
| `--avg_last N` | 마지막 N번 업데이트의 가중치 평균을 `<ID>avg`로 저장 |
| `--qat_from <32-bit 체크포인트>` | 32-bit 모델에서 시작해 `--bit` 비트 양자화 모델(QAA 전 모델)을 학습 |

### 3.4 명령어 (`CIFAR-10/` 폴더에서 실행)

가장 작은 예: 대체 모델 하나를 미세조정하고 평가한다(약 5분).

```bash
# 기본 설정(0.04 고정)과 제안 설정(cos_iter)으로 각각 미세조정. 결과: checkpoints/apot/resnet56_2bit_stochastic_<ID>/
python train.py --stochastic 1 --epochs 1 --seed 1 --ckpt_id 13011 --sched cosine   --device 0
python train.py --stochastic 1 --epochs 1 --seed 1 --ckpt_id 13001 --sched cos_iter --device 0

# 공격 이미지 생성 + 타겟 5종 평가 → CSV
python run_matrix.py --attacks pgd --qaa_ids 13011 13001 --out results.csv --out_whitebox results_whitebox.csv
```

`results.csv`의 `asr_percent`를 대체 모델별로 평균한 값이 위 표의 수치에 해당한다.

전체 재현(Windows, Anaconda Prompt에서 `conda activate qaa_env` 후 실행). 끊기면 같은 파일을 다시 실행하면 끝난 학습과 공격은 건너뛴다.

| 순서 | 실행 | 내용 | 결과 파일 | 시간 |
|---|---|---|---|---|
| 1 | `stage1_A.bat` | 설정 00 ~ 06 × 시드 1 ~ 3 | `results_s1A*.csv` | 약 1시간 45분 |
| 2 | `stage1_B.bat` | 설정 07 ~ 14 × 시드 1 ~ 3 | `results_s1B*.csv` | 약 2시간 |
| 3 | `stage1_C.bat` | 학습률 0 대조군, 설정 00·01·02·13의 시드 4·5 | `results_s1C*.csv` | 약 50분 |
| 4 | `stage2.bat` (1 ~ 3 이후) | 가중치 평균, BN 재계산, 내부 지표, 재공격 | `stage2_metrics.csv`, `results_s2*.csv` | 약 2시간 10분 |
| 5 | `stage3.bat` | 3·4-bit QAA 전 모델 학습(30 epoch) → 미세조정 → 평가 → 내부 지표 | `results_s3_*bit*.csv`, `stage3_metrics_*bit.csv` | 약 3시간 30분 |
| 6 | `stage3_lr0.bat` (5 이후) | 3·4-bit 학습률 0 대조군 | `results_s3_*bit_lr0*.csv` | 약 12분 |

Linux 등에서는 `.bat` 안의 `python ...` 줄을 그대로 실행하면 된다. 각 설정의 옵션은 `docs/EXPERIMENTS.md`의 표에 있다.

그림 다시 그리기(저장소 루트에서, GPU 불필요):

```bash
python analysis/make_stage1_figs.py results/stage1 figures
python analysis/make_stage2_figs.py results/stage2 figures results/stage1
python analysis/make_stage3_figs.py results/stage1 results/stage3 figures
python analysis/make_column_figs.py results figures   # 논문(2단)에 넣는 단 폭 그림 3종: *_col.png
```

### 3.5 알아 둘 점

- 원 코드의 `--stochastic`, `--resume`은 `type=bool`이라 `0`을 넣어도 켜진다. 끄려면 빈 문자열(`--stochastic ""`)을 주거나 `--qat_from`을 쓴다.
- 공격 성공률은 `1 − 타겟 정확도`로 계산되므로 타겟의 정상 오류(약 7%)가 포함된다.
- 원 코드의 평가는 입력 정규화 표준편차로 (0.2023, 0.1994, 0.2010)을 쓴다. 타겟 모델 학습 설정(0.2471, 0.2435, 0.2616)과 달라 타겟 정상 정확도가 약 0.5 ~ 0.9%p 낮게 나온다. 모든 조건에 같게 적용되므로 그대로 두었다.
- `--ckpt_id`가 같으면 체크포인트와 적대 이미지를 덮어쓰거나 재사용한다. 설정을 바꿀 때는 ID를 바꾼다.

## 4. 수행 내역

| 구분 | 내용 |
|---|---|
| 구동·재현 | 원 코드로 CIFAR-10 QAA를 재현했다. PGD 타겟 5종 평균: 32-bit 대체 모델 42.53(원 논문 42.80), QAA 71.24 ± 1.97(시드 8개, 원 논문 72.25) |
| 수정 | `train.py`에 위 표의 옵션과 학습률·손실 기록(`lr_trace.csv`, `train_meta.json`)을 추가 |
| 추가 | `run_matrix.py`, `bn_recal.py`, `analyze_stage2.py`, `s2_common.py`, 단계별 실행 파일, 그림 생성 스크립트 |
| 확장 실험 | 발표 이전: epoch 수, 공격 4종, 보류 타겟 8종 · 1단계: 학습률 설정 15종 · 2단계: 원인 분석(가중치 평균, BN 재계산, 내부 지표) · 3단계: 3·4-bit |

## 5. 폴더 구성

| 경로 | 내용 |
|---|---|
| `code/` | `CIFAR-10/` 폴더에 넣을 파이썬 파일과 `train.py` 패치 |
| `scripts/stage1`, `stage2`, `stage3` | 단계별 일괄 실행 파일(Windows) |
| `results/presentation`, `stage1`, `stage2`, `stage3` | 실험 결과 CSV 원본 |
| `analysis/` | 결과 CSV로 그림을 그리는 스크립트 |
| `figures/` | 그림 5장 |
| `docs/EXPERIMENTS.md` | 실험 등록부: ID, 옵션, 결과, 단계별 결론 |
| `docs/HOLDOUT_TARGETS.md` | 보류 타겟 8종 평가에 쓴 `utils.py` 수정 내용 |

발표 이전 실험(epoch 수, 공격 4종, 보류 타겟)의 결과는 `results/presentation/`에 있다.

## 6. 라이선스와 출처

- `code/train.py`, `code/train.py.patch`는 원 저장소 [QAA](https://github.com/yyl-github-1896/QAA)의 `CIFAR-10/train.py`를 수정한 것이다.
  원 저장소는 MIT 라이선스이며, 저작권 고지와 라이선스 전문을 `LICENSE-QAA`에 그대로 포함했다.
- `code/s2_common.py`의 모델 로딩은 원 저장소 `utils.py`의 방식을 따른다.
- 그 밖의 원 코드와 사전학습 모델은 이 저장소에 복사하지 않았다. 실행하려면 원 저장소가 필요하다.
- 모든 실험은 연구 목적으로 CIFAR-10에서 학습한 모델에만 수행했다.
