# 발표 이전 실험 결과 (시드 미고정)

모두 2-bit ResNet-56 대체 모델, CIFAR-10. 값은 `asr_percent` (전이 공격 성공률 %).
이 폴더의 값은 원 코드 `evaluate.py`로 평가한 값이다. 타겟의 학습 시 정규화로 다시 평가한 값은 같은 이름의 파일로 `results/fixed_norm/presentation/`에 있다(`docs/EXPERIMENTS.md` 10절).
`*_whitebox.csv`는 적대 이미지를 새로 만든 대체 모델만 기록되어 있어 일부 모델이 빠져 있다.

| 파일 | 대체 모델 (ID) | 공격 | 타겟 | 쓰인 수치 (타겟 평균, 평균 ± 표준편차) |
|---|---|---|---|---|
| `p0_default_and_epochs.csv` | FP32, QAA 전, 기본 1 epoch 120603~120610, 3 epoch 120631~3, 5 epoch 120651~3, 10 epoch 1206101~3 | PGD, MI-FGSM | 기본 5종 | PGD: FP32 42.53, QAA 전 66.39, 기본 71.24 ± 1.97, 3/5/10 epoch 73.88 / 76.06 / 77.00. MI-FGSM: 기본 71.56 ± 1.78 |
| `p0_const_5epoch.csv` | 120661~3 (`--epochs 5 --sched const`) | PGD | 기본 5종 | 71.14 ± 1.54 |
| `p0_cositer_1epoch_4attacks.csv` | 120671~3 (`--sched cos_iter`) | PGD, MI-FGSM, CI-FGSM, FIA | 기본 5종 | PGD 77.69 ± 0.60, MI-FGSM 76.71 ± 0.52, FIA 69.22 ± 1.41, CI-FGSM 47.36 ± 0.56 |
| `p0_default_fia_cifgsm.csv` | 기본 1 epoch 120603~5 (기존 체크포인트로 재평가) | FIA, CI-FGSM | 기본 5종 | FIA 64.56 ± 1.99, CI-FGSM 46.93 ± 0.95 |
| `p0_cositer_5epoch.csv` | 120681~3 (`--epochs 5 --sched cos_iter`) | PGD | 기본 5종 | 77.40 ± 0.27 |
| `p0_holdout_targets.csv` | 기본 120603~120610, cos_iter 120671~3 | PGD | 보류 8종 (`docs/HOLDOUT_TARGETS.md`) | 기본 71.68 ± 1.92 → cos_iter 77.92 ± 0.56 |

`p0_default_fia_cifgsm.csv`는 발표에 쓴 값의 원본 파일이 빠져 있어, 같은 체크포인트(120603~5)로 다시 평가해 만든 것이다. 재평가 값이 발표 값과 소수 둘째 자리까지 같다. 이 실행은 `--out_whitebox`로 별도 파일을 남겼으나 화이트박스 값은 비교에 쓰지 않아 포함하지 않았다.

재생성 명령: `python run_matrix.py --attacks fia ci_fgsm --skip_baselines --qaa_ids 120603 120604 120605 --out p0_default_fia_cifgsm.csv --out_whitebox p0_default_fia_cifgsm_whitebox.csv`
