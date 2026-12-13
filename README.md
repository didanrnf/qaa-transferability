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

**무엇을 바꿨나.** 원 코드의 CIFAR-10 기본 설정(아래 표의 "기본값")은 1 epoch 미세조정 동안 학습률 0.04를 그대로 쓴다(스케줄러가 epoch 단위로만 갱신된다).
이 저장소는 대체 모델, 학습 데이터, 갱신 횟수(391회), 공격 방법은 그대로 두고 미세조정 학습률의 크기와 스케줄만 바꿔 비교했다.
학습률을 바꿀 때는 세 파라미터 그룹(가중치 0.04, 절단 임계값 act_alpha 0.1 · wgt_alpha 0.02)에 같은 배율을 곱했다. 예를 들어 "0.001 고정"은 가중치 0.001, 절단 임계값 0.0025 · 0.0005이다.

**수치 읽는 법.** 값은 전이 공격 성공률(%)이고 모든 공격의 섭동 한도는 L∞ 8/255이다. 대체 모델(시드)마다 타겟 평균을 구한 뒤 시드 평균 ± 표준편차로 적었다.
조건 비교는 같은 시드끼리 짝지은 t-검정이다. `cos_iter`는 학습률을 0.04에서 0까지 반복(iteration) 단위 코사인으로 줄이는 설정이다.
시드는 같은 QAA 전 모델에서 시작하는 미세조정의 난수(데이터 순서, 증강)를 정한다. QAA 전 모델의 학습을 반복한 것은 아니고, 공격의 무작위 초기화는 고정하지 않았다.

**평가 기준(중요).** 이 절의 수치는 원 코드의 평가에서 두 가지를 바로잡은 값이다(`results/fixed_norm/`).

1. 타겟 입력 정규화(8단계): 원 코드 `evaluate.py`는 대체 모델용 표준편차 (0.2023, 0.1994, 0.2010)를 타겟에도 쓰는데, 타겟은 (0.2471, 0.2435, 0.2616)으로 학습되었다. 타겟의 학습 시 값으로 평가했다.
2. PGD의 섭동 한도(9단계): 원 코드는 적대 이미지를 8비트로 저장할 때 소수점 아래를 버려서, 저장된 PGD 이미지는 일부 픽셀에서 정상 이미지와 9/255만큼 다르다(다른 공격은 8 이하). 저장된 PGD 이미지를 정상 이미지 기준 ±8 안으로 자른 뒤 평가했다. 평가에 쓴 모든 이미지의 최대 픽셀 차이는 8 이하이다.

1 ~ 7단계는 원 코드 그대로 평가했고(`results/presentation`, `results/stage1` ~ `stage7`), 8·9단계에서 저장해 둔 적대 이미지를 다시 평가했다(2.4절). 다시 학습하거나 공격하지는 않았다.
원 코드로 평가한 값의 요약은 `results/summary_orig_norm/`에, 단계별 기록은 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) 1 ~ 9절에 그대로 있다.

### 2.1 비트폭별 결과 (PGD, 타겟 5종 평균)

| 대체 모델 | QAA 전, 단일 모드 | QAA 전, 교대 모드 | 기본값 (0.04 고정) | cos_iter (0.04 → 0) | 0.001 고정 |
|---|---|---|---|---|---|
| 2-bit (시드 5개) | 65.88 | 48.13 | 70.59 ± 1.97 | 77.29 ± 0.76 | **79.29 ± 0.46** |
| 2-bit\* (시드 3개) | 66.71 | 63.28 | 68.89 ± 1.25 | 74.71 ± 1.00 | **77.39 ± 0.25** |
| 3-bit (시드 5개) | 66.47 | 68.85 | 66.54 ± 1.14 | **71.63 ± 1.16** | 71.32 ± 0.62 |
| 4-bit (시드 3개) | 53.97 | 54.04 | 60.41 ± 3.82 | **62.94 ± 1.54** | 56.92 ± 0.13 |

QAA 전: 미세조정하지 않은 모델을 저비트 모드만으로(단일 모드), 또는 두 활성값 모드를 번갈아(교대 모드, 학습률 0에 해당) 공격한 값.
2-bit\*: 이 연구에서 직접 학습한 2-bit QAA 전 모델(2-bit는 원 저자 제공 모델). 3-bit와 4-bit의 QAA 전 모델도 직접 학습했다.

### 2.2 비트폭 3종 × 공격 4종 (타겟 5종 평균, 마지막 열은 보류 타겟 8종)

| 비트폭 | 공격 | 기본값 (0.04 고정) | 가장 좋은 고정 학습률 (그 값) | cos_iter | cos_iter − 기본값 (p) | 보류 타겟 8종: cos_iter − 기본값 (p) |
|---|---|---|---|---|---|---|
| 2 | PGD | 70.59 ± 1.97 | **79.29 ± 0.46** (0.001) | 77.29 ± 0.76 | +6.70 (p=0.004) | +6.37 (p=0.004) |
| 2 | MI-FGSM | 71.39 ± 1.99 | 76.06 ± 0.34 (0.01) | **76.92 ± 0.29** | +5.54 (p=0.004) | +5.23 (p=0.004) |
| 2 | CI-FGSM | 44.57 ± 1.32 | 44.93 ± 0.58 (0.01) | **46.85 ± 0.36** | +2.28 (p=0.030) | +2.37 (p=0.017) |
| 2 | FIA | 61.33 ± 1.99 | **68.79 ± 0.24** (0.001) | 67.59 ± 1.29 | +6.27 (p=0.001) | +6.00 (p=0.001) |
| 3 | PGD | 66.54 ± 1.14 | **72.30 ± 0.36** (0.0004) | 71.63 ± 1.16 | +5.09 (p=0.003) | +5.19 (p=0.001) |
| 3 | MI-FGSM | 70.73 ± 1.66 | **77.34 ± 0.14** (0.0004) | 76.32 ± 0.62 | +5.59 (p=0.001) | +5.43 (p=0.002) |
| 3 | CI-FGSM | 48.93 ± 1.20 | 48.93 ± 1.20 (0.04) | **51.34 ± 0.42** | +2.41 (p=0.004) | +2.30 (p=0.007) |
| 3 | FIA | 61.86 ± 2.03 | **71.99 ± 0.42** (0.001) | 68.62 ± 0.85 | +6.76 (p=0.002) | +6.59 (p=0.003) |
| 4 | PGD | 60.41 ± 3.82 | 60.41 ± 3.82 (0.04) | **62.94 ± 1.54** | +2.53 (p=0.20) | +2.55 (p=0.19) |
| 4 | MI-FGSM | 67.42 ± 1.08 | 70.37 ± 0.16 (0.0004) | **72.44 ± 0.42** | +5.01 (p=0.010) | +4.35 (p=0.015) |
| 4 | CI-FGSM | 48.49 ± 0.63 | 48.49 ± 0.63 (0.04) | **50.18 ± 0.28** | +1.69 (p=0.084) | +1.55 (p=0.069) |
| 4 | FIA | 61.43 ± 3.22 | **67.41 ± 0.24** (0.001) | 67.12 ± 2.52 | +5.69 (p=0.23) | +5.51 (p=0.23) |

가장 좋은 고정 학습률: 0.0004, 0.001, 0.004, 0.01, 0.04 중 평균이 가장 높은 것. 시드는 2-bit 5개(0.0004와 0.01 고정은 3개), 3-bit 5개, 4-bit 3개.
굵은 글씨는 가장 좋은 고정 학습률과 cos_iter 중 평균이 높은 쪽이다. 보류 타겟 8종으로 집계해도 가장 좋은 고정 학습률은 12개 조합 모두에서 같다.

### 2.3 알아낸 것

1. 기본값은 2-bit PGD에서 cos_iter보다 6.70%p(95% 신뢰구간 3.54 ~ 9.85, p=0.004), 0.001 고정보다 8.70%p(6.33 ~ 11.07, p<0.001) 낮다. 미세조정 갱신 횟수는 같다(1 epoch, 391회).
2. 2-bit PGD에서 끝 학습률이 0.004 이하이면 감쇠 모양(코사인·직선·지수·계단, 76.91 ~ 77.59)과 시작 학습률(×0.25 ~ ×2, 77.22 ~ 78.07)에 따른 차이는 작다. MI-FGSM과 CI-FGSM에서도 직선·지수 감쇠와 cos_iter의 평균 차이는 0.8%p 이내이고, FIA에서는 1.5%p 이내이다.
3. 기본 설정으로 다시 학습한 같은 실행(시드 1 ~ 3)에서 네 조건을 비교했다: 최종 상태 68.92 → BN 통계만 재계산 73.36(+4.44%p, p=0.060) → 마지막 195번 갱신의 모델 상태 평균 78.61(+9.69%p, p=0.003) → 평균 + BN 재계산 79.40(+10.48%p, p=0.002). 둘 다 BN을 재계산한 조건끼리는 평균한 쪽이 6.03%p 높다(95% 신뢰구간 2.26 ~ 9.81, p=0.020). 원래의 시드 1 ~ 5 모델에 BN 재계산만 하면 70.59 → 74.04(+3.45%p, p=0.031)이다. **최종 모델 상태를 구성하는 방식**(BN 통계의 어긋남 포함)이 전이성에 영향을 준다는 해석을 지지한다. 다만 평균은 가중치·절단 임계값·BN의 파라미터와 이동 통계를 함께 평균하고 해의 위치도 바꾸므로, 원인을 특정 파라미터 그룹이나 특정 종류의 잡음으로 단정할 수는 없다. 가중치 평균이 전이성을 높인다는 것 자체는 선행 연구(LGV-SWA 등)에 알려져 있다.
4. 평균이 가장 높은 고정 학습률은 비트폭과 공격 방법에 따라 0.0004에서 0.04까지 달라진다(2.2절 표). 2-bit PGD에서 가장 높은 0.001 고정은 2-bit MI-FGSM에서 cos_iter보다 2.15%p 낮고(p<0.001), 2-bit CI-FGSM에서는 기본값보다도 2.03%p 낮으며(p=0.031), 4-bit PGD에서는 cos_iter보다 6.02%p 낮다(p=0.023). 반대로 FIA에서는 세 비트폭 모두 0.001 고정이 가장 높다(cos_iter 대비 2-bit +1.20%p(p=0.13), 3-bit +3.38%p(p=0.002), 4-bit +0.29%p(p=0.85)).
5. cos_iter는 12개 조합 모두에서 기본값보다 평균이 높다. 이 차이는 9개 조합에서 p<0.05이고, 12개 비교에 Holm 보정을 하면 8개 조합(2-bit의 PGD·MI-FGSM·FIA, 3-bit의 공격 4종, 4-bit의 MI-FGSM)에서 유의하다. 4-bit MI-FGSM은 보정 p=0.0499로 경계에 있다. 보류 타겟 8종으로 집계하면 12/12, p<0.05 9개, Holm 보정 후 7개(4-bit MI-FGSM 제외)이다. Holm 보정은 기본 타겟의 성공률, 보류 타겟의 성공률, 기본 타겟의 조건부 성공률 각각에 대해 12개 비교를 한 묶음으로 적용했다.
6. 고정 학습률 5종과 cos_iter의 여섯 선택지 중 평균이 가장 높은 것과의 차이는 cos_iter가 최대 3.38%p(3-bit FIA, 평균 0.71%p, 6개 조합에서 1위)이고, 고정 학습률은 값에 따라 최대 5.86 ~ 10.13%p이다. 이 값은 비교한 여섯 조건과 12개 조합 안에서 **관측된** 차이이며, 비교하지 않은 학습률이나 다른 환경에서의 상한이 아니다.
7. 정상 영상을 맞힌 표본만으로 계산한 조건부 성공률로 집계해도 5·6의 결론은 같다(12/12, 9개, 8개, 가장 좋은 고정 학습률 동일; cos_iter 최대 차이 3.58%p). 조건부 성공률은 전체 기준보다 세트 평균 2.23%p 낮다.
8. 2-bit의 세 조건을 보류 타겟 8종과 다른 공격으로 평가해도(시드 5개) cos_iter는 기본값보다 높다: PGD 보류 타겟 71.02 → 77.38(+6.37%p, p=0.004), FIA 61.33 → 67.59(+6.27%p, p=0.001). 0.001 고정은 PGD 보류 타겟(79.25 ± 0.52)과 FIA(68.79 ± 0.24)에서는 세 조건 중 가장 높다.
9. 직접 학습한 2-bit QAA 전 모델(32-bit 모드 정확도 63.20%, 원 저자 제공 모델은 10.45%)에서도 PGD의 조건 순서는 같다: 기본값 68.89 → cos_iter 74.71(+5.82%p, p=0.042) → 0.001 고정 77.39(기본값 대비 +8.49%p, p=0.005). 0.001 고정과 cos_iter의 차이(+2.68%p)는 p=0.065이다.
10. 3·4-bit의 FIA에서는 미세조정하지 않은 QAA 전 모델(71.82, 68.20)을 넘은 조건이 3-bit의 0.0004·0.001 고정(71.90, 71.99)뿐이다. cos_iter(68.62, 67.12)와 기본값(61.86, 61.43)은 QAA 전 모델보다 낮다. 기본값은 2-bit FIA(61.33, QAA 전 63.59)와 3-bit MI-FGSM(70.73, QAA 전 74.48)에서도 QAA 전 모델보다 낮다.
11. 원 저자 제공 2-bit QAA 전 모델은 32-bit 활성값 모드 정확도가 10.45%이다. 미세조정 없이 BN 통계만 재계산해도 성공률이 70.40%로, 기본 설정 QAA(70.59%, 시드 1 ~ 5)와 비슷한 수준이 된다.

정리하면, 통계적으로 가장 분명한 결과는 기본 타겟과 보류 타겟 모두에서 Holm 보정 후 유의한 7개 조합(2-bit의 PGD·MI-FGSM·FIA, 3-bit의 공격 4종)에서 학습률 0.04를 1 epoch 내내 유지하는 정책이 반복 단위 감쇠보다 불리하다는 것이다.
3-bit CI-FGSM처럼 고정 학습률 중에서는 0.04가 가장 높은 조합도 있으므로, 이 결과는 0.04라는 값 자체보다 그 값을 끝까지 유지하는 정책에 관한 것이다.
비트폭과 공격마다 학습률을 탐색할 수 없다면, 평가한 범위에서는 반복 단위 감쇠(cos_iter)가 실용적인 기본 설정 후보이다. 4-bit는 시드 3개의 결과이다.

![고정 학습률에 따른 전이 공격 성공률과 대체 모델 정확도](figures/fig_const_lr.png)

![비트폭별 비교](figures/fig_bitwidth.png)

![개입 실험: 모델 상태 평균과 BN 통계 재계산](figures/fig_interventions.png)

아래 그림은 고정 학습률의 성공률을 같은 비트폭·공격의 cos_iter 성공률과의 차이로 나타낸 것이다(점은 시드별 값, 선은 평균).

![고정 학습률과 cos_iter의 차이: 비트폭 3종 × 공격 4종](figures/fig_lr_by_attack_col.png)

`figures/`의 그림은 모두 바로잡은 평가 값(`results/fixed_norm`)으로 그렸다.
전체 수치와 실험 ID는 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)에, 위 표의 값을 결과 CSV에서 다시 계산한 요약은 `results/summary/`에 있다.

### 2.4 평가 절차 재점검 (8·9단계)

대체 모델의 학습과 적대 이미지 생성은 타겟의 정규화와 무관하므로, 저장해 둔 적대 이미지(`adv_imgs/.../images.npy`) 453세트를 다시 평가했다(`code/reeval_norm.py`, 학습·공격 없음).

**8단계: 타겟 입력 정규화.**

- 검산: 원 코드와 같은 정규화(orig)로 다시 평가한 값은 기존 결과 CSV의 2,560개 행과 모두 짝지어졌고 차이는 최대 0.07%p였다.
- 타겟 정상 정확도: 기본 5종 92.59 ~ 93.27%(orig) → 93.07 ~ 94.06%(fixed), 보류 8종 91.33 ~ 93.78% → 92.39 ~ 94.21%.
- 세트별 평균 성공률의 변화(fixed − orig, 기본 타겟 5종, PGD는 자르기 전):

| 공격 | 세트 수 | fixed − orig 평균 | 최소 | 최대 |
|---|---|---|---|---|
| PGD | 169 | −0.03 | −2.61 | +0.93 |
| MI-FGSM | 104 | +0.60 | −1.57 | +1.40 |
| CI-FGSM | 90 | −0.04 | −1.84 | +0.68 |
| FIA | 90 | −1.53 | −3.13 | −1.02 |
| 전체 | 453 | −0.18 | −3.13 | +1.40 |

- 기울기 정렬 지표도 타겟 기울기를 fixed 정규화로 다시 계산했다(2-bit 53개 모델(미세조정한 모델 52개 + QAA 전 모델에 BN만 재계산한 1개)의 상관 r = 0.87, orig에서도 0.87).
- 이때 빠져 있던 대조군(재학습한 기본 설정의 최종 상태에 BN만 재계산, `1316xbn`)도 추가했다(2.3절의 3).

**9단계: PGD 이미지의 섭동 한도.**

- 원 코드 `attack.py`는 적대 이미지를 `tensor.mul(255).byte()`로 저장한다. 이 변환은 소수점 아래를 버리므로, ε 경계(x − 8/255)에 놓인 픽셀이 부동소수 오차로 한 단계 더 내려갈 수 있다.
- 저장된 PGD 이미지 169세트는 모두 최대 픽셀 차이가 9였다. 세트당 10,000장 중 평균 8,402장(8,285 ~ 8,490장)에 한도를 넘는 픽셀이 있고, 그 픽셀은 전체의 0.57 ~ 0.85%(평균 0.73%)이다. MI-FGSM, CI-FGSM, FIA의 이미지는 모두 8 이하였다.
- `reeval_norm.py --project 8`로 각 픽셀을 [정상 − 8, 정상 + 8] 안으로 자른 뒤 타겟 13종에 다시 평가했다(자른 뒤 최대 차이 8).
- 자른 뒤 세트별 평균 성공률은 0.05 ~ 0.14%p(평균 0.10%p) 낮아졌다. 자르기 전후 세트 평균의 상관은 0.99999 이상이고, 2-bit 학습률 조건 15종의 순서와 12개 조합의 집계(12/12, 9개, 8개, 최대 차이 3.38%p, 가장 좋은 고정 학습률)는 그대로이다.
- 세트별 자르기 전후 값은 `results/summary/summary_s9_projection.csv`에 있다.

두 가지를 바로잡기 전(orig)과 후(fixed)의 12개 조합 집계: cos_iter > 기본값 12/12 → 12/12, p<0.05 8개 → 9개, Holm 6개 → 8개. 가장 좋은 고정 학습률은 12개 조합 모두 같다.

**한계.**
- CIFAR-10, ResNet-56 대체 모델 하나만 다뤘고 타겟은 모두 32-bit 모델이다. 12개 조합은 같은 데이터셋·같은 대체 모델 구조를 공유하므로 서로 독립인 검증이 아니다. ImageNet, 다른 대체 모델 구조, 양자화된 타겟, 방어 기법이 적용된 타겟은 검증하지 않았다.
- 학습률을 바꿀 때 가중치와 절단 임계값의 학습률에 같은 배율을 곱했으므로 두 그룹의 영향을 분리하지 못했다. 개입 실험은 2-bit PGD에서 시드 3개로 했고, 모델 상태 평균은 BN 이동 통계를 포함하므로 신경망 가중치의 효과와 BN 통계의 효과를 분리하지 못한다. 평균 구간 길이와 체크포인트별 성공률은 측정하지 않았다.
- 학습률 조건의 비교와 최종 평가에 같은 테스트 영상 10,000장을 썼다(보류 타겟은 조건을 정하는 데 쓰지 않았지만 영상은 같다).
- 4-bit, 직접 학습한 2-bit, 2-bit의 일부 조건(0.0004·0.01 고정, 직선·지수 감쇠)은 시드 3개이고, 일부 비교는 유의하지 않다. Holm 보정은 2.3절 5번의 세 묶음에만 적용했고 그 밖의 p값은 보정하지 않은 값이다.
- 3·4-bit의 QAA 전 모델은 이 연구에서 32-bit 모델로부터 30 epoch 학습했고, 직접 학습한 2-bit 모델은 그 3-bit 모델에서 시작했다. 원 저자 제공 2-bit 모델과 학습 이력이 서로 다르므로 비트폭 사이의 차이를 비트 수만의 효과로 볼 수 없다.
- 시드를 고정해도 학습 연산(cuDNN)의 비결정성과 고정하지 않은 공격 초기화 때문에 재실행 결과가 달라질 수 있다(학습률이 큰 기본 설정에서 같은 시드 재학습 시 최대 약 3.6%p). 두 요인의 몫은 구분하지 못했다.
- PGD 이미지는 저장된 8비트 이미지를 한도 안으로 자른 것이다. 처음부터 한도 안에서 저장한 이미지와 같지 않을 수 있다.
- 공격 설정은 PGD 20회, 나머지 10회로 고정했다. 반복 횟수나 스텝 크기를 바꿨을 때 조건 순서가 유지되는지는 확인하지 않았다.
- 0.001 고정이 MI-FGSM과 CI-FGSM에서는 불리하고 FIA에서는 유리한 이유, 3·4-bit FIA에서 미세조정이 QAA 전 모델보다 높지 않은 이유, 4-bit에서 기울기 정렬이 성공률을 설명하지 못하는 이유는 밝히지 못했다.

## 3. 실행 방법

### 3.1 환경

| 항목 | 실험에 사용한 버전 |
|---|---|
| OS | Windows, Anaconda (가상환경 이름 `qaa_env`) |
| Python | 3.10.22 |
| PyTorch / torchvision | 2.7.1+cu118 / 0.22.1+cu118 (CUDA 11.8) |
| GPU | NVIDIA GeForce RTX 4070 SUPER 1장 |

그 밖의 패키지는 원 저장소의 Requirements(numpy, pandas, Pillow, robustbench, tqdm)를 따른다.
그림 생성 스크립트(`analysis/make_*.py`)와 `export_fixed_norm.py`는 pandas, numpy, matplotlib 만 필요하고, 요약 스크립트(`analysis/summarize_*.py`)는 scipy도 쓴다.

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
4. 보류 타겟 평가(5, 8, 9단계)에는 `checkpoints/fp/`의 `resnet34`, `vgg11_bn`, `vgg13_bn`, `vgg16_bn`, `densenet161`, `densenet169`, `googlenet`, `inception_v3` 가중치(`.pt`)와 `docs/HOLDOUT_TARGETS.md`의 `utils.py` 수정이 필요하다.

### 3.3 이 저장소 파일 설치

`code/` 안의 `.py` 파일 6개를 원 저장소의 `CIFAR-10/` 폴더에 복사한다. `train.py`는 원본을 덮어쓰므로 먼저 백업한다
(원본 대비 변경분은 `code/train.py.patch`). 일괄 실행을 쓰려면 `scripts/` 아래의 `.bat` 파일도 `CIFAR-10/`에 복사한다.

| 파일 | 역할 |
|---|---|
| `train.py` | 원본 + 학습률 옵션. 추가 옵션을 주지 않으면 원본과 같은 학습을 한다. 손실이 NaN이 되면 즉시 멈춘다(종료 코드 3) |
| `run_matrix.py` | 대체 모델별 공격(`attack.py`) → 타겟별 평가(`evaluate.py`) → CSV. `--bit`(비트폭), `--attacks`, `--targets`, `--skip_fp32`, `--skip_baselines`, `--force`(이미 있는 적대 이미지도 다시 생성) |
| `bn_recal.py` | 가중치와 절단 임계값은 그대로 두고 BN 통계만 다시 계산한다. 모든 BN 계층의 이동 평균·분산·배치 수 카운터를 초기화하고(`reset_running_stats()`), 누적 평균(`momentum=None`)으로 바꾼 뒤, 학습 모드에서 기울기 없이 학습 데이터 200개 배치(배치 128, 학습과 같은 증강, 시드 0으로 섞은 순서)를 두 활성값 모드를 번갈아 순전파한다(첫 순전파는 저비트 모드, 모드당 100개 배치). 평가 모드로 `<ID>bn`에 저장한다 |
| `analyze_stage2.py`, `s2_common.py` | 대체 모델의 모드별 정확도, 입력 기울기 정렬, 가중치 변화 측정. `--target_std fixed`를 주면 타겟 기울기를 타겟의 학습 시 정규화로 계산한다(기본값 `orig`는 원 코드와 같은 정규화) |
| `reeval_norm.py` | 저장된 적대 이미지를 타겟에 다시 넣어 두 정규화(orig, fixed)로 성공률과 조건부 성공률을 구한다. `--project 8`을 주면 평가 전에 이미지를 정상 이미지 기준 ±8(0 ~ 255 단위) 안으로 자르고, 한도를 넘던 이미지·픽셀 수를 함께 적는다. 학습·공격 없음 |

`train.py`에 추가한 옵션

| 옵션 | 의미 |
|---|---|
| `--sched {cosine,const,cos_iter,linear_iter,step_iter,exp_iter}` | `cosine`: 원본(epoch 단위, 1 epoch에서는 0.04 고정) · `const`: 고정 · `*_iter`: 반복(iteration) 단위 감쇠 |
| `--lr_scale X` | 세 파라미터 그룹(가중치 0.04, act_alpha 0.1, wgt_alpha 0.02)의 학습률에 모두 곱하는 배율 |
| `--end_ratio R`, `--drop_at P` | 감쇠의 끝 학습률 비율, 계단식 감쇠의 지점 |
| `--seed N` | 난수 시드 고정 |
| `--avg_last N` | 마지막 N번 업데이트의 모델 상태 평균을 `<ID>avg`로 저장. state_dict의 모든 실수 텐서(양자화 전 실수 가중치, 절단 임계값, BN의 가중치·편향, 그리고 버퍼인 BN 이동 평균·분산)를 평균한다 |
| `--qat_from <체크포인트>` | 주어진 모델(32-bit 모델, 또는 더 높은 비트폭의 양자화 모델)에서 시작해 `--bit` 비트 양자화 모델(QAA 전 모델)을 학습 |

직접 학습한 2-bit QAA 전 모델에는 원본에 있던 `--wd`(weight decay, 기본 1e-4) 옵션을 `--wd 2e-5`로 주었다. 이 옵션은 가중치에만 적용되고, 절단 임계값(act_alpha, wgt_alpha)의 weight decay는 원 코드에 1e-4로 고정되어 있다.

### 3.4 명령어 (`CIFAR-10/` 폴더에서 실행)

가장 작은 예: 대체 모델 하나를 미세조정하고 평가한다(약 5분).

```bash
# 기본 설정(0.04 고정)과 제안 설정(cos_iter)으로 각각 미세조정. 결과: checkpoints/apot/resnet56_2bit_stochastic_<ID>/
python train.py --stochastic 1 --epochs 1 --seed 1 --ckpt_id 13011 --sched cosine   --device 0
python train.py --stochastic 1 --epochs 1 --seed 1 --ckpt_id 13001 --sched cos_iter --device 0

# 공격 이미지 생성 + 타겟 5종 평가 → CSV
python run_matrix.py --attacks pgd --qaa_ids 13011 13001 --out results.csv --out_whitebox results_whitebox.csv
```

`results.csv`의 `asr_percent`를 대체 모델별로 평균한 값이 원 코드 기준의 성공률이다(2절 표의 값은 여기에 8·9단계의 재평가를 거친 것이다).

전체 재현(Windows, Anaconda Prompt에서 `conda activate qaa_env` 후 실행). 끊기면 같은 파일을 다시 실행하면 끝난 학습과 공격은 건너뛴다.

| 순서 | 실행 | 내용 | 결과 파일 | 시간 |
|---|---|---|---|---|
| 1 | `stage1_A.bat` | 설정 00 ~ 06 × 시드 1 ~ 3 | `results_s1A*.csv` | 약 1시간 45분 |
| 2 | `stage1_B.bat` | 설정 07 ~ 14 × 시드 1 ~ 3 | `results_s1B*.csv` | 약 2시간 |
| 3 | `stage1_C.bat` | 학습률 0 대조군, 설정 00·01·02·13의 시드 4·5 | `results_s1C*.csv` | 약 50분 |
| 4 | `stage2.bat` (1 ~ 3 이후) | 모델 상태 평균(`--avg_last`), BN 재계산, 내부 지표, 재공격 | `stage2_metrics.csv`, `results_s2*.csv` | 약 2시간 10분 |
| 5 | `stage3.bat` | 3·4-bit QAA 전 모델 학습(30 epoch) → 미세조정 → 평가 → 내부 지표 | `results_s3_*bit*.csv`, `stage3_metrics_*bit.csv` | 약 3시간 30분 |
| 6 | `stage3_lr0.bat` (5 이후) | 3·4-bit 학습률 0 대조군 | `results_s3_*bit_lr0*.csv` | 약 12분 |
| 7 | `stage4_own2bit.bat` (5 이후) | 2-bit QAA 전 모델을 직접 학습(3-bit 모델에서 시작, 30 epoch) → 미세조정 3종 × 시드 1 ~ 3 → 평가 → 학습률 0 대조군 → 내부 지표. 별도 폴더 `..\CIFAR-10-own2bit`에서 진행 | `results_s4_own2bit*.csv`, `stage4_metrics_own2bit.csv` | 기록 없음 |
| 8 | `stage5_generalize.bat` (3 이후) | 2-bit 세 조건 × 시드 1 ~ 5: 보류 타겟 8종 PGD, 기본 타겟 5종 MI-FGSM·CI-FGSM·FIA | `results_s5_*.csv` | 기록 없음 |
| 9 | `stage5b_lr_curve.bat` (3 이후) | 2-bit 고정 학습률 0.0004·0.004·0.01 모델의 MI-FGSM·CI-FGSM | `results_s5b_*.csv` | 기록 없음 |
| 10 | `stage5c_3bit_lr_curve.bat` (5 이후) | 3-bit 고정 학습률 0.0004·0.004·0.01 × 시드 1 ~ 3 학습, 3-bit 모델 전체의 PGD·MI-FGSM·CI-FGSM | `results_s5c_3bit_*.csv` | 기록 없음 |
| 11 | `stage6_overnight.bat` (2, 5 이후) | A: 4-bit 고정 학습률 3종 × 시드 1 ~ 3 학습과 세 공격 · B: 2-bit 직선·지수 감쇠 모델의 MI-FGSM·CI-FGSM · C: 3-bit 여섯 조건의 시드 4·5 학습과 세 공격 | `results_s6_*.csv` | 기록 없음 |
| 12 | `stage7_fia.bat` (3, 5, 10, 11 이후) | FIA, 학습 없음: 2-bit 고정 0.0004·0.004·0.01과 직선·지수 감쇠 모델 17개, 3-bit 30개 + QAA 전, 4-bit 18개 + QAA 전 | `results_s7_*bit_fia*.csv` | 약 5시간 20분 |
| 13 | `stage8_reeval.bat` (1 ~ 12 이후) | 타겟 정규화 재평가, 학습 없음: (1) 재학습한 기본 설정의 최종 가중치에 BN 재계산(`1316xbn`) + PGD · (2) 저장된 적대 이미지 전부를 기본 타겟 5종에 두 정규화로 재평가 · (3) 내부 지표를 `--target_std fixed`로 재계산 · (4) 보류 타겟 8종 재평가 | `results_s8_*.csv`, `stage8_metrics_*.csv` | 기록 없음 |
| 14 | `stage9_project.bat` (13 이후) | PGD 섭동 한도 재평가, 학습 없음: 저장된 PGD 이미지를 정상 이미지 기준 ±8 안으로 자른 뒤 타겟 13종(기본 5 + 보류 8)에 타겟의 학습 시 정규화로 재평가 | `results_s9_pgd_projected.csv`, `results_s9_clean.csv` | 기록 없음 |

7 ~ 11과 13, 14의 소요 시간은 따로 기록하지 않았다. 13과 14는 1 ~ 12에서 만든 `adv_imgs/`(직접 학습한 2-bit는 `..\CIFAR-10-own2bit\adv_imgs`)와 체크포인트가 남아 있어야 한다. 12는 2-bit 약 1시간 10분, 3-bit 약 2시간 25분, 4-bit 약 1시간 47분이 걸렸다. `stage4_own2bit.bat`는 실제로는 두 번에 나눠 실행한 과정을 한 파일로 정리한 것이다(경위는 `docs/EXPERIMENTS.md` 5절).

Linux 등에서는 `.bat` 안의 `python ...` 줄을 그대로 실행하면 된다. 각 설정의 옵션은 `docs/EXPERIMENTS.md`의 표에 있다.

결과 정리(저장소 루트에서, GPU 불필요). 8·9단계 결과에서 기존 결과와 같은 형식의 CSV를 만든 뒤, 그 폴더로 요약과 그림을 만든다:

```bash
# 1) 재평가 값(타겟의 학습 시 정규화, PGD는 8/255 안으로 자른 이미지)을 기존 결과 파일과 같은 이름·형식으로 내보낸다 -> results/fixed_norm/
python analysis/export_fixed_norm.py results results/fixed_norm

# 2) 표의 값 다시 계산 (pandas, numpy, scipy)
python analysis/summarize_stage1_3.py results/fixed_norm results/summary   # 발표 이전 ~ 3단계: 학습률 조건, 개입 실험, 내부 지표
python analysis/summarize_stage4_7.py results/fixed_norm results/summary   # 4 ~ 7단계: 비트폭, 공격, 12개 조합
python analysis/summarize_stage8.py   results            results/summary   # 8·9단계: 정규화 비교, 검산, PGD 자르기의 영향, 조건부 성공률, 보류 타겟의 12개 조합

# 3) 그림 (pandas, numpy, matplotlib)
python analysis/make_stage1_figs.py results/fixed_norm/stage1 figures
python analysis/make_stage2_figs.py results/fixed_norm/stage2 figures results/fixed_norm/stage1 results/fixed_norm/stage8
python analysis/make_stage3_figs.py results/fixed_norm/stage1 results/fixed_norm/stage3 figures results/fixed_norm/stage6
python analysis/make_column_figs.py results/fixed_norm figures   # 논문(2단)에 넣는 단 폭 그림 4종: *_col.png
```

원 코드로 평가한 값(1 ~ 7단계 실행 당시의 값)으로 같은 요약을 만들려면 폴더만 바꾼다:

```bash
python analysis/summarize_stage1_3.py results results/summary_orig_norm
python analysis/summarize_stage4_7.py results results/summary_orig_norm
```

### 3.5 알아 둘 점

- 원 코드의 `--stochastic`, `--resume`은 `type=bool`이라 `0`을 넣어도 켜진다. 끄려면 빈 문자열(`--stochastic ""`)을 주거나 `--qat_from`을 쓴다.
- 공격 성공률은 `1 − 타겟 정확도`(테스트 10,000장 전체 기준)로 계산되므로 타겟의 정상 오류(기본 타겟 5.9 ~ 6.9%)가 포함된다. 정상 영상을 맞힌 표본만으로 계산한 조건부 성공률은 `results/stage8/results_s8_reeval_*.csv`와 `results/stage9/results_s9_pgd_projected.csv`의 `asr_cond_percent` 열에 있다.
- 원 코드의 평가(`evaluate.py`, 그리고 이를 부르는 `run_matrix.py`)는 타겟 입력 정규화 표준편차로 (0.2023, 0.1994, 0.2010)을 쓴다. 타겟 모델 학습 설정(0.2471, 0.2435, 0.2616)과 달라 타겟 정상 정확도가 0.39 ~ 1.06%p(타겟 13종) 낮게 나온다. `run_matrix.py`가 쓰는 CSV는 이 원 코드 기준의 값이고, 타겟의 학습 시 정규화 기준의 값은 `reeval_norm.py`로 구한다(8단계).
- 원 코드의 `attack.py`는 적대 이미지를 8비트로 저장할 때 소수점 아래를 버린다(`mul(255).byte()`). 그래서 저장된 PGD 이미지는 일부 픽셀이 정상 이미지와 9/255만큼 다르다. 이 저장소는 저장 방식을 바꾸지 않았고, 평가할 때 `reeval_norm.py --project 8`로 한도 안으로 자른다(9단계).
- `--ckpt_id`가 같으면 체크포인트와 적대 이미지를 덮어쓰거나 재사용한다. 설정을 바꿀 때는 ID를 바꾼다.
- `run_matrix.py`는 이미 있는 적대 이미지를 다시 만들지 않는다. 같은 ID의 모델을 다시 학습했다면 `--force`를 주거나 `adv_imgs/`의 해당 폴더를 지워야 한다(4단계에서 실제로 겪었다).

## 4. 수행 내역

| 구분 | 내용 |
|---|---|
| 구동·재현 | 원 코드로 CIFAR-10 QAA를 재현했다. 원 코드의 평가로 PGD 타겟 5종 평균: 32-bit 대체 모델 42.53(원 논문 42.80), QAA 71.24 ± 1.97(시드 미고정 8회, 원 논문 72.25). 두 가지를 바로잡은 평가(2절)로는 각각 39.85, 70.82 ± 2.12 |
| 수정 | `train.py`에 위 표의 옵션, 학습률·손실 기록(`lr_trace.csv`, `train_meta.json`), 손실 NaN 시 중단을 추가 |
| 추가 | `run_matrix.py`, `bn_recal.py`, `analyze_stage2.py`, `s2_common.py`, `reeval_norm.py`, 단계별 실행 파일, 그림 생성·요약 스크립트 |
| 확장 실험 | 발표 이전: epoch 수, 공격 4종, 보류 타겟 8종 · 1단계: 학습률 설정 15종 · 2단계: 원인 분석(모델 상태 평균, BN 재계산, 내부 지표) · 3단계: 3·4-bit · 4단계: 직접 학습한 2-bit QAA 전 모델 · 5단계: 다른 공격과 보류 타겟(2-bit), 공격별 고정 학습률 비교(2·3-bit) · 6단계: 4-bit 고정 학습률 비교, 감쇠 모양(2-bit), 3-bit 시드 추가 · 7단계: 모든 비트폭·학습률 조건의 FIA · 8단계: 타겟 입력 정규화를 고친 재평가(기본·보류 타겟, 조건부 성공률), 개입 실험 대조군 추가 · 9단계: PGD 이미지를 섭동 한도 8/255 안으로 자른 재평가 |

## 5. 폴더 구성

| 경로 | 내용 |
|---|---|
| `code/` | `CIFAR-10/` 폴더에 넣을 파이썬 파일과 `train.py` 패치 |
| `scripts/stage1` ~ `stage9` | 단계별 일괄 실행 파일(Windows) |
| `results/presentation`, `stage1` ~ `stage7` | 실험 결과 CSV 원본(원 코드 `evaluate.py`로 평가한 값). `stage4`에는 직접 학습한 2-bit 모델의 학습 로그도 있다 |
| `results/stage8` | 재평가 원본: 적대 이미지 세트 × 타겟 × 정규화 2종의 성공률·조건부 성공률(`results_s8_reeval_*.csv`), 타겟 정상 정확도(`results_s8_clean_*.csv`), 대조군 `1316xbn`(`results_s8_bn16*.csv`), fixed 정규화로 다시 계산한 내부 지표(`stage8_metrics_*.csv`) |
| `results/stage9` | PGD 이미지를 ±8 안으로 자른 재평가 원본: PGD 세트 169개 × 타겟 13종의 성공률·조건부 성공률, 자르기 전후 최대 픽셀 차이, 한도를 넘던 이미지·픽셀 수(`results_s9_pgd_projected.csv`) |
| `results/fixed_norm` | `export_fixed_norm.py`가 만든 폴더. 위 결과 CSV와 파일 이름·행·열이 같고 `asr_percent`만 재평가 값이다(타겟의 학습 시 정규화, PGD 행은 9단계의 자른 이미지 값). 논문과 2절의 수치는 이 폴더에서 나온다 |
| `results/summary` | `results/fixed_norm`과 `results/stage8`, `results/stage9`에서 `summarize_*.py`로 다시 계산한 요약 CSV(논문 표의 값) |
| `results/summary_orig_norm` | 같은 요약을 원 코드로 평가한 값(`results/stage1` ~ `stage7`)으로 계산한 것 |
| `analysis/` | 결과 CSV로 그림을 그리고 요약하는 스크립트 |
| `figures/` | 그림 9장: 설명용 5장과 논문 단 폭 4장(`*_col.png`). 모두 `results/fixed_norm`으로 그렸다 |
| `docs/EXPERIMENTS.md` | 실험 등록부: ID, 옵션, 결과, 단계별 결론, 논문 표·그림과 결과 파일의 대응 |
| `docs/HOLDOUT_TARGETS.md` | 보류 타겟 8종 평가에 쓴 `utils.py` 수정 내용 |

발표 이전 실험(epoch 수, 공격 4종, 보류 타겟)의 결과는 `results/presentation/`에 있다.

## 6. 라이선스와 출처

- `code/train.py`, `code/train.py.patch`는 원 저장소 [QAA](https://github.com/yyl-github-1896/QAA)의 `CIFAR-10/train.py`를 수정한 것이다.
  원 저장소는 MIT 라이선스이며, 저작권 고지와 라이선스 전문을 `LICENSE-QAA`에 그대로 포함했다.
- `code/s2_common.py`의 모델 로딩은 원 저장소 `utils.py`의 방식을 따른다.
- 그 밖의 원 코드와 사전학습 모델은 이 저장소에 복사하지 않았다. 실행하려면 원 저장소가 필요하다.
- 모든 실험은 연구 목적으로 CIFAR-10에서 학습한 모델에만 수행했다.
