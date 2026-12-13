# 보류 타겟 8종 평가 (발표 이전 실험, 5단계)

기본 타겟 5종(resnet18, resnet50, vgg19_bn, densenet121, mobilenet_v2) 외에
resnet34, vgg11_bn, vgg13_bn, vgg16_bn, densenet161, densenet169, googlenet, inception_v3 로도 평가했다.
원 저장소의 `CIFAR-10/utils.py`는 이 중 일부 구조를 불러오는 분기가 없어서, `load_model`의 `standard_fp` 분기에서
`inception_v3` 분기 바로 뒤에 아래 여섯 분기를 추가했다. 가중치 파일은 원 저자가 제공한 `checkpoints/fp/<이름>.pt`를 쓴다.

```python
        elif args.arch == 'vgg11_bn':
            from models.PyTorch_CIFAR10.cifar10_models.vgg import vgg11_bn
            model = vgg11_bn()
        elif args.arch == 'vgg13_bn':
            from models.PyTorch_CIFAR10.cifar10_models.vgg import vgg13_bn
            model = vgg13_bn()
        elif args.arch == 'vgg16_bn':
            from models.PyTorch_CIFAR10.cifar10_models.vgg import vgg16_bn
            model = vgg16_bn()
        elif args.arch == 'densenet161':
            from models.PyTorch_CIFAR10.cifar10_models.densenet import densenet161
            model = densenet161()
        elif args.arch == 'densenet169':
            from models.PyTorch_CIFAR10.cifar10_models.densenet import densenet169
            model = densenet169()
        elif args.arch == 'googlenet':
            from models.PyTorch_CIFAR10.cifar10_models.googlenet import googlenet
            model = googlenet()
```

실행:

```
python run_matrix.py --attacks pgd --skip_baselines --targets resnet34 vgg11_bn vgg13_bn vgg16_bn densenet161 densenet169 googlenet inception_v3 --qaa_ids <ID들> --out results_holdout.csv
```

결과 (PGD, 8종 평균, 원 코드 `evaluate.py`로 평가한 값)
- 발표 이전(시드 미고정): 기본 설정 8시드 71.68 ± 1.92 → 1 epoch cos_iter 3시드 77.92 ± 0.56. 8종 모두 개선(+3.1 ~ +8.6%p).
- 5단계(시드 1 ~ 5 고정, `scripts/stage5/stage5_generalize.bat`): 기본 설정 71.33 ± 1.60 → cos_iter 77.37 ± 0.82, 0.001 고정 79.28 ± 0.52. cos_iter는 8종 모두 개선(+3.4 ~ +8.1%p).

8·9단계: 보류 타겟 8종 전체 재평가 (`scripts/stage8/stage8_reeval.bat`의 (4), `scripts/stage9/stage9_project.bat`)

`code/reeval_norm.py`도 원 저장소의 `utils.load_model`로 타겟 모델을 불러오므로 위 `utils.py` 수정이 필요하다.
8단계에서 저장된 적대 이미지 453세트 전부를 보류 타겟 8종에 두 정규화(원 코드의 값, 타겟의 학습 시 값)로 평가했다: `results/stage8/results_s8_reeval_holdout.csv`.
9단계에서는 PGD 세트 169개를 정상 이미지 기준 ±8(0 ~ 255 단위) 안으로 자른 뒤 타겟 13종에 다시 평가했다: `results/stage9/results_s9_pgd_projected.csv`.

결과 (타겟의 학습 시 정규화, PGD는 자른 이미지, 8종 평균)
- 2-bit PGD(시드 1 ~ 5): 기본 설정 71.02 ± 1.83 → cos_iter 77.38 ± 0.74(+6.37%p, p=0.004), 0.001 고정 79.25 ± 0.52. cos_iter는 8종 모두에서 평균이 높다.
- 비트폭 3종 × 공격 4종의 12개 조합: cos_iter가 12개 모두에서 기본 설정보다 평균이 높고(+1.55 ~ +6.59%p), 9개 조합에서 p<0.05, Holm 보정 후 7개 조합에서 유의하다. 조합별 값은 `docs/EXPERIMENTS.md` 10.5절과 `results/summary/summary_s8_cases.csv`에 있다.
