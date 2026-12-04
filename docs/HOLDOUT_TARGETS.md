# 보류 타겟 8종 평가 (발표 이전 실험)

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

결과 (PGD, 8종 평균): 기본 설정 8시드 71.68 ± 1.92 → 1 epoch cos_iter 3시드 77.92 ± 0.56. 8종 모두 개선(+3.1 ~ +8.6%p).
