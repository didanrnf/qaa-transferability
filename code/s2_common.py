"""2단계 분석 공통 함수 (CIFAR-10 폴더에서 실행)

- 대체 모델 로딩은 utils.load_model 의 apot 분기와 같은 방식으로 만든다.
- 입력은 [0,1] 범위이고, 정규화를 모델 앞에 붙인다. 대체 모델은 학습·공격과 같은 STD를 쓴다.
  타겟 모델은 원 코드 evaluate.py 와 같은 STD(기본) 또는 타겟의 학습 시 값 TARGET_STD 를 고를 수 있다.
"""
import os
import torch
import torch.nn as nn

from models.apot import resnet56_cifar
from models.apot.quant_layer import QuantConv2d, weight_quantize_fn, build_power_value, act_quantization

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)          # 대체 모델의 학습·공격에 쓰는 값. 원 코드 evaluate.py 는 타겟에도 이 값을 쓴다
TARGET_STD = (0.2471, 0.2435, 0.2616)   # 타겟 모델(PyTorch_CIFAR10)의 학습 시 값


class Normalize(nn.Module):
    def __init__(self, std=STD):
        super().__init__()
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def ckpt_path(ident, bit=2, arch='resnet56'):
    """ident: 'pre' = QAA 전 체크포인트, 'fp32' = 32-bit 대체 모델, 그 밖에는 QAA 체크포인트 ID"""
    if ident == 'fp32':
        return './checkpoints/apot/{}_32bit/model_best.pth.tar'.format(arch)
    if ident == 'pre':
        return './checkpoints/apot/{}_{}bit/model_best.pth.tar'.format(arch, bit)
    return './checkpoints/apot/{}_{}bit_stochastic_{}/model_best.pth.tar'.format(arch, bit, ident)


def build_apot(bit=2, stochastic=False):
    model = resnet56_cifar(float=False, stochastic=stochastic)
    for m in model.modules():
        if isinstance(m, QuantConv2d):
            m.update_params(bit=bit)
            m.weight_quant = weight_quantize_fn(w_bit=bit)
            m.act_grid = build_power_value(bit)
            m.act_alq = act_quantization(bit, m.act_grid)
    return nn.DataParallel(model).cuda()


def load_surrogate(ident, bit=2, stochastic=False):
    """정규화가 붙지 않은 DataParallel 모델을 돌려준다."""
    if ident == 'fp32':
        net = nn.DataParallel(resnet56_cifar(float=True)).cuda()
    else:
        net = build_apot(bit, stochastic)
    sd = torch.load(ckpt_path(ident, bit), map_location='cuda')['state_dict']
    net.load_state_dict(sd)
    return net


def set_act_quant(net, on):
    """on=True: 활성값 양자화(2-bit 모드), False: 32-bit 활성값 모드"""
    for m in net.modules():
        if isinstance(m, QuantConv2d):
            m.a_quant = on


def quant_convs(net):
    return [m for m in net.modules() if isinstance(m, QuantConv2d)]


def exists(ident, bit=2):
    return os.path.isfile(ckpt_path(ident, bit))
