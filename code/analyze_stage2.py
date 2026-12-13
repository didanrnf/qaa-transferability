"""대체 모델 내부 지표 측정 (학습·공격 없음). 2단계에서 만들었고 3·4단계에서도 --bit 를 바꿔 쓴다.

대체 모델마다 다음을 잰다.
  1) 모드별 정상 정확도·손실: 저비트(--bit) 활성값 모드(q), 32-bit 활성값 모드(fp)  [테스트 10,000장]
  2) 입력 기울기 지표 [테스트 앞 --n_grad 장]
     - cos_mode   : 두 모드 기울기의 코사인 유사도
     - cos_t_*    : 대체 모델 기울기와 타겟 5종 기울기의 코사인 유사도 평균 (q, fp, comb)
     - sign_t_*   : 기울기 부호 일치율 (PGD 는 부호를 쓴다)
       comb = q/|q| + fp/|fp|  (교대 공격이 실제로 따라가는 방향의 근사)
  3) QAA 전 모델 대비 변화: 가중치 상대 L2 거리, 양자화 코드가 바뀐 가중치 비율,
     양자화 스케일(alpha) 평균, BN 통계 상대 변화

타겟 기울기는 --target_std orig(기본, 원 코드 evaluate.py 의 정규화) 또는 fixed(타겟의 학습 시 정규화)로 계산한다.
대체 모델 쪽 지표(정확도, cos_mode, 가중치 변화)는 이 옵션과 무관하다.

예) python analyze_stage2.py --ids pre fp32 13011 13012 --out stage2_metrics.csv
    python analyze_stage2.py --target_std fixed --ids pre 13011 --out stage8_metrics_2bit.csv
"""
import argparse
import csv
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

from s2_common import Normalize, STD, TARGET_STD, load_surrogate, set_act_quant, quant_convs, exists

TARGETS = ['resnet18', 'resnet50', 'vgg19_bn', 'densenet121', 'mobilenet_v2']


def load_target(arch, std=STD):
    from utils import load_model
    ns = argparse.Namespace(quantize_method='standard_fp', arch=arch, ckpt_dir='./checkpoints',
                            w_bit=32, a_bit=32, stochastic=False, ckpt_name='')
    return nn.Sequential(Normalize(std), load_model(ns)).cuda().eval()


@torch.no_grad()
def acc_loss(model, loader):
    correct, loss, n = 0, 0.0, 0
    for x, y in loader:
        x, y = x.cuda(), y.cuda()
        out = model(x)
        loss += F.cross_entropy(out, y, reduction='sum').item()
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return 100.0 * correct / n, loss / n


def input_grads(model, X, Y, bs=100):
    gs = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs].cuda().clone().requires_grad_(True)
        y = Y[i:i + bs].cuda()
        loss = F.cross_entropy(model(x), y, reduction='sum')
        g, = torch.autograd.grad(loss, x)
        gs.append(g.flatten(1).double().cpu())
    return torch.cat(gs)


def cos(a, b):
    return F.cosine_similarity(a, b, dim=1).mean().item()


def sign_agree(a, b):
    return (torch.sign(a) == torch.sign(b)).double().mean(1).mean().item()


def unit(a):
    return a / a.norm(dim=1, keepdim=True).clamp_min(1e-30)


@torch.no_grad()
def drift_metrics(net, ref):
    sd, r = net.state_dict(), ref.state_dict()
    num = den = 0.0
    for k, v in sd.items():
        if k.endswith('.weight') and v.dim() > 1:          # conv, fc 가중치
            num += (v.double() - r[k].double()).pow(2).sum().item()
            den += r[k].double().pow(2).sum().item()
    bn_m_num = bn_m_den = bn_v_num = bn_v_den = 0.0
    for k, v in sd.items():
        if k.endswith('running_mean'):
            bn_m_num += (v.double() - r[k].double()).pow(2).sum().item(); bn_m_den += r[k].double().pow(2).sum().item()
        elif k.endswith('running_var'):
            bn_v_num += (v.double() - r[k].double()).pow(2).sum().item(); bn_v_den += r[k].double().pow(2).sum().item()
    changed = total = 0
    act_a, wgt_a = [], []
    for m, m0 in zip(quant_convs(net), quant_convs(ref)):
        a, a0 = m.weight_quant.wgt_alpha, m0.weight_quant.wgt_alpha
        q = m.weight_quant(m.weight) / a          # 정규화된 양자화 레벨
        q0 = m0.weight_quant(m0.weight) / a0
        changed += (~torch.isclose(q, q0, atol=1e-4)).sum().item()
        total += q.numel()
        act_a.append(m.act_alpha.item()); wgt_a.append(a.item())
    return {
        'rel_w': math.sqrt(num / den),
        'code_changed_pct': 100.0 * changed / total,
        'act_alpha_mean': sum(act_a) / len(act_a),
        'wgt_alpha_mean': sum(wgt_a) / len(wgt_a),
        'bn_mean_rel': math.sqrt(bn_m_num / bn_m_den),
        'bn_var_rel': math.sqrt(bn_v_num / bn_v_den),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', nargs='+', required=True, help="'pre', 'fp32', QAA ID (예: 13011, 13011bn, 13161avg)")
    ap.add_argument('--bit', type=int, default=2)
    ap.add_argument('--n_grad', type=int, default=1000)
    ap.add_argument('--target_std', choices=['orig', 'fixed'], default='orig',
                    help='타겟 입력 정규화: orig = 원 코드 evaluate.py 와 같은 값, fixed = 타겟 모델의 학습 시 값')
    ap.add_argument('--out', default='stage2_metrics.csv')
    args = ap.parse_args()

    test_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=True,
                                            transform=transforms.ToTensor())
    loader = torch.utils.data.DataLoader(test_set, batch_size=200, shuffle=False, num_workers=2)
    X = torch.stack([test_set[i][0] for i in range(args.n_grad)])
    Y = torch.tensor([test_set[i][1] for i in range(args.n_grad)])

    t0 = time.time()
    print('[targets] input gradients (target_std = {}) ...'.format(args.target_std), flush=True)
    G_t = {}
    for a in TARGETS:
        G_t[a] = input_grads(load_target(a, TARGET_STD if args.target_std == 'fixed' else STD), X, Y)
        torch.cuda.empty_cache()
    pair = [cos(G_t[a], G_t[b]) for i, a in enumerate(TARGETS) for b in TARGETS[i + 1:]]
    print('[targets] done ({:.0f}s), mean target-target cos = {:.4f}'.format(time.time() - t0, sum(pair) / len(pair)))

    ref = load_surrogate('pre', args.bit).eval()

    fields = ['id', 'acc_q', 'acc_fp', 'loss_q', 'loss_fp', 'cos_mode',
              'cos_t_q', 'cos_t_fp', 'cos_t_comb', 'sign_t_q', 'sign_t_fp', 'sign_t_comb'] + \
             ['cos_comb_' + a for a in TARGETS] + \
             ['rel_w', 'code_changed_pct', 'act_alpha_mean', 'wgt_alpha_mean', 'bn_mean_rel', 'bn_var_rel']
    rows = [{'id': 'targets_pairwise', 'cos_t_comb': sum(pair) / len(pair)}]

    def save():
        with open(args.out, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: (('%.6g' % v) if isinstance(v, float) else v) for k, v in r.items()})

    for ident in args.ids:
        if not exists(ident, args.bit):
            print('[miss ] {}'.format(ident)); continue
        try:
            measure_one(ident, args, loader, X, Y, G_t, ref, rows, save)
        except Exception as e:   # 한 모델이 실패해도 나머지는 계속
            print('[error] {}: {!r}'.format(ident, e), flush=True)
            torch.cuda.empty_cache()
    print('saved:', args.out)


def measure_one(ident, args, loader, X, Y, G_t, ref, rows, save):
    t1 = time.time()
    net = load_surrogate(ident, args.bit).eval()
    model = nn.Sequential(Normalize(), net).cuda().eval()
    row = {'id': ident}
    if ident == 'fp32':
        acc, loss = acc_loss(model, loader)
        g = input_grads(model, X, Y)
        row.update(acc_q=acc, acc_fp=acc, loss_q=loss, loss_fp=loss, cos_mode=1.0)
        gq = gf = g
    else:
        set_act_quant(net, True)
        row['acc_q'], row['loss_q'] = acc_loss(model, loader)
        gq = input_grads(model, X, Y)
        set_act_quant(net, False)
        row['acc_fp'], row['loss_fp'] = acc_loss(model, loader)
        gf = input_grads(model, X, Y)
        set_act_quant(net, True)
        row['cos_mode'] = cos(gq, gf)
    gc = unit(gq) + unit(gf)
    for name, g in [('q', gq), ('fp', gf), ('comb', gc)]:
        row['cos_t_' + name] = sum(cos(g, G_t[a]) for a in TARGETS) / len(TARGETS)
        row['sign_t_' + name] = sum(sign_agree(g, G_t[a]) for a in TARGETS) / len(TARGETS)
    for a in TARGETS:
        row['cos_comb_' + a] = cos(gc, G_t[a])
    if ident != 'fp32':
        row.update(drift_metrics(net, ref))
    rows.append(row)
    save()
    print('[done ] {:>12s} acc q/fp {:.2f}/{:.2f}  cos_mode {:.3f}  cos_t comb {:.4f}  rel_w {}  ({:.0f}s)'.format(
        ident, row['acc_q'], row['acc_fp'], row['cos_mode'], row['cos_t_comb'],
        '%.4f' % row['rel_w'] if 'rel_w' in row else '-', time.time() - t1), flush=True)
    del net, model
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
