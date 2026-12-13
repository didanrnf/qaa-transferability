"""reeval_norm.py  (원 저장소의 CIFAR-10 폴더에서 실행. 학습·공격 없음)

저장된 적대 이미지(adv_imgs/.../images.npy)를 타겟 모델에 다시 넣어 전이 공격 성공률을 구한다.
원 코드 evaluate.py 는 타겟(standard_fp) 입력을 표준편차 (0.2023, 0.1994, 0.2010)으로 정규화한다.
타겟 모델(PyTorch_CIFAR10)은 (0.2471, 0.2435, 0.2616)으로 학습되었으므로, 두 정규화로 각각 평가해 비교한다.

  norm = orig  : 원 코드와 같은 정규화 (기존 결과 CSV와 같은 값이 나와야 한다 -> 이 스크립트의 검산)
  norm = fixed : 타겟 모델의 학습 시 정규화

지표 (테스트 10,000장)
  asr_percent       : 전체 영상 중 공격 후 오분류 비율 = 100 * (1 - 정확도). 기존 결과와 같은 정의
  asr_cond_percent  : 정상 영상을 맞힌 표본 중 공격 후 틀린 비율 = 100 * n_fooled / n_clean_correct
  linf_255          : 평가에 쓴 적대 영상과 정상 영상의 최대 픽셀 차이 (0~255 단위)

--project N (9단계): 평가하기 전에 적대 영상의 각 픽셀을 [정상 픽셀 - N, 정상 픽셀 + N]과 [0, 255] 안으로 자른다.
  원 코드 attack.py 는 적대 영상을 tensor.mul(255).byte() (소수점 아래 버림)로 저장하므로, ε=8/255 경계에 놓인
  픽셀이 부동소수 오차로 한 단계 더 내려가 저장된 PGD 영상의 최대 차이가 9가 된다. --project 8 은 이를 8로 되돌린다.
  이때 열이 세 개 더 붙는다: linf_saved_255 (자르기 전 최대 차이), n_img_over (N을 넘는 픽셀이 있는 영상 수),
  n_px_over (N을 넘는 픽셀 수, 전체 10000 x 32 x 32 x 3 = 30,720,000 가운데). 자른 영상은 저장하지 않고 그대로 평가한다.
--norms: 평가할 정규화 (기본: orig fixed 둘 다).

사용 예
  python reeval_norm.py --out results_s8_reeval_default.csv --clean_out results_s8_clean_default.csv
  python reeval_norm.py --roots main=./adv_imgs own2bit=..\\CIFAR-10-own2bit\\adv_imgs --out a.csv --clean_out b.csv
  python reeval_norm.py --targets resnet34 googlenet --out c.csv --clean_out d.csv
  python reeval_norm.py --only "/pgd$" --project 8 --norms fixed --out e.csv --clean_out f.csv

다시 실행하면 --out 에 이미 있는 (root, 폴더, 공격) 조합은 건너뛴다.
"""
import argparse
import csv
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision

MEAN = (0.4914, 0.4822, 0.4465)
STD = {'orig': (0.2023, 0.1994, 0.2010),      # 원 코드 evaluate.py 가 타겟에 쓰는 값
       'fixed': (0.2471, 0.2435, 0.2616)}     # 타겟 모델(PyTorch_CIFAR10)의 학습 시 값
DEFAULT_TARGETS = ['resnet18', 'resnet50', 'vgg19_bn', 'densenet121', 'mobilenet_v2']
FIELDS = ['root', 'folder', 'substitute', 'attack', 'target', 'norm', 'asr_percent',
          'asr_cond_percent', 'n_fooled', 'n_clean_correct', 'linf_255']


class Normalize(nn.Module):
    def __init__(self, std):
        super().__init__()
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def load_target(arch):
    from utils import load_model
    ns = argparse.Namespace(quantize_method='standard_fp', arch=arch, ckpt_dir='./checkpoints',
                            w_bit=32, a_bit=32, stochastic=False, ckpt_name='')
    return load_model(ns)


def substitute_name(folder):
    """run_matrix.py 의 표시 이름과 같게 만든다. folder 예: apot/resnet56_13011_w2a2_stochastic"""
    name = folder.replace('\\', '/').split('/')[-1]
    if name == 'resnet56_w32a32':
        return 'FP32'
    m = re.fullmatch(r'resnet56_w(\d)a\1', name)
    if m:
        return '{}bit_preQAA'.format(m.group(1))
    m = re.fullmatch(r'resnet56_(.+)_w(\d)a\2_stochastic', name)
    if m:
        return '{}bit_QAA_{}'.format(m.group(2), m.group(1))
    return name


def to_tensor(images_uint8):
    """transforms.ToTensor 와 같은 변환: uint8 HWC -> float CHW, /255"""
    return torch.from_numpy(np.ascontiguousarray(images_uint8)).permute(0, 3, 1, 2).float().div(255)


@torch.no_grad()
def predict(model, x, device, bs):
    while True:
        try:
            out = []
            for i in range(0, len(x), bs):
                out.append(model(x[i:i + bs].to(device)).argmax(1).cpu())
            return torch.cat(out)
        except RuntimeError as e:          # GPU 메모리가 모자라면 배치를 줄여 다시 한다 (결과는 같다)
            if 'out of memory' not in str(e).lower() or bs <= 25:
                raise
            torch.cuda.empty_cache()
            bs //= 2
            print('[note ] out of memory, retrying with batch {}'.format(bs), flush=True)


def find_sets(root):
    sets = []
    for d, _, files in os.walk(root):
        if 'images.npy' in files and 'labels.npy' in files:
            rel = os.path.relpath(d, root).replace('\\', '/')
            folder, attack = rel.rsplit('/', 1) if '/' in rel else ('', rel)
            sets.append((folder, attack, d))
    return sorted(sets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--roots', nargs='+', default=['main=./adv_imgs'],
                    help='이름=적대 이미지 폴더. 여러 개 가능 (예: main=./adv_imgs own2bit=..\\CIFAR-10-own2bit\\adv_imgs)')
    ap.add_argument('--targets', nargs='+', default=DEFAULT_TARGETS)
    ap.add_argument('--only', default='', help='폴더/공격 경로에 이 정규식이 들어 있는 세트만 평가')
    ap.add_argument('--batch', type=int, default=500)
    ap.add_argument('--device', default='0')
    ap.add_argument('--out', default='results_reeval.csv')
    ap.add_argument('--clean_out', default='results_reeval_clean.csv')
    ap.add_argument('--project', type=int, default=0,
                    help='0보다 크면 평가 전에 적대 영상을 정상 영상 기준 ±N (0~255 단위) 안으로 자른다')
    ap.add_argument('--norms', nargs='+', default=list(STD), choices=list(STD), help='평가할 정규화')
    args = ap.parse_args()
    norms = {k: STD[k] for k in STD if k in args.norms}
    fields = FIELDS + (['linf_saved_255', 'n_img_over', 'n_px_over'] if args.project > 0 else [])

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True

    test = torchvision.datasets.CIFAR10(root='./data', train=False, download=True)
    clean_u8 = np.asarray(test.data)
    labels = np.asarray(test.targets, dtype=np.int64)
    assert clean_u8.shape == (10000, 32, 32, 3) and clean_u8.dtype == np.uint8
    y = torch.from_numpy(labels)
    x_clean = to_tensor(clean_u8)

    # ---- targets: one set of weights, two input normalizations ----
    t0 = time.time()
    models, clean_ok = {}, {}
    clean_rows = []
    for arch in args.targets:
        net = load_target(arch).to(device).eval()
        for norm, std in norms.items():
            m = nn.Sequential(Normalize(std), net).to(device).eval()
            models[(arch, norm)] = m
            ok = predict(m, x_clean, device, args.batch) == y
            clean_ok[(arch, norm)] = ok
            clean_rows.append({'target': arch, 'norm': norm, 'clean_acc_percent': '%.2f' % (100.0 * ok.float().mean().item()),
                               'n_clean_correct': int(ok.sum())})
            print('[clean] {:<13} {:<5} acc {:.2f}'.format(arch, norm, 100.0 * ok.float().mean().item()), flush=True)
    with open(args.clean_out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['target', 'norm', 'clean_acc_percent', 'n_clean_correct'])
        w.writeheader(); w.writerows(clean_rows)
    print('[clean] saved {} ({:.0f}s)'.format(args.clean_out, time.time() - t0), flush=True)

    # ---- adversarial image sets ----
    todo = []
    for item in args.roots:
        tag, _, root = item.partition('=')
        if not root:
            tag, root = 'main', tag
        if not os.path.isdir(root):
            print('!! root not found, skipped: {} ({})'.format(tag, root), flush=True)
            continue
        for folder, attack, d in find_sets(root):
            if args.only and not re.search(args.only, folder + '/' + attack):
                continue
            todo.append((tag, folder, attack, d))
    done = set()
    if os.path.isfile(args.out):
        with open(args.out, newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        count = {}
        for r in rows:
            k = (r['root'], r['folder'], r['attack'])
            count[k] = count.get(k, 0) + 1
        done = {k for k, n in count.items() if n == len(args.targets) * len(norms)}
        if rows and list(rows[0].keys()) != fields:
            raise SystemExit('!! {} was written with other options (columns differ). Use another --out name.'.format(args.out))
        kept = [r for r in rows if (r['root'], r['folder'], r['attack']) in done]
        with open(args.out, 'w', newline='', encoding='utf-8') as f:      # drop half-written sets
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(kept)
    else:
        with open(args.out, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()
    print('[sets ] {} found, {} already done'.format(len(todo), sum((t[0], t[1], t[2]) in done for t in todo)), flush=True)

    n_bad = 0
    for i, (tag, folder, attack, d) in enumerate(todo):
        if (tag, folder, attack) in done:
            continue
        t1 = time.time()
        try:
            img = np.load(os.path.join(d, 'images.npy'))
            lab = np.load(os.path.join(d, 'labels.npy')).astype(np.int64)
        except Exception as e:
            print('!! cannot read {} / {}/{}: {!r}'.format(tag, folder, attack, e), flush=True); n_bad += 1
            continue
        if img.shape != clean_u8.shape or img.dtype != np.uint8 or not np.array_equal(lab, labels):
            print('!! unexpected shape/labels, skipped: {} / {}/{} {} {}'.format(tag, folder, attack, img.shape, img.dtype), flush=True)
            n_bad += 1
            continue
        diff = np.abs(img.astype(np.int16) - clean_u8.astype(np.int16))
        linf = int(diff.max())
        extra = {}
        if args.project > 0:
            over = diff > args.project
            extra = {'linf_saved_255': linf, 'n_img_over': int(over.reshape(len(img), -1).any(1).sum()), 'n_px_over': int(over.sum())}
            c16 = clean_u8.astype(np.int16)
            img = np.clip(np.clip(img.astype(np.int16), c16 - args.project, c16 + args.project), 0, 255).astype(np.uint8)
            linf = int(np.abs(img.astype(np.int16) - c16).max())
            assert linf <= args.project
            del c16, over
        del diff
        x = to_tensor(img)
        sub = substitute_name(folder)
        rows, msg = [], []
        for arch in args.targets:
            for norm in norms:
                wrong = predict(models[(arch, norm)], x, device, args.batch) != y
                ok = clean_ok[(arch, norm)]
                n_ok = int(ok.sum()); n_fooled = int((wrong & ok).sum())
                rows.append({'root': tag, 'folder': folder, 'substitute': sub, 'attack': attack, 'target': arch, 'norm': norm,
                             'asr_percent': '%.2f' % (100.0 * wrong.float().mean().item()),
                             'asr_cond_percent': '%.3f' % (100.0 * n_fooled / n_ok),
                             'n_fooled': n_fooled, 'n_clean_correct': n_ok, 'linf_255': linf, **extra})
            msg.append('/'.join('{:.2f}'.format(float(r['asr_percent'])) for r in rows[-len(norms):]))
        with open(args.out, 'a', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=fields).writerows(rows)
        note = '' if not extra else ' (saved {}, {} images / {} pixels over)'.format(extra['linf_saved_255'], extra['n_img_over'], extra['n_px_over'])
        print('[{:>4}/{}] {:<8} {:<22} {:<8} linf {:>2}{}  {}: {}  ({:.0f}s)'.format(
            i + 1, len(todo), tag, sub, attack, linf, note, '/'.join(norms), '  '.join(msg), time.time() - t1), flush=True)
    print('done: {}  (skipped with !!: {})'.format(args.out, n_bad), flush=True)


if __name__ == '__main__':
    main()
