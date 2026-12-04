"""BN 통계 재계산: 가중치·양자화 스케일은 그대로 두고 BN running mean/var 만 다시 계산한다.

학습과 같은 조건(학습 데이터·증강, 2-bit/32-bit 활성값 모드 교대)으로 forward 만 수행하고,
누적 평균(momentum=None)으로 통계를 구한다. 결과는 <원래 폴더>bn 에 저장된다.

예) python bn_recal.py --ids 13011 13012 --batches 200
    -> checkpoints/apot/resnet56_2bit_stochastic_13011bn/model_best.pth.tar
"""
import argparse
import json
import os
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from s2_common import load_surrogate, ckpt_path, MEAN, STD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', nargs='+', required=True)
    ap.add_argument('--bit', type=int, default=2)
    ap.add_argument('--batches', type=int, default=200, help='사용할 학습 배치 수 (배치 128 -> 200이면 25,600장)')
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--suffix', default='bn')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tf = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                             transforms.ToTensor(), transforms.Normalize(mean=MEAN, std=STD)])
    train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=tf)

    for ident in args.ids:
        out_dir = os.path.dirname(ckpt_path(ident + args.suffix, args.bit))
        out_file = os.path.join(out_dir, 'model_best.pth.tar')
        if os.path.isfile(out_file) and not args.force:
            print('[skip ] {} (exists)'.format(out_file))
            continue
        if not os.path.isfile(ckpt_path(ident, args.bit)):
            print('[miss ] {} not found, skipped'.format(ckpt_path(ident, args.bit)))
            continue
        # stochastic=True: 학습 때처럼 forward 마다 활성값 모드가 교대된다
        net = load_surrogate(ident, args.bit, stochastic=True)
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.reset_running_stats()
                m.momentum = None          # 누적 평균
        g = torch.Generator()
        g.manual_seed(args.seed)
        loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                             num_workers=2, generator=g)
        net.train()
        with torch.no_grad():
            for i, (x, _) in enumerate(loader):
                if i >= args.batches:
                    break
                net(x.cuda())
        net.eval()
        os.makedirs(out_dir, exist_ok=True)
        torch.save({'state_dict': net.state_dict(), 'bn_recal_from': ident,
                    'bn_recal_batches': args.batches}, out_file)
        with open(os.path.join(out_dir, 'bn_recal.json'), 'w', encoding='utf-8') as f:
            json.dump({'source': ckpt_path(ident, args.bit), 'batches': args.batches,
                       'batch_size': args.batch_size, 'seed': args.seed}, f, indent=1)
        print('[done ] {} -> {}'.format(ident, out_file))


if __name__ == '__main__':
    main()
