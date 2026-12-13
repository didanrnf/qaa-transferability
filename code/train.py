import argparse
from fnmatch import fnmatch
import os
import time
import shutil
import math
import json
import csv
import random

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

import torchvision
import torchvision.transforms as transforms
from urllib3 import Retry

from models.apot import *

parser = argparse.ArgumentParser(description='PyTorch Cifar10 Training')
parser.add_argument('--epochs', default=1, type=int, metavar='N', help='number of total epochs to run. default=300')
parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet56')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N', help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=128, type=int, metavar='N', help='mini-batch size (default: 128),only used for train')
parser.add_argument('--lr', '--learning-rate', default=4e-2, type=float, metavar='LR', help='initial learning rate')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M', help='momentum')
parser.add_argument('--weight-decay', '--wd', default=1e-4, type=float, metavar='W', help='weight decay (default: 1e-4)')
parser.add_argument('--print-freq', '-p', default=100, type=int, metavar='N', help='print frequency (default: 10)')
parser.add_argument('--resume', default=True, type=bool, help='')
parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true', help='evaluate model on validation set')
parser.add_argument('-ct', '--cifar-type', default='10', type=int, metavar='CT', help='10 for cifar10,100 for cifar100 (default: 10)')
parser.add_argument('--init', help='initialize form pre-trained floating point model', type=str, default='')
parser.add_argument('-id', '--device', default='0', type=str, help='gpu device')
parser.add_argument('--bit', default=2, type=int, help='the bit-width of the quantized network')

parser.add_argument('--stochastic', default=True, type=bool, help='turn on or off stochastic mode')
parser.add_argument('--ckpt_id', default='120603', type=str, help='ckpt_id for each trial')
# ---- 학습률 스케줄 실험용 옵션 (기본값이면 이전 결과와 동일하게 동작) ----
parser.add_argument('--sched', default='cosine',
                    choices=['cosine', 'const', 'cos_iter', 'linear_iter', 'step_iter', 'exp_iter'],
                    help='cosine: 원본(epoch마다, T_0=5) / const: 고정 / '
                         'cos_iter: 반복마다 코사인 / linear_iter: 반복마다 직선 / '
                         'step_iter: --drop_at 지점에서 --end_ratio로 한 번에 낮춤 / exp_iter: 지수 감쇠')
parser.add_argument('--lr_scale', default=1.0, type=float,
                    help='세 파라미터 그룹(가중치, act_alpha, wgt_alpha)의 학습률에 모두 곱하는 배율')
parser.add_argument('--end_ratio', default=0.0, type=float,
                    help='*_iter 스케줄의 마지막 학습률 = 시작 학습률 x end_ratio (exp_iter는 0이면 0.01로 처리)')
parser.add_argument('--drop_at', default=0.5, type=float,
                    help='step_iter에서 학습률을 낮추는 진행도(0~1)')
parser.add_argument('--seed', default=None, type=int, help='지정하면 학습 난수를 고정')
parser.add_argument('--qat_from', default='', type=str,
                    help='주어진 체크포인트(32-bit 모델 또는 더 높은 비트폭의 양자화 모델)에서 시작해 --bit 비트 양자화 모델(QAA 전 모델)을 새로 학습. '
                         '지정하면 --resume, --stochastic 을 끄고 --init 으로 사용한다. 결과: checkpoints/apot/<arch>_<bit>bit')
parser.add_argument('--avg_last', default=0, type=int,
                    help='마지막 N번의 업데이트 직후 가중치(BN 통계 포함)를 평균해 <저장 폴더>avg 에 따로 저장 (0이면 끔)')

best_prec = 0
args = parser.parse_args()
if args.qat_from:
    args.resume = False
    args.stochastic = False
    args.init = args.qat_from


def main():
    global args, best_prec

    use_gpu = torch.cuda.is_available()
    print('=> Building model...')
    model=None
 
    if use_gpu:
        float = True if args.bit == 32 else False
        if args.arch == 'resnet56':
            model = resnet56_cifar(float=float, stochastic=args.stochastic)
        elif args.arch == 'resnet20':
            model = resnet20_cifar(float=float, stochastic=args.stochastic)
        else:
            print('Architecture not support!')
            return

        num = 0
        if not float:
            for m in model.modules():
                if isinstance(m, QuantConv2d):
                    m.update_params(bit=args.bit)
                    num += 1

        model = nn.DataParallel(model).cuda()
        if args.resume:
            ckpt_dir = './checkpoints/apot/{}_{}bit/model_best.pth.tar'.format(args.arch, args.bit)
            model.load_state_dict(torch.load(ckpt_dir)['state_dict'])
            print('training resumed from {}'.format(ckpt_dir))

        criterion = nn.CrossEntropyLoss().cuda()
        model_params = []
        for name, params in model.module.named_parameters():
            GROUP_IDX.setdefault('act' if 'act_alpha' in name else 'wgt' if 'wgt_alpha' in name else 'weight',
                                 len(model_params))
            if 'act_alpha' in name:
                model_params += [{'params': [params], 'lr': 1e-1 * args.lr_scale, 'weight_decay': 1e-4}]
            elif 'wgt_alpha' in name:
                model_params += [{'params': [params], 'lr': 2e-2 * args.lr_scale, 'weight_decay': 1e-4}]
            else:
                model_params += [{'params': [params]}]
        optimizer = torch.optim.SGD(model_params, lr=args.lr * args.lr_scale, momentum=0.9, weight_decay=args.weight_decay)
        if args.sched == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5)
        elif args.sched == 'const':
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)
        else:
            scheduler = None  # *_iter: 데이터로더를 만든 뒤 전체 반복 수에 맞춰 생성
        cudnn.benchmark = True
    else:
        print('Cuda is not available!')
        return

    stochastic_name = '_stochastic_' + args.ckpt_id if args.stochastic else ''
    fdir = './checkpoints/apot/'+str(args.arch)+'_'+str(args.bit)+'bit'+stochastic_name
    print('save dir: {}'.format(fdir))
    if not os.path.exists(fdir):
        os.makedirs(fdir)

    if args.init:
        if os.path.isfile(args.init):
            print("=> loading pre-trained model")
            checkpoint = torch.load(args.init)
            sd = checkpoint['state_dict']
            own = model.state_dict()
            # 'module.' 접두사가 달라도 맞춰서 불러온다
            if not any(k in own for k in sd):
                sd = {('module.' + k if not k.startswith('module.') else k[len('module.'):]): v for k, v in sd.items()}
            matched = [k for k in sd if k in own and own[k].shape == sd[k].shape]
            n_w = sum(1 for k in matched if k.endswith('.weight') and own[k].dim() > 1)
            n_w_all = sum(1 for k, v in own.items() if k.endswith('.weight') and v.dim() > 1)
            model.load_state_dict({k: sd[k] for k in matched}, strict=False)
            print('init: loaded {} tensors ({} / {} conv·fc weights) from {}'.format(len(matched), n_w, n_w_all, args.init))
            if n_w < n_w_all:
                print('init: conv/fc weights missing -> stop')
                exit(1)
        else:
            print('No pre-trained model found !')
            exit()

    print('=> loading cifar10 data...')
    normalize = transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    train_dataset = torchvision.datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]))
    trainloader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)

    if args.sched.endswith('_iter'):
        total_iters = args.epochs * len(trainloader)
        if args.sched == 'cos_iter' and args.end_ratio == 0.0:
            # 이전 실험(120671~3, 120681~3)과 완전히 같은 경로
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_iters)
        else:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=make_lr_lambda(total_iters))
        print('iter schedule: {} total_iters={} end_ratio={} drop_at={}'.format(
            args.sched, total_iters, args.end_ratio, args.drop_at))
    AVG['total'] = args.epochs * len(trainloader)
    AVG['start'] = AVG['total'] - args.avg_last if args.avg_last > 0 else None
    lr_log = open(os.path.join(fdir, 'lr_trace.csv'), 'w', newline='')
    lr_writer = csv.writer(lr_log)
    lr_writer.writerow(['epoch', 'iter', 'lr_weight', 'lr_act_alpha', 'lr_wgt_alpha', 'loss', 'prec'])

    test_dataset = torchvision.datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ]))
    testloader = torch.utils.data.DataLoader(test_dataset, batch_size=100, shuffle=False, num_workers=2)

    if args.evaluate:
        validate(testloader, model, criterion)
        model.module.show_params()
        return

    for epoch in range(args.start_epoch, args.epochs):

        if epoch%10 == 1:
            model.module.show_params()
        if args.sched.endswith('_iter'):
            train(trainloader, model, criterion, optimizer, epoch, iter_scheduler=scheduler, lr_writer=lr_writer)
        else:
            train(trainloader, model, criterion, optimizer, epoch, lr_writer=lr_writer)
            scheduler.step()

        # evaluate on test set
        prec = validate(testloader, model, criterion)
        print('test_acc: {}, epoch: {}'.format(prec, epoch))

        # remember best precision and save checkpoint
        is_best = prec
        best_prec = max(prec, best_prec)
        print('best acc: {:1f}'.format(best_prec))
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_prec': best_prec,
            'optimizer': optimizer.state_dict(),
        }, is_best, fdir)

    lr_log.close()
    if AVG['start'] is not None:
        save_average(fdir, prec)
    with open(os.path.join(fdir, 'train_meta.json'), 'w', encoding='utf-8') as f:
        json.dump({'args': vars(args), 'final_test_acc': prec}, f, ensure_ascii=False, indent=1)


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def train(trainloader, model, criterion, optimizer, epoch, iter_scheduler=None, lr_writer=None):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()

    model.train()

    end = time.time()
    for i, (input, target) in enumerate(trainloader):
        # measure data loading time
        data_time.update(time.time() - end)

        input, target = input.cuda(), target.cuda()

        # compute output
        output = model(input)
        loss = criterion(output, target)
        if not torch.isfinite(loss):
            # 발산하면 바로 멈춘다 (NaN 모델로 뒤 단계가 돌지 않게)
            print('[nan  ] loss is not finite at epoch {} iter {} -> stop'.format(epoch, i))
            model.module.show_params()
            exit(3)

        # measure accuracy and record loss
        prec = accuracy(output, target)[0]
        losses.update(loss.item(), input.size(0))
        top1.update(prec.item(), input.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        if lr_writer is not None and (i % 10 == 0 or i == len(trainloader) - 1):
            lr_writer.writerow([epoch, i, '%.6g' % lr_of(optimizer, 'weight'),
                                '%.6g' % lr_of(optimizer, 'act'), '%.6g' % lr_of(optimizer, 'wgt'),
                                '%.4f' % loss.item(), '%.2f' % prec.item()])
        optimizer.step()
        if iter_scheduler is not None:
            iter_scheduler.step()
        avg_update(model)

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            print('LR {:.5f}  '.format(lr_of(optimizer, 'weight')), end='')
            print('Epoch: [{0}][{1}/{2}]\t'
                  'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'Prec {top1.val:.3f}% ({top1.avg:.3f}%)'.format(
                   epoch, i, len(trainloader), batch_time=batch_time,
                   data_time=data_time, loss=losses, top1=top1))

def validate(val_loader, model, criterion):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()

    # switch to evaluate mode
    model.eval()

    end = time.time()
    for i, (input, target) in enumerate(val_loader):
        input, target = input.cuda(), target.cuda()

        # compute output
        output = model(input)
        loss = criterion(output, target)

        # measure accuracy and record loss
        prec = accuracy(output, target)[0]
        losses.update(loss.item(), input.size(0))
        top1.update(prec.item(), input.size(0))

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            print('Test: [{0}/{1}]\t'
                'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                'Prec {top1.val:.3f}% ({top1.avg:.3f}%)'.format(
                i, len(val_loader), batch_time=batch_time, loss=losses,
                top1=top1))
    print(' * Prec {top1.avg:.3f}% '.format(top1=top1))

    return top1.avg


def make_lr_lambda(total_iters):
    """진행도 p = step / total_iters 에 따른 학습률 배율 (시작 1.0 -> 끝 end_ratio)"""
    r = args.end_ratio
    def f(step):
        p = min(step / total_iters, 1.0)
        if args.sched == 'cos_iter':
            return r + (1 - r) * 0.5 * (1 + math.cos(math.pi * p))
        if args.sched == 'linear_iter':
            return r + (1 - r) * (1 - p)
        if args.sched == 'step_iter':
            return 1.0 if p < args.drop_at else r
        if args.sched == 'exp_iter':
            rr = r if r > 0 else 0.01
            return rr ** p
        raise ValueError(args.sched)
    return f


AVG = {'step': 0, 'start': None, 'total': 0, 'sum': None, 'n': 0}
def avg_update(model):
    """업데이트 직후 호출. 마지막 avg_last번의 상태를 누적한다."""
    AVG['step'] += 1
    if AVG['start'] is None or AVG['step'] <= AVG['start']:
        return
    sd = model.state_dict()
    if AVG['sum'] is None:
        AVG['sum'] = {k: v.detach().clone().double() if v.is_floating_point() else v.detach().clone()
                      for k, v in sd.items()}
    else:
        for k, v in sd.items():
            if v.is_floating_point():
                AVG['sum'][k] += v.detach().double()
            else:
                AVG['sum'][k] = v.detach().clone()
    AVG['n'] += 1


def save_average(fdir, last_prec):
    n = AVG['n']
    sd = {k: (v / n).float() if v.is_floating_point() else v for k, v in AVG['sum'].items()}
    adir = fdir + 'avg'
    os.makedirs(adir, exist_ok=True)
    torch.save({'epoch': args.epochs, 'state_dict': sd, 'avg_last': n, 'source': fdir},
               os.path.join(adir, 'model_best.pth.tar'))
    with open(os.path.join(adir, 'train_meta.json'), 'w', encoding='utf-8') as f:
        json.dump({'args': vars(args), 'averaged_updates': n, 'source_final_test_acc': last_prec},
                  f, ensure_ascii=False, indent=1)
    print('averaged last {} updates -> {}'.format(n, adir))


GROUP_IDX = {}   # 파라미터 그룹 종류 -> 첫 그룹 번호 (학습률 기록용)
def lr_of(optimizer, kind):
    idx = GROUP_IDX.get(kind)
    return optimizer.param_groups[idx]['lr'] if idx is not None else float('nan')


def save_checkpoint(state, is_best, fdir):
    filepath = os.path.join(fdir, 'checkpoint.pth')
    torch.save(state, filepath)
    if is_best:
        shutil.copyfile(filepath, os.path.join(fdir, 'model_best.pth.tar'))


def adjust_learning_rate(optimizer, epoch):
    """For resnet, the lr starts from 0.1, and is divided by 10 at 80 and 120 epochs"""
    adjust_list = [150, 225]
    if epoch in adjust_list:
        for param_group in optimizer.param_groups:
            param_group['lr'] = param_group['lr'] * 0.1


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


if __name__=='__main__':
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    main()