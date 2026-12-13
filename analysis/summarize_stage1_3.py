"""발표 이전 ~ 3단계 결과 집계: 논문 Ⅳ장 2~5절(표 2~4)과 본문 수치를 CSV에서 다시 계산한다.

usage: python summarize_stage1_3.py <results 폴더> [<출력 폴더>]
  <results 폴더>: results/fixed_norm (타겟의 학습 시 정규화로, PGD는 8/255 안으로 자른 이미지로 재평가한 값, 논문의 주 결과)
                  또는 results (원 코드 evaluate.py 로 평가한 값)
  두 폴더의 파일 구성은 같다 (export_fixed_norm.py 참고). 8단계에서 추가한 대조군(1316xbn)은
  <results 폴더>/stage8/results_s8_bn16.csv 가 있으면 함께 집계한다.

출력(출력 폴더를 주면): summary_stage1_configs.csv (2-bit 학습률 조건 15종),
                       summary_interventions.csv (개입 실험), summary_metrics.csv (내부 지표 평균과 상관)
통계 규칙은 summarize_stage4_7.py 와 같다 (시드별 타깃 평균 -> 평균 ± 표본 표준편차, 같은 시드끼리 짝 t-검정).
95% CI 는 같은 시드끼리의 차이 평균에 대한 t 분포 신뢰구간이다.
"""
import sys, glob, os, re
import numpy as np, pandas as pd
from scipy import stats

R = sys.argv[1]

_round = round


def round(x, n=0):
    """numpy 스칼라도 파이썬 float 과 같은 규칙으로 반올림한다 ('%.2f' 표기와 같은 결과: 6.365 -> 6.37)."""
    return _round(float(x), n)

OUT = sys.argv[2] if len(sys.argv) > 2 else None
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)


def rd(*pats):
    fs = [f for p in pats for f in sorted(glob.glob(os.path.join(R, p)))]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def pm(d):
    return d.drop_duplicates(['substitute', 'attack', 'target']).groupby(['attack', 'substitute']).asr_percent.mean()


def msd(v):
    v = np.asarray(v, float)
    return '%.2f ± %.2f (n=%d)' % (v.mean(), v.std(ddof=1), len(v))


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = a - b
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))      # 짝 차이 평균의 95% 신뢰구간 (t 분포)
    return dict(diff=round(d.mean(), 2), p=stats.ttest_rel(a, b).pvalue, n=len(d), wins=int((d > 0).sum()),
                ci95_lo=round(d.mean() - h, 2), ci95_hi=round(d.mean() + h, 2))


def show(tag, r):
    print('  %-34s %+.2f  95%% CI [%+.2f, %+.2f]  p=%.4f  n=%d  wins=%d' % (tag, r['diff'], r['ci95_lo'], r['ci95_hi'], r['p'], r['n'], r['wins']))
    return dict(comparison=tag, **r)


S5, S3 = [1, 2, 3, 4, 5], [1, 2, 3]

# ------------------------------------------------------------------ 발표 이전 (Ⅳ장 2절)
print('=' * 20, '[P] 발표 이전: 재현과 epoch 수 예비 실험 (PGD, 타깃 5종, 시드 미고정)')
P = pm(rd('presentation/p0_default_and_epochs.csv'))['pgd']
g = lambda ids: [P['2bit_QAA_%s' % i] for i in ids]
print('  FP32 %.2f | 2-bit QAA 전 %.2f | 공개 설정 x8 %s' % (P['FP32'], P['2bit_preQAA'], msd(g(range(120603, 120611)))))
print('  3 epoch %s | 5 epoch %s | 10 epoch %s' % (msd(g([120631, 120632, 120633])), msd(g([120651, 120652, 120653])), msd(g([1206101, 1206102, 1206103]))))
for name, f, ids in [('0.04 고정 5 epoch', 'p0_const_5epoch.csv', [120661, 120662, 120663]),
                     ('cos_iter 1 epoch', 'p0_cositer_1epoch_4attacks.csv', [120671, 120672, 120673]),
                     ('cos_iter 5 epoch', 'p0_cositer_5epoch.csv', [120681, 120682, 120683])]:
    q = pm(rd('presentation/' + f))['pgd']
    print('  %s %s' % (name, msd([q['2bit_QAA_%s' % i] for i in ids])))

# ------------------------------------------------------------------ 1단계 (표 2)
print('\n' + '=' * 20, '[1] 1단계: 2-bit 학습률 조건 (PGD, 타깃 5종)')
S1 = pm(rd('stage1/results_s1?.csv'))['pgd']
W1 = rd('stage1/results_s1?_whitebox.csv').drop_duplicates('substitute').set_index('substitute').clean_acc * 100
CFG = [('01', '0.04 고정 (공개 설정)'), ('12', '0.01 고정'), ('02', '0.004 고정'), ('13', '0.001 고정'), ('14', '0.0004 고정'),
       ('00', 'cos_iter 0.04 → 0'), ('11', 'cos_iter 0.04 → 0.004'), ('04', 'cos_iter 0.04 → 0.02'), ('03', '계단 90% 지점, 0.04 → 0.004'),
       ('08', '직선 0.04 → 0'), ('09', '지수 0.04 → 0.0004'), ('10', '계단 50% 지점, 0.04 → 0.004'),
       ('07', 'cos_iter 0.01 → 0'), ('05', 'cos_iter 0.02 → 0'), ('06', 'cos_iter 0.08 → 0')]
seeds_of = lambda c: sorted(int(k[-1]) for k in S1.index if re.fullmatch('2bit_QAA_13%s\\d' % c, k))
v = lambda c, ss: np.array([S1['2bit_QAA_13%s%d' % (c, s)] for s in ss])
rows1 = []
for c, name in CFG:
    ss = seeds_of(c); a = v(c, ss); acc = np.mean([W1['2bit_QAA_13%s%d' % (c, s)] for s in ss])
    rows1.append(dict(cfg=c, name=name, n=len(ss), asr=round(a.mean(), 2), asr_sd=round(a.std(ddof=1), 2), acc=round(acc, 2)))
    print('  %s %-30s %s  acc %.2f' % (c, name, msd(a), acc))
print('  학습률 0 (13151, 교대 모드 공격): ASR %.2f  acc %.2f' % (S1['2bit_QAA_13151'], W1['2bit_QAA_13151']))
tests = [show('cos_iter - 0.04', paired(v('00', S5), v('01', S5))), show('0.001 - 0.04', paired(v('13', S5), v('01', S5))),
         show('0.001 - cos_iter', paired(v('13', S5), v('00', S5))), show('0.001 - 0.004', paired(v('13', S5), v('02', S5))),
         show('0.004 - cos_iter', paired(v('02', S5), v('00', S5)))]

# ------------------------------------------------------------------ 2단계 (표 3)
print('\n' + '=' * 20, '[2] 2단계: 개입 실험 (PGD, 타깃 5종)')
S2 = pm(rd('stage2/results_s2.csv'))['pgd']
g2 = lambda ids: np.array([S2['2bit_QAA_%s' % i] for i in ids])
r16, avg, avgbn = g2(['1316%d' % s for s in S3]), g2(['1316%davg' % s for s in S3]), g2(['1316%davgbn' % s for s in S3])
bn01, bn00, bn13 = g2(['1301%dbn' % s for s in S5]), g2(['1300%dbn' % s for s in S3]), g2(['1313%dbn' % s for s in S3])
inter = [('BN 재계산 | 공개 설정 (시드 1~5)', v('01', S5), bn01),
         ('가중치 평균 | 공개 설정 재학습 (시드 1~3)', r16, avg),
         ('가중치 평균 + BN 재계산 | 공개 설정 재학습', r16, avgbn),
         ('BN 재계산 | cos_iter (시드 1~3)', v('00', S3), bn00),
         ('BN 재계산 | 0.001 고정 (시드 1~3)', v('13', S3), bn13)]
f8 = os.path.join(R, 'stage8', 'results_s8_bn16.csv')
if os.path.isfile(f8):
    B8 = pm(pd.read_csv(f8))['pgd']; b16 = np.array([B8['2bit_QAA_1316%dbn' % s] for s in S3])
    inter.insert(1, ('BN 재계산 | 공개 설정 재학습 (시드 1~3)', r16, b16))
rows2 = []
for name, before, after in inter:
    r = paired(after, before)
    rows2.append(dict(intervention=name, before=msd(before), after=msd(after), **r))
    print('  %-44s %s -> %s  %+.2f  95%% CI [%+.2f, %+.2f]  p=%.4f  wins=%d/%d' % (name, msd(before), msd(after), r['diff'], r['ci95_lo'], r['ci95_hi'], r['p'], r['wins'], r['n']))
print('  QAA 전 모델: 교대 모드 공격 %.2f -> BN 재계산 후 %.2f (%+.2f)' % (S1['2bit_QAA_13151'], S2['2bit_QAA_prebn'], S2['2bit_QAA_prebn'] - S1['2bit_QAA_13151']))
print('  원래 시드 1~3 (재학습 전): 공개 설정 %s | cos_iter %.2f | 0.001 고정 %.2f' % (msd(v('01', S3)), v('00', S3).mean(), v('13', S3).mean()))
print('  같은 시드 재학습 - 원래 학습 (공개 설정):', np.round(r16 - v('01', S3), 2))
tests += [show('가중치 평균 - cos_iter (시드 1~3)', paired(avg, v('00', S3))), show('가중치 평균 - 0.001 (시드 1~3)', paired(avg, v('13', S3)))]
if os.path.isfile(f8):
    tests += [show('가중치 평균 - BN만 재계산 (같은 재학습)', paired(avg, b16)), show('평균+BN - BN만 재계산 (같은 재학습)', paired(avgbn, b16)),
              show('평균+BN - 가중치 평균 (같은 재학습)', paired(avgbn, avg))]

# ------------------------------------------------------------------ 2단계 내부 지표 (표 4, 그림 2)
print('\n' + '=' * 20, '[M] 내부 지표 (2-bit: 2단계, 3·4-bit: 3단계)')
M = pd.read_csv(os.path.join(R, 'stage2/stage2_metrics.csv'), dtype={'id': str}); M = M[M.id != 'targets_pairwise'].copy()
allasr = pd.concat([S1, S2]); M['asr'] = M.id.map(lambda i: allasr.get('2bit_QAA_%s' % i, np.nan))
M.loc[M.id == 'pre', 'asr'] = P['2bit_preQAA']; M.loc[M.id == 'fp32', 'asr'] = P['FP32']


def grp(i):
    if i in ('pre', 'fp32', 'prebn'): return i
    return i[2:4] + ('avgbn' if i.endswith('avgbn') else 'avg' if i.endswith('avg') else 'bn' if i.endswith('bn') else '')


M['group'] = M.id.map(grp)
T4 = M.groupby('group')[['acc_q', 'acc_fp', 'cos_t_comb', 'rel_w', 'code_changed_pct', 'asr']].mean()
T4['rel_w_pct'] = T4.rel_w * 100
T4 = T4.loc[['pre', '14', '13', '02', '12', '01', '00', '16avg', '16', 'prebn', 'fp32']]
print(T4[['acc_q', 'acc_fp', 'cos_t_comb', 'rel_w_pct', 'code_changed_pct', 'asr']].round({'acc_q': 2, 'acc_fp': 2, 'cos_t_comb': 4, 'rel_w_pct': 2, 'code_changed_pct': 2, 'asr': 2}).to_string())
q = M[~M.id.isin(['fp32', 'pre'])]
cor = []
for c in ['cos_t_comb', 'sign_t_comb', 'acc_q', 'cos_mode', 'rel_w', 'code_changed_pct']:
    cor.append(dict(bit=2, n=len(q), metric=c, pearson=round(np.corrcoef(q[c], q.asr)[0, 1], 3), spearman=round(stats.spearmanr(q[c], q.asr)[0], 3)))
print('  2-bit QAA 계열 %d개의 ASR 상관:' % len(q), {r['metric']: (r['pearson'], r['spearman']) for r in cor})
for b in (3, 4):
    Sb = pm(rd('stage3/results_s3_%dbit.csv' % b))['pgd']; L = pm(rd('stage3/results_s3_%dbit_lr0.csv' % b))['pgd']
    Mb = pd.read_csv(os.path.join(R, 'stage3/stage3_metrics_%dbit.csv' % b), dtype={'id': str}); Mb = Mb[Mb.id != 'targets_pairwise'].copy()
    Mb['asr'] = Mb.id.map(lambda i: Sb.get('%dbit_preQAA' % b if i == 'pre' else '%dbit_QAA_%s' % (b, i)))
    qb = Mb[Mb.id != 'pre']; Mb['cfg'] = Mb.id.map(lambda i: 'pre' if i == 'pre' else i[2:4])
    r = np.corrcoef(qb.cos_t_comb, qb.asr)[0, 1]
    cor.append(dict(bit=b, n=len(qb), metric='cos_t_comb', pearson=round(r, 3), spearman=round(stats.spearmanr(qb.cos_t_comb, qb.asr)[0], 3)))
    print('  %d-bit: QAA 전 단일 모드 %.2f | 교대 모드(학습률 0) %.2f | 정렬-ASR 상관 r=%.3f (n=%d)' % (b, Sb['%dbit_preQAA' % b], L.iloc[0], r, len(qb)))
    print(Mb.groupby('cfg')[['acc_q', 'acc_fp', 'cos_t_comb', 'rel_w', 'code_changed_pct', 'asr']].mean().round(4).to_string())

if OUT:
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows1).to_csv(os.path.join(OUT, 'summary_stage1_configs.csv'), index=False)
    pd.DataFrame(rows2).to_csv(os.path.join(OUT, 'summary_interventions.csv'), index=False)
    T4.reset_index().to_csv(os.path.join(OUT, 'summary_metrics.csv'), index=False)
    pd.DataFrame(cor).to_csv(os.path.join(OUT, 'summary_metric_correlations.csv'), index=False)
    pd.DataFrame(tests).to_csv(os.path.join(OUT, 'summary_tests_stage1_3.csv'), index=False)
    print('\nsaved to', OUT)
