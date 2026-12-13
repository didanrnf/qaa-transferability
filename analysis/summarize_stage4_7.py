"""4~7단계 결과 집계: 논문 표 5~7과 본문 수치를 CSV에서 다시 계산한다.
usage: python summarize_stage4_7.py <results 폴더> [<출력 폴더>]
  <results>/stage1, stage3, stage4, stage5, stage6, stage7 의 CSV를 읽는다.
  <results 폴더>: results/fixed_norm (타깃의 학습 시 정규화로, PGD는 8/255 안으로 자른 이미지로 재평가한 값, 논문의 주 결과. export_fixed_norm.py 가 만든다)
                  또는 results (원 코드 evaluate.py 로 평가한 값). 두 폴더의 파일 구성은 같다.
출력(출력 폴더를 주면): summary_cells.csv (비트폭×공격×조건 평균·표준편차·시드 수),
                       summary_cases.csv (12개 조합: 공개 설정, 최고 고정 학습률, cos_iter, 짝 비교, Holm 보정 p),
                       summary_shortfall.csv (조합별 최고 평균과의 차이),
                       summary_generalization_2bit.csv (2-bit 세 조건의 다른 공격·보류 타깃),
                       summary_tests.csv (본문에 쓴 짝 t-검정)
계산 규칙
  - ASR: 대체 모델(시드)마다 타깃 평균을 구한 뒤, 조건별로 시드 평균 ± 표본 표준편차.
  - 조건 간 비교: 같은 시드끼리 짝지은 t-검정(공통 시드만 사용), Δ는 짝 차이의 평균.
  - Holm 보정: '감쇠(cos_iter) 대 공개 설정' 12개 비교(비트폭 3 × 공격 4)를 한 묶음으로 보정.
"""
import sys, glob, os
import numpy as np, pandas as pd
from scipy import stats

R = sys.argv[1]

_round = round


def round(x, n=0):
    """numpy 스칼라도 파이썬 float 과 같은 규칙으로 반올림한다 ('%.2f' 표기와 같은 결과: 6.365 -> 6.37)."""
    return _round(float(x), n)

OUT = sys.argv[2] if len(sys.argv) > 2 else None
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 200)

CFG = {'01': '0.04', '14': '0.0004', '13': '0.001', '02': '0.004', '12': '0.01', '00': 'cos_iter', '08': 'linear', '09': 'exp'}
CONST = ['0.0004', '0.001', '0.004', '0.01', '0.04']
ATK = ['pgd', 'mi_fgsm', 'ci_fgsm', 'fia']


def per_model(files, bit):
    """CSV 여러 개 -> (attack, id) 별 타깃 평균 ASR. id는 13<설정 2자리><시드>."""
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d.substitute.str.startswith(f'{bit}bit_QAA_')].copy()
    d['id'] = d.substitute.str.split('_').str[-1]
    d = d[d.id.str.len() == 5]
    d = d.drop_duplicates(['attack', 'id', 'target'])
    m = d.groupby(['attack', 'id']).asr_percent.mean().reset_index()
    m['bit'] = bit; m['cfg'] = m.id.str[2:4]; m['seed'] = m.id.str[4].astype(int)
    return m[m.cfg.isin(CFG)]


def g(*pats):
    out = []
    for p in pats: out += sorted(glob.glob(os.path.join(R, p)))
    return out


M = pd.concat([
    per_model(g('stage1/results_s1?.csv', 'stage5/results_s5_mi_fgsm.csv', 'stage5/results_s5_ci_fgsm.csv',
                'stage5/results_s5b_mi_fgsm.csv', 'stage5/results_s5b_ci_fgsm.csv',
                'stage5/results_s5_fia.csv', 'stage6/results_s6_2bit_decay_mi_fgsm.csv', 'stage6/results_s6_2bit_decay_ci_fgsm.csv',
                'stage7/results_s7_2bit_fia.csv'), 2),
    per_model(g('stage3/results_s3_3bit.csv', 'stage5/results_s5c_3bit_pgd.csv', 'stage5/results_s5c_3bit_mi_fgsm.csv',
                'stage5/results_s5c_3bit_ci_fgsm.csv', 'stage6/results_s6_3bit_s45_pgd.csv',
                'stage6/results_s6_3bit_s45_mi_fgsm.csv', 'stage6/results_s6_3bit_s45_ci_fgsm.csv', 'stage7/results_s7_3bit_fia.csv'), 3),
    per_model(g('stage3/results_s3_4bit.csv', 'stage6/results_s6_4bit_pgd.csv', 'stage6/results_s6_4bit_mi_fgsm.csv',
                'stage6/results_s6_4bit_ci_fgsm.csv', 'stage7/results_s7_4bit_fia.csv'), 4)], ignore_index=True)
M['choice'] = M.cfg.map(CFG)


def vals(bit, atk, choice, df=M):
    s = df[(df.bit == bit) & (df.attack == atk) & (df.choice == choice)].set_index('seed').asr_percent
    return s.sort_index()


def ms(s): return f'{s.mean():.2f} ± {s.std(ddof=1):.2f} (n={len(s)})'


def paired(a, b):
    """공통 시드로 짝지은 t-검정. 반환: (Δ=mean(a-b), p, n, a가 높은 시드 수)"""
    idx = a.index.intersection(b.index); d = a.loc[idx] - b.loc[idx]
    p = stats.ttest_rel(a.loc[idx], b.loc[idx]).pvalue
    return d.mean(), p, len(idx), int((d > 0).sum())


def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


print('=' * 20, '[A] 비트폭 x 공격 x 조건: 평균 ± 표준편차 (타깃 5종 평균)')
cells = M.groupby(['bit', 'attack', 'choice']).asr_percent.agg(['mean', lambda x: x.std(ddof=1), 'count']).round(2)
cells.columns = ['mean', 'sd', 'n']
print(cells.unstack('attack').to_string())

print('\n' + '=' * 20, '[A2] QAA 전 모델(단일 모드) 비트폭 x 공격')
PRE = {}
for bit, fs in {2: g('stage1/results_s1A.csv', 'stage5/results_s5_mi_fgsm.csv', 'stage5/results_s5_ci_fgsm.csv', 'stage5/results_s5_fia.csv'),
                3: g('stage3/results_s3_3bit.csv', 'stage5/results_s5c_3bit_mi_fgsm.csv', 'stage5/results_s5c_3bit_ci_fgsm.csv', 'stage7/results_s7_3bit_fia.csv'),
                4: g('stage3/results_s3_4bit.csv', 'stage6/results_s6_4bit_mi_fgsm.csv', 'stage6/results_s6_4bit_ci_fgsm.csv', 'stage7/results_s7_4bit_fia.csv')}.items():
    d = pd.concat([pd.read_csv(f) for f in fs]); d = d[d.substitute == f'{bit}bit_preQAA'].drop_duplicates(['attack', 'target'])
    for atk, v in d.groupby('attack').asr_percent.mean().items(): PRE[(bit, atk)] = round(v, 2)
print(' ', PRE)

print('\n' + '=' * 20, '[B] 2-bit PGD 기본 비교 (초안 수치 재확인)')
for a, b in [('cos_iter', '0.04'), ('0.001', '0.04'), ('0.001', 'cos_iter')]:
    d, p, n, w = paired(vals(2, 'pgd', a), vals(2, 'pgd', b)); print(f'  {a} - {b}: {d:+.2f} p={p:.4f} n={n} wins={w}')

print('\n' + '=' * 20, '[C] 12개 조합 요약: 공개 설정, 최고 고정 학습률, cos_iter')
rows = []; tests = []
for bit in (2, 3, 4):
    for atk in ATK:
        mean = {c: vals(bit, atk, c).mean() for c in CONST}
        best = max(mean, key=mean.get)
        cos, rel, bst = vals(bit, atk, 'cos_iter'), vals(bit, atk, '0.04'), vals(bit, atk, best)
        d1, p1, n1, w1 = paired(cos, rel); d2, p2, n2, w2 = paired(cos, bst)
        rows.append(dict(bit=bit, attack=atk, released=ms(rel), best_const=best, best_const_asr=ms(bst), cos_iter=ms(cos),
                         d_cos_rel=round(d1, 2), p_cos_rel=p1, n_cos_rel=n1, wins_cos_rel=w1,
                         d_cos_best=round(d2, 2), p_cos_best=p2, n_cos_best=n2, wins_cos_best=w2))
S = pd.DataFrame(rows); S['p_cos_rel_holm'] = holm(S.p_cos_rel.values)
print(S.round(4).to_string())
print('  cos_iter > released (평균):', int((S.d_cos_rel > 0).sum()), '/', len(S), ';  p<0.05:', int((S.p_cos_rel < 0.05).sum()),
      ';  Holm 보정 후 p<0.05:', int((S.p_cos_rel_holm < 0.05).sum()))

print('\n' + '=' * 20, '[D] 조건별 최고값 대비 차이(%p): 각 조합에서 6개 선택지 중 최고 평균과의 차이')
mm = M[M.choice.isin(CONST + ['cos_iter'])].groupby(['bit', 'attack', 'choice']).asr_percent.mean().unstack()[CONST + ['cos_iter']]
short = (mm.max(axis=1).values[:, None] - mm)
print(short.round(2).to_string())
print('  최대:', short.max().round(2).to_dict()); print('  평균:', short.mean().round(2).to_dict())
print('  1위 횟수:', mm.idxmax(axis=1).value_counts().to_dict())

print('\n' + '=' * 20, '[E] 2-bit 감쇠 모양 (PGD는 1단계, MI/CI는 6단계, FIA는 7단계)')
for atk in ATK:
    print(' ', atk, {c: ms(vals(2, atk, c)) for c in ('cos_iter', 'linear', 'exp')})
    for c in ('linear', 'exp'):
        d, p, n, w = paired(vals(2, atk, c), vals(2, atk, 'cos_iter')); print(f'     {c} - cos_iter (공통 시드): {d:+.2f} p={p:.3f} n={n}')

print('\n' + '=' * 20, '[F] 표 5/6용: 비트폭별 PGD 세 조건과 짝 비교')
for bit in (2, 3, 4):
    rel, cos, c1 = vals(bit, 'pgd', '0.04'), vals(bit, 'pgd', 'cos_iter'), vals(bit, 'pgd', '0.001')
    print(f'  {bit}-bit released {ms(rel)} | cos_iter {ms(cos)} | 0.001 {ms(c1)}')
    for nm, a, b in [('cos-rel', cos, rel), ('0.001-rel', c1, rel), ('0.001-cos', c1, cos)]:
        d, p, n, w = paired(a, b); print(f'      {nm}: {d:+.2f} p={p:.4f} n={n} wins={w}'); tests.append(dict(group='pgd_bit', bit=bit, comp=nm, delta=d, p=p, n=n, wins=w))

print('\n' + '=' * 20, '[G] 2-bit 세 조건의 공격·타깃 일반화 (5단계, 시드 5개)')
def load_sub(f):
    d = pd.read_csv(os.path.join(R, f)); d['m'] = d.substitute
    return d
gen = {'PGD, 5 targets': pd.concat([pd.read_csv(f) for f in g('stage1/results_s1?.csv')]),
       'PGD, 8 hold-out targets': load_sub('stage5/results_s5_holdout_pgd.csv'),
       'MI-FGSM': load_sub('stage5/results_s5_mi_fgsm.csv'), 'CI-FGSM': load_sub('stage5/results_s5_ci_fgsm.csv'),
       'FIA': load_sub('stage5/results_s5_fia.csv')}
grow = []
for name, d in gen.items():
    d = d.drop_duplicates(['substitute', 'attack', 'target'])
    pm = d.groupby('substitute').asr_percent.mean()
    def v(cfg): return pd.Series({s: pm[f'2bit_QAA_13{cfg}{s}'] for s in range(1, 6)})
    rel, cos, c1 = v('01'), v('00'), v('13')
    base = {k: (round(pm[k], 2) if k in pm.index else None) for k in ('FP32', '2bit_preQAA')}
    r = dict(case=name, fp32=base['FP32'], pre=base['2bit_preQAA'], released=ms(rel), cos_iter=ms(cos), c001=ms(c1))
    for nm, a, b in [('cos-rel', cos, rel), ('0.001-rel', c1, rel), ('0.001-cos', c1, cos)]:
        dd, p, n, w = paired(a, b); r[nm] = f'{dd:+.2f} (p={p:.4f}, {w}/{n})'; tests.append(dict(group='gen2bit', case=name, comp=nm, delta=dd, p=p, n=n, wins=w))
    # 타깃별: 평균이 오른 타깃 수
    pt = d[d.substitute.str.startswith('2bit_QAA_13')].copy(); pt['cfg'] = pt.substitute.str[11:13]
    t = pt.groupby(['cfg', 'target']).asr_percent.mean().unstack(0)
    r['targets cos>rel'] = f"{int((t['00'] > t['01']).sum())}/{len(t)}"; r['targets 0.001>rel'] = f"{int((t['13'] > t['01']).sum())}/{len(t)}"
    r['targets 0.001>cos'] = f"{int((t['13'] > t['00']).sum())}/{len(t)}"
    grow.append(r)
G = pd.DataFrame(grow); print(G.T.to_string())

print('\n' + '=' * 20, '[H] 화이트박스(대체 모델 자신에 대한) 공격 성공률, 2-bit (5단계)')
for atk in ('mi_fgsm', 'ci_fgsm', 'fia'):
    w = pd.read_csv(os.path.join(R, f'stage5/results_s5_{atk}_whitebox.csv')); w['cfg'] = w.substitute.str[11:13]
    print(' ', atk, (w.groupby('cfg').whitebox_asr.mean() * 100).round(2).to_dict())

print('\n' + '=' * 20, '[I] 직접 학습한 2-bit QAA 전 모델 (4단계)')
d4 = pd.read_csv(os.path.join(R, 'stage4/results_s4_own2bit.csv')); p4 = d4.groupby('substitute').asr_percent.mean()
lr0 = pd.read_csv(os.path.join(R, 'stage4/results_s4_own2bit_lr0.csv')).asr_percent.mean()
print(f"  pre-QAA 단일 모드 {p4['2bit_preQAA']:.2f} | 교대 모드(LR=0) {lr0:.2f}")
def v4(cfg): return pd.Series({s: p4[f'2bit_QAA_13{cfg}{s}'] for s in (1, 2, 3)})
rel, cos, c1 = v4('01'), v4('00'), v4('13'); print(f'  released {ms(rel)} | cos_iter {ms(cos)} | 0.001 {ms(c1)}')
for nm, a, b in [('cos-rel', cos, rel), ('0.001-rel', c1, rel), ('0.001-cos', c1, cos)]:
    dd, p, n, w = paired(a, b); print(f'      {nm}: {dd:+.2f} p={p:.4f} n={n} wins={w}'); tests.append(dict(group='own2bit', comp=nm, delta=dd, p=p, n=n, wins=w))
m4 = pd.read_csv(os.path.join(R, 'stage4/stage4_metrics_own2bit.csv')); m4 = m4[m4.id != 'targets_pairwise'].copy()
m4['cfg'] = m4.id.map(lambda i: 'pre' if i == 'pre' else str(i)[2:4])
print(m4.groupby('cfg')[['acc_q', 'acc_fp', 'cos_mode', 'cos_t_comb', 'rel_w', 'code_changed_pct']].mean().round(4).to_string())
w4 = pd.read_csv(os.path.join(R, 'stage4/results_s4_own2bit_whitebox.csv')); w4['cfg'] = w4.substitute.map(lambda s: 'pre' if 'pre' in s else s[11:13])
print('  교대 모드 정상 정확도(공격 시 측정):', (w4.groupby('cfg').clean_acc.mean() * 100).round(2).to_dict())

if OUT:
    os.makedirs(OUT, exist_ok=True)
    cr = cells.reset_index(); cr['pre_qaa'] = [PRE.get((b, a)) for b, a in zip(cr.bit, cr.attack)]
    cr.to_csv(os.path.join(OUT, 'summary_cells.csv'), index=False)
    S.to_csv(os.path.join(OUT, 'summary_cases.csv'), index=False)
    short.round(2).reset_index().to_csv(os.path.join(OUT, 'summary_shortfall.csv'), index=False)
    G.to_csv(os.path.join(OUT, 'summary_generalization_2bit.csv'), index=False)
    pd.DataFrame(tests).to_csv(os.path.join(OUT, 'summary_tests.csv'), index=False)
    print('\nsaved to', OUT)
