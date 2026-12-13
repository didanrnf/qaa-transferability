"""8·9단계 집계: 타겟 입력 정규화를 고친 재평가(results/stage8)와 PGD 영상을 8/255 안으로 자른 재평가(results/stage9)를 정리한다.

usage: python summarize_stage8.py <results 폴더> [<출력 폴더>]      (예: results results/summary)

  [N1] 타깃 13종의 정상 정확도: 원 코드의 정규화(orig)와 타깃의 학습 시 정규화(fixed)
  [N2] 검산: orig 재평가 값과 기존 결과 CSV(원 코드 evaluate.py)의 차이
  [N3] fixed - orig: 적대 이미지 세트별 평균 성공률의 변화
  [N5] 9단계: 저장된 PGD 영상에서 8/255를 넘는 픽셀의 수와, ±8 안으로 자른 뒤의 성공률 변화 (results/stage9 가 있을 때)
  [N4] 12개 조합(비트폭 3 x 공격 4)을 정규화 2종 x 타깃 묶음 2종 x 지표 2종으로 다시 집계
       results/stage9 가 있으면 fixed 정규화의 PGD 값은 9단계(자른 영상)의 값을 쓴다. orig 정규화의 PGD 값은 저장된 영상 그대로이다.
       타깃 묶음: 기본 타깃 5종, 보류 타깃 8종
       지표: asr_percent(전체 영상 기준), asr_cond_percent(정상 영상을 맞힌 표본 기준)
출력: summary_s8_clean_acc.csv, summary_s8_norm_shift.csv, summary_s8_cases.csv, summary_s8_cells.csv, summary_s9_projection.csv
통계 규칙은 summarize_stage4_7.py 와 같다. Holm 보정은 묶음마다 'cos_iter 대 공개 설정' 12개 비교에 적용한다.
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
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
S8 = os.path.join(R, 'stage8')
D = pd.read_csv(os.path.join(S8, 'results_s8_reeval_default.csv'))
H = pd.read_csv(os.path.join(S8, 'results_s8_reeval_holdout.csv'))
CH = [('14', '0.0004'), ('13', '0.001'), ('02', '0.004'), ('12', '0.01'), ('01', '0.04'), ('00', 'cos_iter')]
ATK = ['pgd', 'mi_fgsm', 'ci_fgsm', 'fia']

# ------------------------------------------------------------------ N1
print('=' * 20, '[N1] 타깃 정상 정확도 (%)')
C = pd.concat([pd.read_csv(os.path.join(S8, f)).assign(group=g) for f, g in
               [('results_s8_clean_default.csv', 'default'), ('results_s8_clean_holdout.csv', 'holdout')]])
C1 = C.pivot_table(index=['group', 'target'], columns='norm', values='clean_acc_percent')[['orig', 'fixed']]
C1['diff'] = (C1.fixed - C1.orig).round(2)
print(C1.to_string())
for g_ in ('default', 'holdout'):
    x = C1.loc[g_]
    print('  %s: orig %.2f ~ %.2f | fixed %.2f ~ %.2f | fixed - orig %.2f ~ %.2f' % (g_, x.orig.min(), x.orig.max(), x.fixed.min(), x.fixed.max(), x['diff'].min(), x['diff'].max()))

# ------------------------------------------------------------------ N2
print('\n' + '=' * 20, '[N2] 검산: orig 재평가 - 기존 결과 CSV')
old = []
for f in sorted(glob.glob(os.path.join(R, '*', '*.csv'))):
    stage = os.path.basename(os.path.dirname(f))
    if stage not in ['presentation'] + ['stage%d' % k for k in range(1, 8)]:      # 원 코드로 평가한 결과만 (8·9단계는 재평가 자체)
        continue
    d = pd.read_csv(f)
    if {'substitute', 'attack', 'target', 'asr_percent'} <= set(d.columns):
        d['root'] = 'own2bit' if 'own2bit' in os.path.basename(f) else 'main'; old.append(d)
old = pd.concat(old, ignore_index=True)
new = pd.concat([D, H])
new = new[new.norm == 'orig'][['root', 'substitute', 'attack', 'target', 'asr_percent']].rename(columns={'asr_percent': 're'})
m = old.merge(new, on=['root', 'substitute', 'attack', 'target'], how='left')
dd = m.re - m.asr_percent
print('  기존 행 %d개 중 재평가와 짝지어진 행 %d개' % (len(m), m.re.notna().sum()))
print('  차이(%%p): 평균 %+.4f, 최대 절댓값 %.2f, 0.02 이하인 행 %.1f%%' % (dd.mean(), dd.abs().max(), 100 * (dd.abs() <= 0.0201).mean()))
sub_mean = m.groupby(['root', 'substitute', 'attack'])[['asr_percent', 're']].mean()
print('  대체 모델별 타깃 평균의 차이: 최대 절댓값 %.3f' % (sub_mean.re - sub_mean.asr_percent).abs().max())

# ------------------------------------------------------------------ N3
print('\n' + '=' * 20, '[N3] fixed - orig: 세트(대체 모델 x 공격)별 기본 타깃 5종 평균 성공률')
T = D.pivot_table(index=['root', 'substitute', 'attack'], columns='norm', values='asr_percent')
Tc = D.pivot_table(index=['root', 'substitute', 'attack'], columns='norm', values='asr_cond_percent')
sh = (T.fixed - T.orig)
print('  세트 %d개: 평균 %+.2f, 표준편차 %.2f, 범위 %+.2f ~ %+.2f' % (len(sh), sh.mean(), sh.std(), sh.min(), sh.max()))
by = sh.groupby('attack').agg(['count', 'mean', 'min', 'max']).round(2); print(by.to_string())
print('  선형 관계: orig 과 fixed 의 세트별 평균 성공률 상관 r = %.4f' % np.corrcoef(T.orig, T.fixed)[0, 1])
print('  linf_255 값 분포 (세트 수):', D.drop_duplicates(['root', 'folder', 'attack']).linf_255.value_counts().to_dict())
print('  조건부 성공률 - 전체 기준 성공률 (fixed): 평균 %+.2f, 범위 %+.2f ~ %+.2f' % ((Tc.fixed - T.fixed).mean(), (Tc.fixed - T.fixed).min(), (Tc.fixed - T.fixed).max()))

# ------------------------------------------------------------------ N5
DEF = ['resnet18', 'resnet50', 'vgg19_bn', 'densenet121', 'mobilenet_v2']
f9 = os.path.join(R, 'stage9', 'results_s9_pgd_projected.csv')
P9 = None
if os.path.isfile(f9):
    print('\n' + '=' * 20, '[N5] 9단계: PGD 영상을 정상 영상 기준 ±8 (0~255 단위) 안으로 자른 뒤 재평가 (fixed 정규화)')
    P9 = pd.read_csv(f9)
    s9 = P9.drop_duplicates(['root', 'folder'])
    print('  PGD 세트 %d개 (타깃 %d종): 저장된 영상의 최대 차이 %s -> 자른 뒤 %s' % (len(s9), P9.target.nunique(), sorted(s9.linf_saved_255.unique()), sorted(s9.linf_255.unique())))
    print('  한도를 넘는 픽셀이 있는 영상 수 (세트당 10,000장 중): 최소 %d, 평균 %.0f, 최대 %d' % (s9.n_img_over.min(), s9.n_img_over.mean(), s9.n_img_over.max()))
    npx = 10000 * 32 * 32 * 3
    print('  한도를 넘는 픽셀의 비율 (세트당 %d개 중): 최소 %.3f%%, 평균 %.3f%%, 최대 %.3f%%' % (npx, 100 * s9.n_px_over.min() / npx, 100 * s9.n_px_over.mean() / npx, 100 * s9.n_px_over.max() / npx))
    k9 = ['root', 'folder', 'attack', 'target']
    raw = pd.concat([D, H]); raw = raw[(raw.norm == 'fixed') & (raw.attack == 'pgd')]
    m9 = P9.merge(raw, on=k9, suffixes=('_proj', '_raw'), how='outer', indicator=True)
    assert (m9._merge == 'both').all(), '9단계와 8단계의 PGD 세트가 다르다'
    m9['group'] = np.where(m9.target.isin(DEF), 'default5', 'holdout8')
    m9['d'] = m9.asr_percent_proj - m9.asr_percent_raw; m9['dc'] = m9.asr_cond_percent_proj - m9.asr_cond_percent_raw
    print('  행(세트 x 타깃) 단위 변화: 평균 %+.3f, 범위 %+.2f ~ %+.2f' % (m9.d.mean(), m9.d.min(), m9.d.max()))
    proj_rows = []
    for g_ in ('default5', 'holdout8'):
        gg = m9[m9.group == g_].groupby(['root', 'folder', 'substitute_proj'])[['asr_percent_raw', 'asr_percent_proj', 'd', 'asr_cond_percent_raw', 'asr_cond_percent_proj', 'dc']].mean()
        print('  %s: 세트 평균 성공률의 변화 평균 %+.3f, 표준편차 %.3f, 범위 %+.3f ~ %+.3f | 조건부 성공률 변화 평균 %+.3f | 자르기 전후 세트 평균의 상관 r = %.5f' % (
            g_, gg.d.mean(), gg.d.std(), gg.d.min(), gg.d.max(), gg.dc.mean(), np.corrcoef(gg.asr_percent_raw, gg.asr_percent_proj)[0, 1]))
        proj_rows.append(gg.reset_index().assign(targets=g_))
    c9 = pd.read_csv(os.path.join(R, 'stage9', 'results_s9_clean.csv')).merge(C[C.norm == 'fixed'], on='target', suffixes=('_s9', '_s8'))
    dif = c9[c9.n_clean_correct_s9 != c9.n_clean_correct_s8]
    print('  타깃 정상 정확도(fixed): 8단계 실행과 맞힌 영상 수가 다른 타깃 %d종 %s' % (len(dif), ['%s %d -> %d' % (r.target, r.n_clean_correct_s8, r.n_clean_correct_s9) for r in dif.itertuples()]))
    s9x = s9[['root', 'folder', 'substitute', 'linf_saved_255', 'linf_255', 'n_img_over', 'n_px_over']].rename(columns={'substitute': 'substitute_proj'})
    PROJ = pd.concat(proj_rows).merge(s9x, on=['root', 'folder', 'substitute_proj']).rename(columns={'substitute_proj': 'substitute', 'd': 'shift', 'dc': 'shift_cond'})
    # N4 에서 쓸 값: fixed 정규화의 PGD 행을 자른 영상의 값으로 바꾼다
    def use_projected(X):
        X = X.copy(); idx = X.set_index(['root', 'folder', 'attack', 'target', 'norm']).index
        p = P9.set_index(['root', 'folder', 'attack', 'target', 'norm'])
        hit = idx.isin(p.index)
        for col in ('asr_percent', 'asr_cond_percent', 'n_fooled', 'n_clean_correct', 'linf_255'):
            X.loc[hit, col] = p.loc[idx[hit], col].values
        return X, int(hit.sum())
    D, n_d = use_projected(D); H, n_h = use_projected(H)
    assert n_d + n_h == len(P9)
    print('  [N4]의 fixed 정규화 PGD 값을 9단계 값으로 바꿨다: 기본 타깃 %d행, 보류 타깃 %d행' % (n_d, n_h))
    Tp = D.pivot_table(index=['root', 'substitute', 'attack'], columns='norm', values='asr_percent')
    Tcp = D.pivot_table(index=['root', 'substitute', 'attack'], columns='norm', values='asr_cond_percent')
    print('  조건부 성공률 - 전체 기준 성공률 (fixed, PGD는 자른 영상, 세트 %d개): 평균 %+.2f, 범위 %+.2f ~ %+.2f' % (len(Tp), (Tcp.fixed - Tp.fixed).mean(), (Tcp.fixed - Tp.fixed).min(), (Tcp.fixed - Tp.fixed).max()))

# ------------------------------------------------------------------ N4
def cells(X, norm, col):
    x = X[(X.root == 'main') & (X.norm == norm)]
    s = x.groupby(['substitute', 'attack'])[col].mean().reset_index()
    s['id'] = s.substitute.str.extract(r'^(\d)bit_QAA_(13\d{3})$')[1]
    pre = s[s.substitute.str.endswith('preQAA')].copy(); pre['bit'] = pre.substitute.str[0].astype(int)
    s = s.dropna(subset=['id']).copy()
    s['bit'] = s.substitute.str[0].astype(int); s['cfg'] = s.id.str[2:4]; s['seed'] = s.id.str[4].astype(int)
    return s, pre.set_index(['bit', 'attack'])[col]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def cases(X, norm, col):
    s, pre = cells(X, norm, col)
    rows, cellrows = [], []
    for b in (2, 3, 4):
        for a in ATK:
            ser = {n: s[(s.bit == b) & (s.attack == a) & (s.cfg == c)].set_index('seed')[col].sort_index() for c, n in CH}
            mean = {n: v.mean() for n, v in ser.items()}
            for n, v in ser.items():
                cellrows.append(dict(bit=b, attack=a, choice=n, mean=round(v.mean(), 2), sd=round(v.std(ddof=1), 2), n=len(v), pre_qaa=round(pre.get((b, a), np.nan), 2)))
            best = max([n for _, n in CH[:5]], key=lambda n: mean[n]); top = max(mean.values())
            i = ser['cos_iter'].index.intersection(ser['0.04'].index); d1 = ser['cos_iter'][i] - ser['0.04'][i]
            j = ser['cos_iter'].index.intersection(ser[best].index); d2 = ser['cos_iter'][j] - ser[best][j]
            rows.append(dict(bit=b, attack=a, pre_qaa=round(pre.get((b, a), np.nan), 2),
                             released='%.2f ± %.2f (n=%d)' % (ser['0.04'].mean(), ser['0.04'].std(ddof=1), len(ser['0.04'])),
                             best_const=best, best_const_asr='%.2f ± %.2f (n=%d)' % (ser[best].mean(), ser[best].std(ddof=1), len(ser[best])),
                             cos_iter='%.2f ± %.2f (n=%d)' % (ser['cos_iter'].mean(), ser['cos_iter'].std(ddof=1), len(ser['cos_iter'])),
                             d_cos_rel=round(d1.mean(), 2), p_cos_rel=stats.ttest_rel(ser['cos_iter'][i], ser['0.04'][i]).pvalue, n_cos_rel=len(i), wins_cos_rel=int((d1 > 0).sum()),
                             d_cos_best=round(d2.mean(), 2), p_cos_best=stats.ttest_rel(ser['cos_iter'][j], ser[best][j]).pvalue, n_cos_best=len(j), wins_cos_best=int((d2 > 0).sum()),
                             shortfall_cos=round(top - mean['cos_iter'], 2), shortfall_released=round(top - mean['0.04'], 2),
                             **{'shortfall_' + n: round(top - mean[n], 2) for _, n in CH[:4]}))
    S = pd.DataFrame(rows); S['p_cos_rel_holm'] = holm(S.p_cos_rel)
    return S, pd.DataFrame(cellrows)


allS, allC = [], []
ref = None
for tname, X in [('default5', D), ('holdout8', H)]:
    for norm in ('fixed', 'orig'):
        for col in ('asr_percent', 'asr_cond_percent'):
            S, Cc = cases(X, norm, col)
            S.insert(0, 'metric', col); S.insert(0, 'norm', norm); S.insert(0, 'targets', tname)
            Cc.insert(0, 'metric', col); Cc.insert(0, 'norm', norm); Cc.insert(0, 'targets', tname)
            allS.append(S); allC.append(Cc)
            if ref is None:
                ref = S
            sfc = S.shortfall_cos
            line = '%-8s %-5s %-16s | cos>rel %2d/12, p<0.05 %d, Holm %d | best const: %s | cos_iter shortfall max %.2f mean %.2f, first in %d | same best const as (default5, fixed, asr): %d/12' % (
                tname, norm, col, int((S.d_cos_rel > 0).sum()), int((S.p_cos_rel < 0.05).sum()), int((S.p_cos_rel_holm < 0.05).sum()),
                ' '.join(S.best_const), sfc.max(), sfc.mean(), int((sfc < 1e-9).sum()), int((S.best_const.values == ref.best_const.values).sum()))
            if tname == 'default5' and norm == 'fixed' and col == 'asr_percent':
                print('\n' + '=' * 20, '[N4] 12개 조합 집계 (행 순서: 2/3/4-bit x PGD, MI-FGSM, CI-FGSM, FIA)')
            print(line)
for tname in ('default5', 'holdout8'):
    S = [x for x in allS if x.targets.iloc[0] == tname and x.norm.iloc[0] == 'fixed' and x.metric.iloc[0] == 'asr_percent'][0]
    print('\n--- %s, fixed, asr_percent' % tname)
    print(S[['bit', 'attack', 'pre_qaa', 'released', 'best_const', 'best_const_asr', 'cos_iter', 'd_cos_rel', 'p_cos_rel', 'wins_cos_rel', 'n_cos_rel', 'p_cos_rel_holm', 'd_cos_best', 'p_cos_best', 'shortfall_cos']].round(4).to_string())
    mx = {c: S['shortfall_' + c].max() for c in ['0.0004', '0.001', '0.004', '0.01', 'released', 'cos']}
    print('  최고 평균과의 차이 최댓값:', mx, '| cos_iter 평균 %.2f' % S.shortfall_cos.mean())

if OUT:
    os.makedirs(OUT, exist_ok=True)
    C1.reset_index().to_csv(os.path.join(OUT, 'summary_s8_clean_acc.csv'), index=False)
    T.assign(shift=sh).reset_index().to_csv(os.path.join(OUT, 'summary_s8_norm_shift.csv'), index=False)
    pd.concat(allS).to_csv(os.path.join(OUT, 'summary_s8_cases.csv'), index=False)
    pd.concat(allC).to_csv(os.path.join(OUT, 'summary_s8_cells.csv'), index=False)
    if P9 is not None:
        PROJ[['targets', 'root', 'folder', 'substitute', 'linf_saved_255', 'linf_255', 'n_img_over', 'n_px_over', 'asr_percent_raw', 'asr_percent_proj', 'shift',
              'asr_cond_percent_raw', 'asr_cond_percent_proj', 'shift_cond']].round(4).to_csv(os.path.join(OUT, 'summary_s9_projection.csv'), index=False)
    print('\nsaved to', OUT)
