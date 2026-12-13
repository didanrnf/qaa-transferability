"""8·9단계 재평가 결과를 기존 결과 파일과 같은 형식으로 내보낸다.

usage: python export_fixed_norm.py <results 폴더> <출력 폴더>      (예: results results/fixed_norm)

results/presentation, stage1 ~ stage7 의 결과 CSV는 원 코드 evaluate.py 로 평가한 값이다
(타겟 입력 정규화 표준편차 0.2023, 0.1994, 0.2010). 이 스크립트는 같은 적대 이미지를 타겟 모델의
학습 시 정규화(0.2471, 0.2435, 0.2616)로 다시 평가한 8단계 결과(results/stage8)에서 값을 가져와,
파일 이름·행·열이 같은 CSV를 <출력 폴더>에 쓴다. 그림·요약 스크립트는 <출력 폴더>를 그대로 읽으면 된다.

  - (substitute, attack, target, asr_percent) 형식의 CSV: asr_percent 를 재평가 값(norm = fixed)으로 바꾼다.
    한 행이라도 재평가 결과에 없으면 오류로 멈춘다.
  - *_whitebox.csv (대체 모델 자신의 정확도·화이트박스 성공률): 타겟과 무관하므로 그대로 복사한다.
  - 내부 지표 CSV: 타겟 기울기를 수정된 정규화로 다시 계산한 stage8_metrics_* 에서 같은 id 의 행을 가져온다.
  - 그 밖의 파일(로그, 요약 등)은 내보내지 않는다.

<results 폴더>/stage9/results_s9_pgd_projected.csv 가 있으면 PGD 행은 9단계의 값으로 쓴다.
  원 코드가 적대 영상을 8비트로 저장할 때 소수점 아래를 버려 PGD 영상의 최대 픽셀 차이가 9/255가 되므로,
  9단계에서는 저장된 PGD 영상을 정상 영상 기준 ±8 (0~255 단위) 안으로 자른 뒤 같은 정규화로 다시 평가했다.
  다른 공격(MI-FGSM, CI-FGSM, FIA)의 저장 영상은 8 이하이므로 8단계의 값을 그대로 쓴다.
"""
import os
import shutil
import sys
import glob
import pandas as pd

R, OUT = sys.argv[1], sys.argv[2]
NORM = 'fixed'
re8 = pd.concat([pd.read_csv(os.path.join(R, 'stage8', f)) for f in
                 ('results_s8_reeval_default.csv', 'results_s8_reeval_holdout.csv')], ignore_index=True)
re8 = re8[re8.norm == NORM].set_index(['root', 'substitute', 'attack', 'target']).asr_percent
assert re8.index.is_unique
n_proj = 0
f9 = os.path.join(R, 'stage9', 'results_s9_pgd_projected.csv')
if os.path.isfile(f9):
    p9 = pd.read_csv(f9)
    assert set(p9.attack) == {'pgd'} and set(p9.norm) == {NORM} and (p9.linf_255 <= 8).all()
    p9 = p9.set_index(['root', 'substitute', 'attack', 'target']).asr_percent
    assert p9.index.is_unique
    pgd8 = re8[re8.index.get_level_values('attack') == 'pgd']
    assert set(pgd8.index) == set(p9.index), 'stage 9 must cover exactly the PGD sets of stage 8'
    re8 = re8.copy(); re8.loc[p9.index] = p9.values; n_proj = len(p9)

METRICS = {'stage2/stage2_metrics.csv': 'stage8_metrics_2bit.csv',
           'stage3/stage3_metrics_3bit.csv': 'stage8_metrics_3bit.csv',
           'stage3/stage3_metrics_4bit.csv': 'stage8_metrics_4bit.csv',
           'stage4/stage4_metrics_own2bit.csv': 'stage8_metrics_own2bit.csv'}

n_res = n_rows = n_copy = n_met = 0
for stage in ['presentation'] + ['stage%d' % i for i in range(1, 9)]:
    pattern = 'results_s8_bn16*.csv' if stage == 'stage8' else '*.csv'     # 8단계는 새로 공격한 1316xbn 만 (나머지는 재평가 원본)
    for f in sorted(glob.glob(os.path.join(R, stage, pattern))):
        rel = os.path.relpath(f, R).replace('\\', '/')
        dst = os.path.join(OUT, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        d = pd.read_csv(f, dtype={'id': str})
        if rel in METRICS:
            m = pd.read_csv(os.path.join(R, 'stage8', METRICS[rel]), dtype={'id': str}).set_index('id')
            missing = [i for i in d.id if i not in m.index]
            assert not missing, (rel, missing)
            m.loc[list(d.id)].reset_index().to_csv(dst, index=False)
            n_met += 1
        elif {'substitute', 'attack', 'target', 'asr_percent'} <= set(d.columns):
            root = 'own2bit' if 'own2bit' in os.path.basename(f) else 'main'
            key = list(zip([root] * len(d), d.substitute, d.attack, d.target))
            missing = [k for k in key if k not in re8.index]
            assert not missing, (rel, missing[:5])
            d['asr_percent'] = [re8[k] for k in key]
            d.to_csv(dst, index=False)
            n_res += 1; n_rows += len(d)
        elif rel.endswith('_whitebox.csv'):
            shutil.copyfile(f, dst)
            n_copy += 1
print('exported to {}: {} result files ({} rows), {} metric files, {} whitebox files copied'.format(OUT, n_res, n_rows, n_met, n_copy))
print('PGD values taken from stage 9 (images clipped to 8/255): {}'.format('yes, %d set-target values available' % n_proj if n_proj else 'no (results/stage9 not found)'))
