"""2단계 그림: fig_interventions.png (개입 실험), fig_alignment.png (기울기 정렬과 성공률).
usage: python make_stage2_figs.py <results/stage2> <출력 폴더> [<results/stage1>] [<results/stage8>]
  네 번째 인자를 주면 8단계의 대조군(공개 설정 재학습 모델의 BN만 재계산, 1316xbn)을 개입 그림에 더한다.
  2-bit QAA 전 모델의 기준선은 <results/stage1>/../presentation/p0_default_and_epochs.csv 에서 읽는다.
"""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
res, out = sys.argv[1], sys.argv[2]
__import__('os').makedirs(out, exist_ok=True)   # 출력 폴더가 없으면 만든다
res1 = sys.argv[3] if len(sys.argv) > 3 else res   # 1단계 CSV 폴더
res8 = sys.argv[4] if len(sys.argv) > 4 else None  # 8단계 CSV 폴더 (results_s8_bn16.csv: 재학습 모델의 BN만 재계산한 대조군)
def pre2(folder):
    """2-bit QAA 전 모델(저비트 모드만)의 PGD 전이 성공률: 발표 이전 결과 CSV에서 읽는다."""
    p=pd.read_csv(f'{folder}/p0_default_and_epochs.csv'); p=p[(p.substitute=='2bit_preQAA')&(p.attack=='pgd')]
    return p.drop_duplicates('target').asr_percent.mean()
PRE=pre2(f'{res1}/../presentation')
d=pd.concat([pd.read_csv(f'{res1}/results_s1{x}.csv') for x in 'ABC']+[pd.read_csv(f'{res}/results_s2.csv')]+([pd.read_csv(f'{res8}/results_s8_bn16.csv')] if res8 else []))
d['id']=d.substitute.str.replace('2bit_QAA_','')
asr=d.groupby('id').asr_percent.mean()
m=pd.read_csv(f'{res}/stage2_metrics.csv'); m=m[m.id!='targets_pairwise'].copy(); m['asr']=m.id.map(asr)
INK='#191919'; SUB='#666666'; GRID='#e6e6e6'; BLUE='#257de0'; ORANGE='#f47230'; GRAY='#8c8c8c'; GREEN='#2f9e5c'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':SUB,'axes.labelcolor':INK,
    'xtick.color':SUB,'ytick.color':SUB,'axes.spines.top':False,'axes.spines.right':False})
def ids(prefix, seeds, suf=''): return [f'13{prefix}{s}{suf}' for s in seeds]
# ---- Fig C: interventions ----
groups=[('No fine-tuning (pre-QAA 2-bit weights)',[('alternating-mode attack','single',['13151'],GRAY),
                                                   ('+ BN recalibration','single',['prebn'],GREEN)]),
        ('Default fine-tuning (LR 0.04 constant)',[('final weights (seeds 1-5)','',ids('01',range(1,6)),ORANGE),
                                                  ('+ BN recalibration','',ids('01',range(1,6),'bn'),GREEN),
                                                  ('retrained, final weights (seeds 1-3)','',ids('16',range(1,4)),ORANGE),
                                                  ]+([('retrained + BN recalibration','',ids('16',range(1,4),'bn'),GREEN)] if res8 else [])+[
                                                  ('average of last 195 updates','',ids('16',range(1,4),'avg'),BLUE),
                                                  ('average + BN recalibration','',ids('16',range(1,4),'avgbn'),BLUE)]),
        ('Small step size',[('cos_iter (0.04 → 0)','',ids('00',range(1,6)),BLUE),
                            ('constant 0.001','',ids('13',range(1,6)),BLUE),
                            ('constant 0.001 + BN recalibration','',ids('13',range(1,4),'bn'),GREEN)])]
rows=[]
for g,items in groups:
    rows.append((g,None))
    rows+= [(lab,(lst,col)) for lab,_,lst,col in items]
fig,ax=plt.subplots(figsize=(6.6,4.4)); n=len(rows); ys=[n-i for i in range(n)]
for (lab,v),yy in zip(rows,ys):
    if v is None: continue
    lst,col=v; vals=np.array([asr[i] for i in lst]); mu=vals.mean(); sd=vals.std(ddof=1) if len(vals)>1 else 0
    ax.errorbar(mu,yy,xerr=sd if sd>0 else None,fmt='o',color=col,ms=6,capsize=3,lw=1.5)
    ax.text(82.6,yy,f'{mu:.2f}  (n={len(vals)})',fontsize=7.5,color=SUB,va='center',clip_on=False)
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows])
for t,(lab,v) in zip(ax.get_yticklabels(),rows):
    if v is None: t.set_fontweight('bold'); t.set_color(INK)
    else: t.set_fontsize(8.5)
ax.tick_params(axis='y',length=0); ax.spines['left'].set_visible(False)
ax.axvline(PRE,color=GRAY,lw=1,ls=':'); ax.text(PRE-0.4,n+0.35,f'pre-QAA, 2-bit only ({PRE:.2f})',fontsize=7.5,color=SUB,ha='right')
ax.set_xlim(45,82); ax.set_ylim(0.3,n+0.6)
ax.set_xlabel('Transfer ASR (%), mean ± SD, PGD, 5 targets'); ax.grid(axis='x',color=GRID,lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(rect=(0,0,0.88,1)); fig.savefig(f'{out}/fig_interventions.png',dpi=300); plt.close(fig)
# ---- Fig D: gradient alignment vs ASR ----
def grp(i):
    if i in('pre','fp32','prebn'): return i
    return i[2:4]+('bn' if i.endswith('bn') and 'avg' not in i else 'avg' if 'avg' in i else '')
m['g']=m.id.map(grp)
fig,(a1,a2)=plt.subplots(1,2,figsize=(7.2,3.0))
lrmap={'14':0.0004,'13':0.001,'02':0.004,'12':0.01,'01':0.04,'16':0.04}
q=m[~m.id.isin(['fp32','pre'])]
for ax,col,xl in [(a1,'cos_t_comb','Substitute–target gradient cosine'),(a2,'cos_mode','2-bit / 32-bit mode gradient cosine')]:
    for kind,mask,c,mk in [('constant LR, final weights',q.g.isin(['14','13','02','12','01','16']),BLUE,'o'),
                           ('decayed schedules',q.g.isin(['00','03','04']),GRAY,'s'),
                           ('BN recal. / averaged',q.g.str.contains('bn|avg'),GREEN,'^')]:
        s=q[mask]; ax.scatter(s[col],s.asr,s=28,color=c,marker=mk,label=kind,edgecolor='white',linewidth=0.6,zorder=3)
    r=np.corrcoef(q[col],q.asr)[0,1]
    ax.text(0.03,0.95,f'r = {r:+.2f} (n = {len(q)})',transform=ax.transAxes,fontsize=8,color=INK,va='top')
    ax.set_xlabel(xl); ax.grid(color=GRID,lw=0.8); ax.set_axisbelow(True)
a1.set_ylabel('Transfer ASR (%)')
a1.set_title('(a) Alignment with targets',fontsize=9,loc='left',color=INK)
a2.set_title('(b) Agreement between precision modes',fontsize=9,loc='left',color=INK)
h,l=a1.get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=8)
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig(f'{out}/fig_alignment.png',dpi=300); plt.close(fig)
print('ok')
