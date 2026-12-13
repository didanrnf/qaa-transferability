"""1단계 그림: fig_const_lr.png (고정 학습률), fig_schedules.png (학습률 조건 전체).
usage: python make_stage1_figs.py <results/stage1> <출력 폴더>
  2-bit QAA 전 모델의 기준선은 <results/stage1>/../presentation/p0_default_and_epochs.csv 에서 읽는다.
  results/fixed_norm/stage1 을 주면 타깃 정규화를 고친 재평가 값으로 그린다.
"""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
res, out = sys.argv[1], sys.argv[2]
__import__('os').makedirs(out, exist_ok=True)   # 출력 폴더가 없으면 만든다
def pre2(folder):
    """2-bit QAA 전 모델(저비트 모드만)의 PGD 전이 성공률: 발표 이전 결과 CSV에서 읽는다."""
    p=pd.read_csv(f'{folder}/p0_default_and_epochs.csv'); p=p[(p.substitute=='2bit_preQAA')&(p.attack=='pgd')]
    return p.drop_duplicates('target').asr_percent.mean()
PRE=pre2(f'{res}/../presentation')
d=pd.concat([pd.read_csv(f'{res}/results_s1{x}.csv') for x in 'ABC'])
w=pd.concat([pd.read_csv(f'{res}/results_s1{x}_whitebox.csv') for x in 'ABC'])
for x in (d,w):
    x['id']=x.substitute.str[-5:]; x['cfg']=x.id.str[2:4]; x['seed']=x.id.str[4]
asr=d.groupby(['cfg','seed']).asr_percent.mean()
acc=w.set_index(['cfg','seed']).clean_acc*100
def st(s,c): v=s.loc[c]; return v.mean(), v.std(ddof=1), len(v)
LR0=asr.loc['15'].mean()   # 학습률 0 (13151): QAA 전 가중치를 교대 모드로 공격
INK='#191919'; SUB='#666666'; GRID='#e6e6e6'; BLUE='#257de0'; ORANGE='#f47230'; GRAY='#8c8c8c'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':SUB,'axes.labelcolor':INK,
    'xtick.color':SUB,'ytick.color':SUB,'axes.spines.top':False,'axes.spines.right':False})
# ---------- Fig A: constant learning rate ----------
lrs=[('14',0.0004),('13',0.001),('02',0.004),('12',0.01),('01',0.04)]
fig,(a1,a2)=plt.subplots(1,2,figsize=(7.2,2.9))
for ax,s,yl,ref in [(a1,asr,'Transfer ASR (%)',True),(a2,acc,'Substitute clean acc. (%)',False)]:
    m=[st(s,c) for c,_ in lrs]; x=[l for _,l in lrs]
    ax.errorbar(x,[v[0] for v in m],yerr=[v[1] for v in m],color=BLUE,lw=2,marker='o',ms=6,capsize=3,label='constant LR (QAA, 1 epoch)')
    ax.set_xscale('log'); ax.set_xticks(x); ax.set_xticklabels(['0.0004','0.001','0.004','0.01','0.04\n(default)'])
    ax.set_xlabel('Learning rate (weights)'); ax.set_ylabel(yl); ax.grid(axis='y',color=GRID,lw=0.8); ax.set_axisbelow(True)
    cm,cs,_=st(s,'00')
    ax.axhline(cm,color=ORANGE,lw=1.5,ls='--'); ax.axhspan(cm-cs,cm+cs,color=ORANGE,alpha=0.12,lw=0)
    if ref: ax.text(0.00042,cm-cs-1.0,'cos_iter 0.04→0 (n=5)',color=INK,fontsize=8)
    else: ax.text(0.04,cm+cs+0.3,'cos_iter 0.04→0 (n=5)',color=INK,fontsize=8,ha='right')
    if ref:
        ax.axhline(PRE,color=GRAY,lw=1.2,ls=':'); ax.text(0.00042,PRE+0.35,'pre-QAA 2-bit (no fine-tuning)',color=SUB,fontsize=8)
        ax.set_ylim(PRE-2.4,82)
        ax.annotate(f'LR = 0, alternating mode: {LR0:.2f}',xy=(0.0004,PRE-2.4),xytext=(0.00042,PRE-1.7),color=SUB,fontsize=8)
        b=m[1]; ax.annotate(f'{b[0]:.2f}',xy=(0.001,b[0]),xytext=(0.00085,b[0]+1.3),color=INK,fontsize=8)
    else:
        ax.set_ylim(80,92)
a1.set_title('(a) Transfer attack success rate',fontsize=9,color=INK,loc='left')
a2.set_title('(b) Substitute clean accuracy',fontsize=9,color=INK,loc='left')
fig.tight_layout(); fig.savefig(f'{out}/fig_const_lr.png',dpi=300); plt.close(fig)
# ---------- Fig B: schedule comparison (dot plot) ----------
groups=[('Final learning rate',[('cos_iter, end 0','00'),('cos_iter, end 0.004','11'),('step: last 10% at 0.004','03'),('cos_iter, end 0.02','04'),('constant 0.04 (default)','01')]),
        ('Decay shape',[('cosine (end 0)','00'),('linear (end 0)','08'),('exponential (end 0.0004)','09'),('step at 50% (end 0.004)','10')]),
        ('Initial LR (cos_iter, end 0)',[('0.01 (x0.25)','07'),('0.02 (x0.5)','05'),('0.04 (x1)','00'),('0.08 (x2)','06')])]
rows=[]
for g,items in groups:
    rows.append((g,None))
    for lab,c in items: rows.append((lab,c))
fig,ax=plt.subplots(figsize=(6.4,4.8)); n_r=len(rows)
ys=[n_r-i for i in range(n_r)]
for (lab,c),yy in zip(rows,ys):
    if c is None: continue
    mu,sd,n=st(asr,c)
    col=ORANGE if c=='01' else BLUE
    ax.errorbar(mu,yy,xerr=sd,fmt='o',color=col,ms=6,capsize=3,lw=1.5)
    ax.text(80.3,yy,f'{mu:.2f}  (n={n})',fontsize=7.5,color=SUB,va='center',clip_on=False)
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows])
for t,(lab,c) in zip(ax.get_yticklabels(),rows):
    if c is None: t.set_fontweight('bold'); t.set_color(INK); t.set_fontsize(9)
    else: t.set_fontsize(8.5)
ax.tick_params(axis='y',length=0); ax.spines['left'].set_visible(False)
ax.set_xlim(68,80); ax.set_ylim(0.4,n_r+0.6)
ax.axvline(st(asr,'00')[0],color=GRAY,lw=1,ls=':')
ax.set_xlabel('Transfer ASR (%), mean ± SD, PGD, 5 targets'); ax.grid(axis='x',color=GRID,lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(rect=(0,0,0.9,1)); fig.savefig(f'{out}/fig_schedules.png',dpi=300); plt.close(fig)
print('ok')
