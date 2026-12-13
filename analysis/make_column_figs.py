"""논문(2단 편집)에 넣는 단 폭(약 79mm) 그림 4종.
usage: python make_column_figs.py <results 폴더> <출력 폴더>
  <results>/presentation, stage1 ~ stage7 의 CSV를 읽는다. results/fixed_norm 을 주면 타깃 정규화를 고친 재평가 값으로 그린다.
출력: fig_const_lr_col.png (그림 1), fig_alignment_col.png (그림 2),
      fig_bitwidth_col.png (그림 3), fig_lr_by_attack_col.png (그림 4)
그림 1~3의 수치는 make_stage1/2/3_figs.py와 같은 CSV·같은 계산이며, 배치만 세로로 쌓았다.
그림 3의 3-bit는 시드 1~5(3단계 + 6단계)를 쓴다. 그림 4는 summarize_stage4_7.py와 같은 집계를 쓴다.
"""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, out = sys.argv[1], sys.argv[2]
__import__('os').makedirs(out, exist_ok=True)   # 출력 폴더가 없으면 만든다
W = 3.1   # inch, 단 폭(약 79mm)
INK='#191919'; SUB='#666666'; GRID='#e6e6e6'; BLUE='#257de0'; ORANGE='#f47230'; GRAY='#8c8c8c'; GREEN='#2f9e5c'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.edgecolor':SUB,'axes.labelcolor':INK,
    'xtick.color':SUB,'ytick.color':SUB,'axes.spines.top':False,'axes.spines.right':False,
    'axes.titlesize':7.5,'xtick.labelsize':7,'ytick.labelsize':7,'axes.labelsize':7.5})

# ---------------- 그림 1: 고정 학습률 ----------------
d=pd.concat([pd.read_csv(f'{R}/stage1/results_s1{x}.csv') for x in 'ABC'])
w=pd.concat([pd.read_csv(f'{R}/stage1/results_s1{x}_whitebox.csv') for x in 'ABC'])
for x in (d,w):
    x['id']=x.substitute.str[-5:]; x['cfg']=x.id.str[2:4]; x['seed']=x.id.str[4]
asr=d.groupby(['cfg','seed']).asr_percent.mean()
acc=w.set_index(['cfg','seed']).clean_acc*100
def st(s,c): v=s.loc[c]; return v.mean(), v.std(ddof=1), len(v)
_p=pd.read_csv(f'{R}/presentation/p0_default_and_epochs.csv'); _p=_p[(_p.substitute=='2bit_preQAA')&(_p.attack=='pgd')]
PRE=_p.drop_duplicates('target').asr_percent.mean()   # 2-bit QAA 전 모델, 저비트 모드만
LR0=asr.loc['15'].mean()                             # 학습률 0 (13151): QAA 전 가중치를 교대 모드로 공격
lrs=[('14',0.0004),('13',0.001),('02',0.004),('12',0.01),('01',0.04)]
fig,(a1,a2)=plt.subplots(2,1,figsize=(W,4.3))
for ax,s,yl,top in [(a1,asr,'Transfer ASR (%)',True),(a2,acc,'Substitute clean acc. (%)',False)]:
    m=[st(s,c) for c,_ in lrs]; x=[l for _,l in lrs]
    ax.errorbar(x,[v[0] for v in m],yerr=[v[1] for v in m],color=BLUE,lw=1.6,marker='o',ms=4.5,capsize=2.5)
    ax.set_xscale('log'); ax.set_xticks(x); ax.set_xticklabels(['0.0004','0.001','0.004','0.01','0.04\n(default)'])
    ax.minorticks_off()
    ax.set_xlabel('Learning rate (weights)'); ax.set_ylabel(yl); ax.grid(axis='y',color=GRID,lw=0.7); ax.set_axisbelow(True)
    cm,cs,_=st(s,'00')
    ax.axhline(cm,color=ORANGE,lw=1.2,ls='--'); ax.axhspan(cm-cs,cm+cs,color=ORANGE,alpha=0.12,lw=0)
    if top:
        ax.text(0.00042,cm-cs-1.4,'cos_iter 0.04→0 (n=5)',color=INK,fontsize=6.5)
        ax.axhline(PRE,color=GRAY,lw=1.0,ls=':'); ax.text(0.00042,PRE+0.4,'pre-QAA 2-bit (no fine-tuning)',color=SUB,fontsize=6.5)
        ax.set_ylim(PRE-2.4,82)
        ax.text(0.00042,PRE-1.75,f'LR = 0, alternating mode: {LR0:.2f}',color=SUB,fontsize=6.5)
        b=m[1]; ax.annotate(f'{b[0]:.2f}',xy=(0.001,b[0]),xytext=(0.00085,b[0]+1.4),color=INK,fontsize=6.5)
    else:
        ax.text(0.04,cm+cs+0.3,'cos_iter 0.04→0 (n=5)',color=INK,fontsize=6.5,ha='right')
        ax.set_ylim(80,92)
a1.set_title('(a) Transfer attack success rate',color=INK,loc='left')
a2.set_title('(b) Substitute clean accuracy',color=INK,loc='left')
fig.tight_layout(h_pad=1.0); fig.savefig(f'{out}/fig_const_lr_col.png',dpi=300); plt.close(fig)

# ---------------- 그림 2: 기울기 정렬과 ASR ----------------
d2=pd.concat([d.drop(columns=['id','cfg','seed']),pd.read_csv(f'{R}/stage2/results_s2.csv')])
d2['id']=d2.substitute.str.replace('2bit_QAA_','')
asr2=d2.groupby('id').asr_percent.mean()
m=pd.read_csv(f'{R}/stage2/stage2_metrics.csv'); m=m[m.id!='targets_pairwise'].copy(); m['asr']=m.id.map(asr2)
def grp(i):
    if i in('pre','fp32','prebn'): return i
    return i[2:4]+('bn' if i.endswith('bn') and 'avg' not in i else 'avg' if 'avg' in i else '')
m['g']=m.id.map(grp)
q=m[~m.id.isin(['fp32','pre'])]
fig,(a1,a2)=plt.subplots(2,1,figsize=(W,4.6))
for ax,col,xl in [(a1,'cos_t_comb','Substitute–target gradient cosine'),(a2,'cos_mode','2-bit / 32-bit mode gradient cosine')]:
    for kind,mask,c,mk in [('constant LR, final weights',q.g.isin(['14','13','02','12','01','16']),BLUE,'o'),
                           ('decayed schedules',q.g.isin(['00','03','04']),GRAY,'s'),
                           ('BN recal. / averaged',q.g.str.contains('bn|avg'),GREEN,'^')]:
        s=q[mask]; ax.scatter(s[col],s.asr,s=16,color=c,marker=mk,label=kind,edgecolor='white',linewidth=0.5,zorder=3)
    r=np.corrcoef(q[col],q.asr)[0,1]
    ax.text(0.03,0.95,f'r = {r:+.2f} (n = {len(q)})',transform=ax.transAxes,fontsize=6.5,color=INK,va='top')
    ax.set_xlabel(xl); ax.set_ylabel('Transfer ASR (%)'); ax.grid(color=GRID,lw=0.7); ax.set_axisbelow(True)
a1.set_title('(a) Alignment with targets',loc='left',color=INK)
a2.set_title('(b) Agreement between precision modes',loc='left',color=INK)
h,l=a1.get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=2,frameon=False,fontsize=6.5)
fig.tight_layout(rect=(0,0.07,1,1),h_pad=1.0); fig.savefig(f'{out}/fig_alignment_col.png',dpi=300); plt.close(fig)

# ---------------- 그림 3: 비트폭 ----------------
a1s=d.groupby('substitute').asr_percent.mean()
def two(c): return np.array([a1s[f'2bit_QAA_13{c}{s}'] for s in range(1,6)])
S={2:{'pre':np.array([PRE]),'01':two('01'),'00':two('00'),'13':two('13'),'lr0':np.array([a1s['2bit_QAA_13151']])}}
for b in (3,4):
    fs=[f'{R}/stage3/results_s3_{b}bit.csv']+([f'{R}/stage6/results_s6_3bit_s45_pgd.csv'] if b==3 else [])
    a=pd.concat([pd.read_csv(f) for f in fs]).groupby('substitute').asr_percent.mean()
    S[b]={'pre':np.array([a[f'{b}bit_preQAA']])}
    seeds=(1,2,3,4,5) if b==3 else (1,2,3)   # 3-bit: 시드 5개(3단계 + 6단계), 4-bit: 시드 3개
    for c in ('01','00','13'): S[b][c]=np.array([a[f'{b}bit_QAA_13{c}{s}'] for s in seeds])
    S[b]['lr0']=np.array([pd.read_csv(f'{R}/stage3/results_s3_{b}bit_lr0.csv').asr_percent.mean()])
series=[('pre','no fine-tuning, single-mode attack',GRAY,'s',':'),
        ('lr0','no fine-tuning, alternating-mode attack','#b0b0b0','D','--'),('01','default: constant 0.04',ORANGE,'o','-'),
        ('00','cos_iter: 0.04 → 0',BLUE,'o','-'),('13','constant 0.001',GREEN,'^','-')]
fig,ax=plt.subplots(figsize=(W,3.9)); bits=[2,3,4]; off={'pre':-0.12,'lr0':-0.06,'01':0.0,'00':0.06,'13':0.12}
for k,lab,col,mk,ls in series:
    mu=[S[b][k].mean() for b in bits]; sd=[S[b][k].std(ddof=1) if len(S[b][k])>1 else 0 for b in bits]
    ax.errorbar([b+off[k] for b in bits],mu,yerr=sd,color=col,marker=mk,ms=4.5,lw=1.6 if ls=='-' else 1.0,ls=ls,capsize=2.5,label=lab)
ax.set_xticks(bits); ax.set_xticklabels(['2-bit','3-bit','4-bit']); ax.set_xlim(1.7,4.3); ax.set_ylim(45,82)
ax.set_xlabel('Substitute bitwidth (ResNet-56, APoT)'); ax.set_ylabel('Transfer ASR (%)')
ax.grid(axis='y',color=GRID,lw=0.7); ax.set_axisbelow(True)
fig.legend(*ax.get_legend_handles_labels(),frameon=False,fontsize=6.5,loc='lower center',ncol=1)
fig.tight_layout(rect=(0,0.22,1,1)); fig.savefig(f'{out}/fig_bitwidth_col.png',dpi=300); plt.close(fig)

# ---------------- 그림 4: 비트폭·공격별 고정 학습률 (cos_iter 대비 차이) ----------------
import glob as _glob
def _per_model(files, bit):
    x=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    x=x[x.substitute.str.startswith(f'{bit}bit_QAA_')].copy(); x['id']=x.substitute.str.split('_').str[-1]
    x=x[x.id.str.len()==5].drop_duplicates(['attack','id','target'])
    m_=x.groupby(['attack','id']).asr_percent.mean().reset_index(); m_['bit']=bit; m_['cfg']=m_.id.str[2:4]; return m_
def _g(*pats):
    o=[]
    for p_ in pats: o+=sorted(_glob.glob(f'{R}/{p_}'))
    return o
M4=pd.concat([
    _per_model(_g('stage1/results_s1?.csv','stage5/results_s5_mi_fgsm.csv','stage5/results_s5_ci_fgsm.csv',
                  'stage5/results_s5b_mi_fgsm.csv','stage5/results_s5b_ci_fgsm.csv',
                  'stage5/results_s5_fia.csv','stage7/results_s7_2bit_fia.csv'),2),
    _per_model(_g('stage3/results_s3_3bit.csv','stage5/results_s5c_3bit_pgd.csv','stage5/results_s5c_3bit_mi_fgsm.csv',
                  'stage5/results_s5c_3bit_ci_fgsm.csv','stage6/results_s6_3bit_s45_pgd.csv',
                  'stage6/results_s6_3bit_s45_mi_fgsm.csv','stage6/results_s6_3bit_s45_ci_fgsm.csv',
                  'stage7/results_s7_3bit_fia.csv'),3),
    _per_model(_g('stage3/results_s3_4bit.csv','stage6/results_s6_4bit_pgd.csv','stage6/results_s6_4bit_mi_fgsm.csv',
                  'stage6/results_s6_4bit_ci_fgsm.csv','stage7/results_s7_4bit_fia.csv'),4)],ignore_index=True)
LR4={'14':0.0004,'13':0.001,'02':0.004,'12':0.01,'01':0.04}
ref4=M4[M4.cfg=='00'].groupby(['bit','attack']).asr_percent.mean()
C4=M4[M4.cfg.isin(LR4)].copy(); C4['lr']=C4.cfg.map(LR4)
C4['delta']=C4.asr_percent-[ref4[(b_,a_)] for b_,a_ in zip(C4.bit,C4.attack)]
PURPLE='#7b3fa0'
atk4=[('pgd','PGD',INK,'o'),('mi_fgsm','MI-FGSM',PURPLE,'s'),('ci_fgsm','CI-FGSM',GRAY,'^'),('fia','FIA',GREEN,'D')]
fig,axs=plt.subplots(3,1,figsize=(W,5.6),sharex=True,sharey=True)
rng=np.random.default_rng(1)
for ax,b_,ttl in zip(axs,(2,3,4),('(a) 2-bit substitute','(b) 3-bit substitute','(c) 4-bit substitute')):
    ax.axhline(0,color=SUB,lw=0.9,ls='--',zorder=1)
    for a_,lab,col,mk in atk4:
        s_=C4[(C4.bit==b_)&(C4.attack==a_)]; g_=s_.groupby('lr').delta.mean()
        ax.scatter(s_.lr*np.exp(rng.uniform(-.07,.07,len(s_))),s_.delta,s=7,color=col,alpha=0.35,lw=0,zorder=2)
        ax.plot(g_.index,g_.values,marker=mk,ms=3.6 if mk=='D' else 4,color=col,lw=1.4,label=lab,zorder=3)
    ax.set_xscale('log'); ax.set_xticks(list(LR4.values())); ax.set_xticklabels(['0.0004','0.001','0.004','0.01','0.04\n(default)'])
    ax.minorticks_off(); ax.grid(axis='y',color=GRID,lw=0.7); ax.set_axisbelow(True)
    ax.set_ylabel('ASR − cos_iter ASR (%p)'); ax.set_title(ttl,loc='left',color=INK)
axs[0].text(0.046,0.5,'cos_iter',color=SUB,fontsize=6.5,va='bottom',ha='right')
axs[-1].set_xlabel('Constant learning rate (weights)')
h4,l4=axs[0].get_legend_handles_labels(); fig.legend(h4,l4,loc='lower center',ncol=4,frameon=False,fontsize=6.5,columnspacing=1.2,handlelength=1.8)
fig.tight_layout(rect=(0,0.035,1,1),h_pad=0.7); fig.savefig(f'{out}/fig_lr_by_attack_col.png',dpi=300); plt.close(fig)
print('ok')
