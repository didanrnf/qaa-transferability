"""논문(2단 편집)에 넣는 단 폭(약 79mm) 그림 3종.
usage: python make_column_figs.py <results 폴더> <출력 폴더>
  <results>/stage1, <results>/stage2, <results>/stage3 의 CSV를 읽는다.
출력: fig_const_lr_col.png, fig_alignment_col.png, fig_bitwidth_col.png
수치는 make_stage1/2/3_figs.py와 같은 CSV·같은 계산이며, 배치만 세로로 쌓았다.
"""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, out = sys.argv[1], sys.argv[2]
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
        ax.axhline(66.39,color=GRAY,lw=1.0,ls=':'); ax.text(0.00042,66.39+0.4,'pre-QAA 2-bit (no fine-tuning)',color=SUB,fontsize=6.5)
        ax.set_ylim(64,82)
        ax.text(0.00042,64.6,'LR = 0, alternating mode: 49.79',color=SUB,fontsize=6.5)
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
S={2:{'pre':np.array([66.39]),'01':two('01'),'00':two('00'),'13':two('13'),'lr0':np.array([a1s['2bit_QAA_13151']])}}
for b in (3,4):
    a=pd.read_csv(f'{R}/stage3/results_s3_{b}bit.csv').groupby('substitute').asr_percent.mean()
    S[b]={'pre':np.array([a[f'{b}bit_preQAA']])}
    for c in ('01','00','13'): S[b][c]=np.array([a[f'{b}bit_QAA_13{c}{s}'] for s in (1,2,3)])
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
print('ok')
