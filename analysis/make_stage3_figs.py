import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
res1, res3, out = sys.argv[1], sys.argv[2], sys.argv[3]
INK='#191919'; SUB='#666666'; GRID='#e6e6e6'; BLUE='#257de0'; ORANGE='#f47230'; GRAY='#8c8c8c'; GREEN='#2f9e5c'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':SUB,'axes.labelcolor':INK,
    'xtick.color':SUB,'ytick.color':SUB,'axes.spines.top':False,'axes.spines.right':False})
d1=pd.concat([pd.read_csv(f'{res1}/results_s1{x}.csv') for x in 'ABC'])
a1=d1.groupby('substitute').asr_percent.mean()
def two(c): return np.array([a1[f'2bit_QAA_13{c}{s}'] for s in range(1,6)])
stats={2:{'pre':np.array([66.39]),'01':two('01'),'00':two('00'),'13':two('13')}}
for b in (3,4):
    a=pd.read_csv(f'{res3}/results_s3_{b}bit.csv').groupby('substitute').asr_percent.mean()
    stats[b]={'pre':np.array([a[f'{b}bit_preQAA']])}
    for c in ('01','00','13'): stats[b][c]=np.array([a[f'{b}bit_QAA_13{c}{s}'] for s in (1,2,3)])
lr0={2:np.array([a1['2bit_QAA_13151']])}
for b in (3,4):
    lr0[b]=np.array([pd.read_csv(f'{res3}/results_s3_{b}bit_lr0.csv').asr_percent.mean()])
for b in (2,3,4): stats[b]['lr0']=lr0[b]
series=[('pre','no fine-tuning, single-mode attack',GRAY,'s',':'),
        ('lr0','no fine-tuning, alternating-mode attack','#b0b0b0','D','--'),('01','default: constant 0.04',ORANGE,'o','-'),
        ('00','cos_iter: 0.04 → 0',BLUE,'o','-'),('13','constant 0.001',GREEN,'^','-')]
fig,ax=plt.subplots(figsize=(5.6,4.3)); bits=[2,3,4]; off={'pre':-0.12,'lr0':-0.06,'01':0.0,'00':0.06,'13':0.12}
for k,lab,col,mk,ls in series:
    mu=[stats[b][k].mean() for b in bits]; sd=[stats[b][k].std(ddof=1) if len(stats[b][k])>1 else 0 for b in bits]
    x=[b+off[k] for b in bits]
    ax.errorbar(x,mu,yerr=sd,color=col,marker=mk,ms=6,lw=2 if ls=='-' else 1.2,ls=ls,capsize=3,label=lab)
ax.set_xticks(bits); ax.set_xticklabels(['2-bit','3-bit','4-bit']); ax.set_xlim(1.7,4.3)
ax.set_xlabel('Substitute bitwidth (ResNet-56, APoT)'); ax.set_ylabel('Transfer ASR (%)')
ax.grid(axis='y',color=GRID,lw=0.8); ax.set_axisbelow(True)
fig.legend(*ax.get_legend_handles_labels(),frameon=False,fontsize=7.5,loc='lower center',ncol=2)
ax.set_ylim(45,82)
fig.tight_layout(rect=(0,0.17,1,1)); fig.savefig(f'{out}/fig_bitwidth.png',dpi=300); plt.close(fig)
print('ok')
