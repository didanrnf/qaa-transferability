import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
res, out = sys.argv[1], sys.argv[2]
res1 = sys.argv[3] if len(sys.argv) > 3 else res   # 1단계 CSV 폴더
d=pd.concat([pd.read_csv(f'{res1}/results_s1{x}.csv') for x in 'ABC']+[pd.read_csv(f'{res}/results_s2.csv')])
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
ax.axvline(66.39,color=GRAY,lw=1,ls=':'); ax.text(66.0,n+0.35,'pre-QAA, 2-bit only (66.39)',fontsize=7.5,color=SUB,ha='right')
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
