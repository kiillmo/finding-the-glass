"""figs/emr_scaling.png: EMR join + write time against workers (mean of r1, r2), from emr4/results_clusterB/wall_s_table.json."""
import os
import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.ticker import NullFormatter
B=json.load(open(os.path.expanduser('~/dsan6000-final')+'/emr4/results_clusterB/wall_s_table.json'))
L={'apt':147.2,'a3':97.4,'a8':208.4,'b7':183.2}  # laptop, 10 cores (RESULTS.md sections 1 and 7)
W=[2,4,8]; C={'apt':'#2a6f97','a3':'#e07a1f','a8':'#3a8f5b','b7':'#9b4dca'}
fig,ax=plt.subplots(figsize=(6.4,4.2))
for s in ['a8','b7','apt','a3']:
    m=[(B[f'{s}_w{w}_r1']+B[f'{s}_w{w}_r2'])/2 for w in W]
    ax.plot(W,m,'o-',color=C[s],lw=2); ax.plot(W,[m[0]*2/w for w in W],':',color=C[s],lw=1)
    ax.axhline(L[s],color=C[s],lw=.8,ls='--',alpha=.6); ax.text(8.25,m[-1],f'{s} {m[-1]:.0f} s',color=C[s],va='center',fontsize=9)
ax.set_xscale('log',base=2); ax.set_yscale('log'); ax.set_xticks(W,['2','4','8']); ax.set_xlim(1.8,10.5)
ax.yaxis.set_minor_formatter(NullFormatter()); ax.set_yticks([40,50,70,100,150,200,300],['40','50','70','100','150','200','300'])
ax.set_xlabel('EMR core workers (m5.2xlarge)'); ax.set_ylabel('join + write, wall seconds (log)')
ax.set_title('Label join on EMR: mean of 2 runs per point\ndotted = perfect scaling from 2 workers; dashed = laptop, 10 cores',fontsize=9)
for sp in ('top','right'): ax.spines[sp].set_visible(False)
ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(os.path.expanduser('~/dsan6000-final')+'/finish/figs/emr_scaling.png',dpi=300)
