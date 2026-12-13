"""Top view of a labeled scan: most common label per 2 cm cell below 0.7 m above... (ceiling removed). usage: topdown.py SCAN OUT.png [title]"""
import os
import sys,json,numpy as np,pyarrow.dataset as ds,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
scan,dst=sys.argv[1:3]; title=sys.argv[3] if len(sys.argv)>3 else scan; FIN=os.path.expanduser('~/dsan6000-final')+'/finish/'
I=json.load(open(FIN+f'out/index_{scan}_eomt.json')); t=ds.dataset(FIN+f'work/labeled_{scan}_eomt_mod1').to_table(columns=['x','y','z','label'])
X=np.stack([t[c].to_numpy() for c in 'xyz'],1); lab=t['label'].to_numpy(zero_copy_only=False)
order=['floor','wall','furniture','other','door','window','mirror','unseen']; col={'wall':'#8a8a8a','floor':'#e3e1dc','window':'#257de0','door':'#f47230','mirror':'#ec4647','furniture':'#00b894','other':'#f2a600','unseen':'#191919'}
m=(X[:,2]<I['ceiling']-0.25)&(lab!='ceiling'); C=.02; x0,y0=X[m,0].min(),X[m,1].min(); nx=int((X[m,0].max()-x0)/C)+1; ny=int((X[m,1].max()-y0)/C)+1
cell=((X[m,1]-y0)/C).astype(np.int64)*nx+((X[m,0]-x0)/C).astype(np.int64); L=lab[m]
Hh=np.stack([np.bincount(cell[L==n],minlength=nx*ny) for n in order]); Hh[0]=(Hh[0]>0)&(Hh[1:].sum(0)==0)
img=np.ones((nx*ny,3)); has=Hh.sum(0)>0; pal=np.array([matplotlib.colors.to_rgb(col[n]) for n in order]); img[has]=pal[Hh.argmax(0)[has]]
f,ax=plt.subplots(figsize=(12,10)); ax.imshow(img.reshape(ny,nx,3),origin='lower',extent=(x0,x0+nx*C,y0,y0+ny*C),interpolation='nearest')
if len(sys.argv)>4:
    for g in json.load(open(sys.argv[4]))['surfaces']:
        q=np.array(g['quad']); ax.plot(q[[0,1],0],q[[0,1],1],color='k',lw=3); ax.text(*q[:2,:2].mean(0),g['name'][:22],fontsize=7)
ax.legend(handles=[matplotlib.patches.Patch(color=col[n],label=n) for n in order],loc='upper left',bbox_to_anchor=(1.01,1),frameon=False)
ax.set_title(title,loc='left'); ax.grid(alpha=.3); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); f.savefig(dst,dpi=220,bbox_inches='tight')
