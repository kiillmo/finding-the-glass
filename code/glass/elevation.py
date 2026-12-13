"""Front view (elevation) of a wall: LiDAR points within +-slab of a vertical plane, coloured by their LAS RGB, 2.5 cm cells,
with optional rectangles drawn. usage: elevation.py SCAN 'cx,cy,cz' 'nx,ny,nz' OUT.png halfwidth slab ['u0,u1,z0,z1;...']"""
import os
import sys,json,numpy as np,pyarrow.dataset as ds,pyarrow.compute as pc,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
scan=sys.argv[1]; c=np.array(eval(sys.argv[2]),float); n=np.array(eval(sys.argv[3]),float); n[2]=0; n/=np.linalg.norm(n); dst=sys.argv[4]; hw=float(sys.argv[5]); sl=float(sys.argv[6])
boxes=[list(map(float,b.split(','))) for b in sys.argv[7].split(';')] if len(sys.argv)>7 and sys.argv[7] else []
FIN=os.path.expanduser('~/dsan6000-final')+'/finish/'; SC=json.load(open(FIN+'join/scans.json'))[scan]; I=json.load(open(FIN+f'out/index_{scan}_eomt.json'))
f=(pc.field('x')>c[0]-hw-.2)&(pc.field('x')<c[0]+hw+.2)&(pc.field('y')>c[1]-hw-.2)&(pc.field('y')<c[1]+hw+.2)
t=ds.dataset(SC['points']).to_table(columns=['point_id','x','y','z'],filter=f); X=np.stack([t[k].to_numpy() for k in 'xyz'],1).astype(float); pid=t['point_id'].to_numpy()
es=np.cross([0,0,1],n); es/=np.linalg.norm(es); P=X-c; s=P@n; u=P@es; z=X[:,2]
m=(np.abs(s)<sl)&(np.abs(u)<hw)&(z>I['floor']-.05)&(z<I['ceiling']+.05); ids=pid[m]
r=ds.dataset(FIN+f'work/rgb_{scan}.parquet').to_table(filter=pc.field('point_id').isin(ids)); o=np.argsort(r['point_id'].to_numpy()); rp=r['point_id'].to_numpy()[o]
j=np.searchsorted(rp,ids); rgb=np.stack([r[k].to_numpy()[o][j] for k in 'rgb'],1)/255.
R=.025; zlo=I['floor']-.05; nu=int(2*hw/R); nz=int((I['ceiling']+.05-zlo)/R)+1; iu=((u[m]+hw)/R).astype(int); iz=((z[m]-zlo)/R).astype(int)
acc=np.zeros((nz,nu,3)); cnt=np.zeros((nz,nu)); np.add.at(acc,(iz,iu),rgb); np.add.at(cnt,(iz,iu),1)
img=np.ones((nz,nu,3)); h=cnt>0; img[h]=acc[h]/cnt[h][:,None]; img=np.clip(img,0,1)
m2=(np.abs(s)<0.4)&(np.abs(u)<hw)&(z>I['floor']-.05)&(z<I['ceiling']+.05); ju=((u[m2]+hw)/R).astype(int); jz=((z[m2]-zlo)/R).astype(int)
Dm=np.full((nz,nu),np.nan); o2=np.argsort(-np.abs(s[m2])); Dm[jz[o2],ju[o2]]=s[m2][o2]
fig,(ax,bx)=plt.subplots(2,1,figsize=(9,9)); ax.imshow(img,origin='lower',extent=(-hw,hw,zlo,zlo+nz*R)); ax.grid(alpha=.3)
im=bx.imshow(Dm,origin='lower',extent=(-hw,hw,zlo,zlo+nz*R),cmap='coolwarm',vmin=-.4,vmax=.4); fig.colorbar(im,ax=bx,shrink=.6,label='nearest point offset from plane (m), + = room side'); bx.grid(alpha=.3)
for b in boxes:
    for a_ in (ax,bx): a_.plot([b[0],b[1],b[1],b[0],b[0]],[b[2],b[2],b[3],b[3],b[2]],'k' if a_ is bx else 'r')
ax.set_title(f'{scan} elevation, plane through {np.round(c,2).tolist()} n={np.round(n,2).tolist()} slab +-{sl} m (white = no LiDAR return)',fontsize=8); fig.savefig(dst,dpi=90,bbox_inches='tight')
