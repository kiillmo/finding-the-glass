"""Find a glass rectangle as a hole in the LiDAR surface: points within +-4 cm of a given plane, 5 cm raster in
(along-wall u, height z); the empty cells connected to the given centre form the hole; its box is the rectangle.
Writes a raster picture for a by-eye check. usage: hole_rect.py SCAN 'cx,cy,cz' 'nx,ny,nz' OUT.png [halfwidth_m] [thr]
prints JSON quad. Points only, no labels: the ground truth does not depend on EoMT."""
import os
import sys,json,numpy as np,pyarrow.dataset as ds,pyarrow.compute as pc,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage
scan=sys.argv[1]; c=np.array(eval(sys.argv[2]),float); n=np.array(eval(sys.argv[3]),float); n[2]=0; n/=np.linalg.norm(n); dst=sys.argv[4]
hw=float(sys.argv[5]) if len(sys.argv)>5 else 2.0; thr=float(sys.argv[6]) if len(sys.argv)>6 else 0.1
FIN=os.path.expanduser('~/dsan6000-final')+'/finish/'; SC=json.load(open(FIN+'join/scans.json'))[scan]; I=json.load(open(FIN+f'out/index_{scan}_eomt.json'))
d=ds.dataset(SC['points']); f=(pc.field('x')>c[0]-hw-.1)&(pc.field('x')<c[0]+hw+.1)&(pc.field('y')>c[1]-hw-.1)&(pc.field('y')<c[1]+hw+.1)
t=d.to_table(columns=['x','y','z'],filter=f); X=np.stack([t[k].to_numpy() for k in 'xyz'],1).astype(float)
es=np.cross([0,0,1],n); es/=np.linalg.norm(es); P=X-c; s=P@n; u=P@es; z=X[:,2]
m=(np.abs(s)<0.04)&(np.abs(u)<hw)&(z>I['floor']-.05)&(z<I['ceiling']+.05); R=.05
nu=int(2*hw/R); zlo=I['floor']-.05; nz=int((I['ceiling']+.05-zlo)/R)+1
H=np.zeros((nz,nu)); np.add.at(H,(((z[m]-zlo)/R).astype(int),((u[m]+hw)/R).astype(int)),1)
ref=np.median(H[H>0]); empty=H<thr*ref
lab,k=ndimage.label(empty); ci=(int((c[2]-zlo)/R),int(hw/R))
ys,xs=np.nonzero(lab>0); j=np.argmin((ys-ci[0])**2+(xs-ci[1])**2); L=lab[ys[j],xs[j]]; rr,cc=np.nonzero(lab==L)
u0,u1=cc.min()*R-hw,(cc.max()+1)*R-hw; z0,z1=zlo+rr.min()*R,zlo+(rr.max()+1)*R
q=[c+es*u0+np.array([0,0,z0-c[2]]),c+es*u1+np.array([0,0,z0-c[2]]),c+es*u1+np.array([0,0,z1-c[2]]),c+es*u0+np.array([0,0,z1-c[2]])]
fig,ax=plt.subplots(figsize=(7,4)); ax.imshow(np.log1p(H),origin='lower',extent=(-hw,hw,zlo,zlo+nz*R),cmap='gray_r'); ax.plot([u0,u1,u1,u0,u0],[z0,z0,z1,z1,z0],'r'); ax.plot(0,c[2],'b+')
ax.set_title(f'{scan} plane through {np.round(c,2).tolist()} n={np.round(n,2).tolist()}  box u[{u0:.2f},{u1:.2f}] z[{z0:.2f},{z1:.2f}]',fontsize=8); fig.savefig(dst,dpi=90,bbox_inches='tight')
print(json.dumps(dict(quad=[list(map(lambda v:round(float(v),3),p)) for p in q],u=[u0,u1],z=[z0,z1],size_m=[round(u1-u0,2),round(z1-z0,2)],empty_cells=int(len(rr)))))
