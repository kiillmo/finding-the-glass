"""Fit the dominant vertical plane near a plan point: LiDAR points (any label) within R of (x,y), z in [floor+0.3, ceiling-0.3],
RANSAC on the 2D line. usage: wall_fit.py SCAN x y [R]  -> centre, normal (pointing to the camera side), extent along the wall"""
import os
import sys,json,numpy as np,pyarrow.dataset as ds,pyarrow.compute as pc
scan=sys.argv[1]; x0,y0=float(sys.argv[2]),float(sys.argv[3]); R=float(sys.argv[4]) if len(sys.argv)>4 else 0.8
FIN=os.path.expanduser('~/dsan6000-final')+'/finish/'; SC=json.load(open(FIN+'join/scans.json'))[scan]; I=json.load(open(FIN+f'out/index_{scan}_eomt.json'))
t=ds.dataset(SC['points']).to_table(columns=['x','y','z'],filter=(pc.field('x')>x0-R)&(pc.field('x')<x0+R)&(pc.field('y')>y0-R)&(pc.field('y')<y0+R)&(pc.field('z')>I['floor']+0.3)&(pc.field('z')<I['ceiling']-0.3))
P=np.stack([t['x'].to_numpy(),t['y'].to_numpy()],1); P=P[np.hypot(P[:,0]-x0,P[:,1]-y0)<R]
rng=np.random.default_rng(0); best=None
for _ in range(400):
    a,b=P[rng.choice(len(P),2,replace=False)]; d=b-a; L=np.linalg.norm(d)
    if L<0.1: continue
    n=np.array([-d[1],d[0]])/L; r=np.abs((P-a)@n); k=(r<0.02).sum()
    if best is None or k>best[0]: best=(k,a,n)
k,a,n=best; inl=P[np.abs((P-a)@n)<0.02]; c=inl.mean(0); u,s,vt=np.linalg.svd(inl-c); dirv=vt[0]; n=np.array([-dirv[1],dirv[0]])
T=json.load(open(SC['pkg']+'transforms.json'))['frames']; C=np.array([np.array(f['transform_matrix'])[:2,3] for f in T]); near=C[np.hypot(C[:,0]-c[0],C[:,1]-c[1])<4]
if len(near) and np.median((near-c)@n)<0: n=-n
ext=(inl-c)@dirv
print(json.dumps(dict(points=int(len(P)),inliers=int(k),c=[round(float(c[0]),3),round(float(c[1]),3)],n=[round(float(n[0]),4),round(float(n[1]),4)],u_range=[round(float(ext.min()),2),round(float(ext.max()),2)],floor=I['floor'],ceiling=I['ceiling'],cams_near=int(len(near)))))
