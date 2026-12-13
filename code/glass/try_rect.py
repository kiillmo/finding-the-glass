"""Render one rectangle on a few unoccluded, person-free photos at different distances (by-eye check).
usage: try_rect.py SCAN 'cx,cy,cz' 'nx,ny,nz' u0 u1 z0 z1 OUT.jpg [N] [dmin] [dmax]"""
import os
import json,numpy as np,sys
from PIL import Image,ImageDraw
sys.path.insert(0,os.path.expanduser('~/dsan6000-final')+'/finish/glass'); sys.path.insert(0,os.path.expanduser('~/dsan6000-final')+'/finish/join'); from quad import quad; import kernel as K_
scan=sys.argv[1]; c0=eval(sys.argv[2]); n=np.array(eval(sys.argv[3]),float); u0,u1,z0,z1=map(float,sys.argv[4:8]); dst=sys.argv[8]; N=int(sys.argv[9]) if len(sys.argv)>9 else 4
dmin=float(sys.argv[10]) if len(sys.argv)>10 else 0.8; dmax=float(sys.argv[11]) if len(sys.argv)>11 else 4.0
FIN=os.path.expanduser('~/dsan6000-final')+'/finish/'; SC=json.load(open(FIN+'join/scans.json'))[scan]; fr=json.load(open(SC['pkg']+'transforms.json'))['frames']
M_=json.load(open(SC['manifest'])); lut=K_.ade_lut(M_['models']['eomt']['id2label'])
q=np.array(quad(c0,n,u0,u1,z0,z1)); c=q.mean(0); n[2]=0; n/=np.linalg.norm(n)
def proj(f,P):
    m=np.array(f['transform_matrix']); R=m[:3,:3]; t=m[:3,3]; a=P-t; z=-(a@R[:,2]); x=(a@R[:,0])/z; y=-(a@R[:,1])/z
    return np.stack([f['fl_x']*x+f['cx'],f['fl_y']*y+f['cy']],1),z,t
def person_free(f):
    if (np.asarray(Image.open(SC['pkg']+f['mask_path']).convert('L'))==0).any(): return False
    cam='camera_%d'%f['camera_id']; crop=int(f['frame_id'].rsplit('_',1)[1])
    try:
        with np.load(SC['labels']+f'{cam}/{cam}__{f["capture_time_us"]}.npz') as z: L=z['top5_id_%d'%crop][0]
    except FileNotFoundError: return False
    return not (L==12).any()
out=[]
for i,f in enumerate(fr):
    if f['camera_id']==2 or i==8756: continue
    uv,z,t=proj(f,np.vstack([q,c[None]]))
    if (z<0.5).any(): continue
    d=(t-c)@n
    if d<dmin or d>dmax: continue
    ok=0
    D=None
    for w8 in (0.25,0.5,0.75):
        pt=q[0]+(q[1]-q[0])*w8+(q[3]-q[0])*0.5; uv1,zz,_=proj(f,pt[None]); u,v=uv1[0]
        if not(0<u<f['w'] and 0<v<f['h']): continue
        if D is None: D=np.fromfile(SC['pkg']+f['depth_file_path'],'<f4').reshape(f['depth_height'],f['depth_width'])
        if D[int(v*f['depth_height']/f['h']),int(u*f['depth_width']/f['w'])]>zz[0]-0.1: ok+=1
    if ok<2: continue
    out.append((d,i))
out.sort(); picks=[]
for k in np.linspace(0,len(out)-1,min(len(out),40)).astype(int):
    if person_free(fr[out[k][1]]): picks.append(out[k][1])
picks=[picks[k] for k in np.linspace(0,len(picks)-1,min(N,len(picks))).astype(int)] if picks else []
ims=[]
for i in picks:
    f=fr[i]; im=Image.open(SC.get('images',SC['pkg'])+f['file_path']).convert('RGB'); dr=ImageDraw.Draw(im)
    dense=np.concatenate([q[k]+(q[(k+1)%4]-q[k])*s[:,None] for k in range(4) for s in [np.linspace(0,1,30)]]); uv,_,_=proj(f,dense)
    dr.line([tuple(p) for p in uv]+[tuple(uv[0])],fill=(255,0,0),width=3); dr.text((6,6),'photo %d'%i,fill=(255,255,0)); ims.append(im.resize((300,int(300*im.height/im.width))))
if ims:
    M=Image.new('RGB',(300*len(ims),max(i.height for i in ims)),'white'); [M.paste(im,(k*300,0)) for k,im in enumerate(ims)]; M.save(dst)
print(json.dumps(dict(candidates=len(out),photos=picks,quad=q.round(3).tolist())))
