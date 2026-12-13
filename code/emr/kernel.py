"""Per-camera work shared by the index stage and the fusion stage. One bounded cache per Python worker."""
import numpy as np, numba as nb
from collections import OrderedDict
from PIL import Image
LABELS=['wall','floor','ceiling','window','door','mirror','furniture','other']; DROP=255
MAXR=5.0   # metres: photos further away than this do not vote
def ade_lut(id2label):
    g={'wall':['wall'],'floor':['floor','rug'],'ceiling':['ceiling'],'window':['windowpane'],'door':['door','screen door'],'mirror':['mirror'],
       'furniture':['bed','cabinet','table','chair','sofa','shelf','armchair','seat','desk','wardrobe','chest of drawers','counter','bookcase','coffee table','countertop','stool','swivel chair','ottoman','refrigerator','sink','bathtub','toilet','stove','cushion','pillow','bench']}
    lut=np.full(256,LABELS.index('other'),np.uint8)
    for k,v in id2label.items():
        n=v.strip()
        if n=='person': lut[int(k)]=DROP
        for a,b in g.items():
            if n in b: lut[int(k)]=LABELS.index(a)
    return lut
@nb.njit(cache=True)
def see(P,R,t,K,D,MK,ms,L,E,drop,out_i,out_l,cnt):
    """z-depth test against the laser depth map, then the label under the point. cnt: examined,in frustum,depth ok,kept"""
    fx,fy,cx,cy,w,h=K; dh,dw=D.shape; lh,lw=L.shape; n=0
    for i in range(P.shape[0]):
        a=P[i,0]-t[0]; b=P[i,1]-t[1]; c=P[i,2]-t[2]
        z=-(R[0,2]*a+R[1,2]*b+R[2,2]*c); cnt[0]+=1
        if z<0.25 or z>MAXR: continue
        x=(R[0,0]*a+R[1,0]*b+R[2,0]*c)/z; y=-(R[0,1]*a+R[1,1]*b+R[2,1]*c)/z
        u=fx*x+cx; v=fy*y+cy
        if u<0 or v<0 or u>=w or v>=h: continue
        cnt[1]+=1
        d=D[int(v*dh/h),int(u*dw/w)]
        if d<=0 or abs(z-d)>max(0.05,0.03*d): continue
        cnt[2]+=1
        if MK[int(v*dh/h),int(u*dw/w)]==0: continue            # the operator's body covers this pixel
        lu=int((E[0]*x+E[2])*E[4]); lv=int((E[1]*y+E[3])*E[5])
        if lu<0 or lv<0 or lu>=lw or lv>=lh: continue
        l=L[lv,lu]
        if l==drop: continue                                # person / phone pixel
        cnt[3]+=1; out_i[n]=i; out_l[n]=l; n+=1
    return n
class Maps:
    """reads depth, operator mask and label map of one photo; keeps the latest `cap` photos"""
    def __init__(s,cap): s.cap=cap; s.d=OrderedDict(); s.loads=0
    def get(s,c,cfg):
        k=c['camera_id']
        if k in s.d: s.d.move_to_end(k); return s.d[k]
        D=np.fromfile(cfg['pkg']+c['depth'],'<f4').reshape(c['dh'],c['dw'])
        ms=c['w']/c['dw']
        M=np.asarray(Image.open(cfg['pkg']+c['mask']).convert('L').resize((c['dw'],c['dh']),Image.NEAREST))
        if cfg['source']=='eomt':
            with np.load(cfg['labels']+c['label']) as z: L=cfg['lut'][z['top5_id_%d'%c['crop']][0]]
            E=np.array(c['E'],np.float64)
        else:                                               # sam3: <frame_id>/<prompt>.png, later prompts win
            L=None
            for name,p in (('wall','wall'),('floor','floor'),('ceiling','ceiling'),('door','door'),('window','window'),('mirror','mirror'),(None,'person'),(None,'phone'),(None,'smartphone')):
                try: m=np.asarray(Image.open(cfg['labels']+c['frame_id']+'/'+p+'.png').convert('L').resize((c['dw'],c['dh']),Image.NEAREST))>127   # depth-map grid: full-size camera_2 masks are 13 MB each in the cache
                except FileNotFoundError: continue
                if L is None: L=np.full(m.shape,LABELS.index('other'),np.uint8)
                L[m]=DROP if name is None else LABELS.index(name)
            if L is None: L=np.full((1,1),DROP,np.uint8)
            E=np.array([c['fx'],c['fy'],c['cx'],c['cy'],L.shape[1]/c['w'],L.shape[0]/c['h']],np.float64)
        s.loads+=1; s.d[k]=r=(D,M,ms,L,E)
        if len(s.d)>s.cap: s.d.popitem(last=False)
        return r
def arrays(c): return np.array(c['R'],np.float64).reshape(3,3),np.array(c['t'],np.float64),(c['fx'],c['fy'],c['cx'],c['cy'],float(c['w']),float(c['h']))
