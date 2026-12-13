"""Draw each ground-truth glass rectangle on one photo that sees it, for a by-eye check.
Photo rules: the rectangle is fully in frame, 0.8-4.5 m away, seen from the front; the operator mask has no body pixel
and the EoMT label map has no person pixel (so no photo with a person is used); never photo index 8756.
usage: gt_check.py SCAN   (reads glass/gt_<scan>.json, writes figs/gt/<scan>/<i>_<name>.jpg + gt_photos_<scan>.json)"""
import sys,json,os,re,numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,os.path.expanduser('~/dsan6000-final')+'/finish/join'); import kernel as K_
scan=sys.argv[1]; FIN=os.path.expanduser('~/dsan6000-final')+'/finish/'; SC=json.load(open(FIN+'join/scans.json'))[scan]
GT=json.load(open(FIN+f'glass/gt_{scan}.json')); fr=json.load(open(SC['pkg']+'transforms.json'))['frames']; M=json.load(open(SC['manifest'])); lut=K_.ade_lut(M['models']['eomt']['id2label'])
out=FIN+f'figs/gt/{scan}/'; os.makedirs(out,exist_ok=True); rec=[]
def proj(f,P):
    m=np.array(f['transform_matrix']); R=m[:3,:3]; t=m[:3,3]; a=P-t; z=-(a@R[:,2]); x=(a@R[:,0])/z; y=-(a@R[:,1])/z
    return np.stack([f['fl_x']*x+f['cx'],f['fl_y']*y+f['cy']],1),z,t,R
def person_free(f):
    mk=np.asarray(Image.open(SC['pkg']+f['mask_path']).convert('L'))
    if (mk==0).any(): return False
    cam='camera_%d'%f['camera_id']; crop=int(f['frame_id'].rsplit('_',1)[1])
    try:
        with np.load(SC['labels']+f'{cam}/{cam}__{f["capture_time_us"]}.npz') as z: L=z['top5_id_%d'%crop][0]
    except FileNotFoundError: return False
    return not (lut[L[L!=255]]==K_.DROP).any() if scan!='a8' else not (L==12).any()
for gi,g in enumerate(GT['surfaces']):
    q=np.array(g['quad'],float); c=q.mean(0); nrm=np.cross(q[1]-q[0],q[3]-q[0]); nrm/=np.linalg.norm(nrm)
    nrm_in=np.array(g.get('room_normal',g.get('normal',nrm)),float); nrm_in[2]=0; nrm_in/=np.linalg.norm(nrm_in)
    dense=np.concatenate([q[i]+(q[(i+1)%4]-q[i])*s[:,None] for i in range(4) for s in [np.linspace(0,1,20)]])
    best=[]
    for i,f in enumerate(fr):
        if i==8756 or '8756' in f['frame_id'] or f['camera_id']==2: continue
        uv,z,t,R=proj(f,np.vstack([q,c[None]]))
        if (z<0.8).any() or z[-1]>4.5: continue
        if (uv[:,0]<5).any() or (uv[:,1]<5).any() or (uv[:,0]>f['w']-5).any() or (uv[:,1]>f['h']-5).any(): continue
        if (t-c)@nrm_in<0.3: continue                              # camera on the room side of the surface
        v=(t-c)/np.linalg.norm(t-c); cosang=abs(v@nrm); area=abs(np.cross(uv[1]-uv[0],uv[3]-uv[0]))/(f['w']*f['h'])
        D=np.fromfile(SC['pkg']+f['depth_file_path'],'<f4').reshape(f['depth_height'],f['depth_width'])
        ok=0
        for w8 in (0.25,0.5,0.75):                                  # three points inside the rectangle must not be hidden by a nearer surface
            pt=q[0]+(q[1]-q[0])*w8+(q[3]-q[0])*0.5; uv1,z1,_,_=proj(f,pt[None]); uu,vv=int(uv1[0,0]*f['depth_width']/f['w']),int(uv1[0,1]*f['depth_height']/f['h'])
            if 0<=uu<f['depth_width'] and 0<=vv<f['depth_height'] and D[vv,uu]>z1[0]-0.10: ok+=1
        if ok<3: continue
        best.append((cosang*min(area,0.12),i))
    best.sort(reverse=True); pick=None
    if 'photo_index' in g and person_free(fr[g['photo_index']]) and g['photo_index']!=8756: pick=g['photo_index']
    for _,i in ([] if pick is not None else best[:300]):
        if person_free(fr[i]): pick=i; break
    r=dict(index=gi,name=g['name'],kind=g['kind'],candidates=len(best),photo_index=pick,frame_id=fr[pick]['frame_id'] if pick is not None else None)
    if pick is not None:
        f=fr[pick]; im=Image.open(SC.get('images',SC['pkg'])+f['file_path']).convert('RGB'); d=ImageDraw.Draw(im); uv,_,_,_=proj(f,dense)
        d.line([tuple(p) for p in uv]+[tuple(uv[0])],fill=(255,60,60),width=3); d.text((8,8),f"{gi} {g['kind']}: {g['name']}",fill=(255,255,0))
        im.save(out+'%02d_%s.jpg'%(gi,re.sub(r'[^a-z0-9]+','_',g['name'].lower())),quality=88)
    rec.append(r); print(r)
json.dump(rec,open(FIN+f'out/gt_photos_{scan}.json','w'),indent=1)
