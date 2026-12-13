"""Rebuild per-crop EoMT top-1 label maps (the format fuse.py reads) from the raw/2 `classes` PNGs
that k2_segment writes, using the stored backmap (raw/2 pixel -> label view k, EoMT px x,y).
raw_classes() set classes[r,c] = top5_id[0, floor(y/4), floor(x/4)] of view index[r,c]; this scatters
it back. Cells that no raw/2 pixel points at stay 255 (= dropped by the join, like a person pixel).
usage: recover_eomt_top1.py SEMANTICS_DIR OUT_DIR [--check NPZ_LABEL_DIR N]"""
import sys,os,glob,json,numpy as np
from PIL import Image
sem,out=sys.argv[1:3]; check=sys.argv[4] if len(sys.argv)>3 and sys.argv[3]=='--check' else None; ncheck=int(sys.argv[5]) if check else 0
SH={'camera_0':(219,128),'camera_1':(219,128),'camera_2':(128,179)}
NV={'camera_0':3,'camera_1':3,'camera_2':1}
stats=dict(files=0,cells=0,cells_hit=0,agree=0,compared=0)
for cam in ('camera_0','camera_1','camera_2'):
    bm=np.load(f'{sem}/backmap/{cam}.npz'); idx=bm['index']; X=bm['x']; Y=bm['y']; h,w=SH[cam]
    plan=[]
    for k in range(NV[cam]):
        r,c=np.nonzero(idx==k); i=np.clip(np.floor(Y[r,c]/4).astype(np.int64),0,h-1); j=np.clip(np.floor(X[r,c]/4).astype(np.int64),0,w-1)
        plan.append((r,c,i*w+j))
    files=sorted(glob.glob(f'{sem}/classes/{cam}/*.png'))
    if check: files=files[::max(1,len(files)//max(1,ncheck//3))][:max(1,ncheck//3)]
    os.makedirs(f'{out}/{cam}',exist_ok=True)
    for f in files:
        C=np.asarray(Image.open(f)); maps={}
        for k,(r,c,cell) in enumerate(plan):
            L=np.full(h*w,255,np.uint8); L[cell]=C[r,c]          # all raw px of a cell carry the same id, order does not matter
            L=L.reshape(h,w); maps[f'top5_id_{k}']=L[None]
            stats['cells']+=L.size; stats['cells_hit']+=int((L!=255).sum())
            if check:
                ref=np.load(f'{check}/{cam}/'+os.path.basename(f)[:-4]+'.npz')[f'top5_id_{k}'][0]
                m=L!=255; stats['compared']+=int(m.sum()); stats['agree']+=int((L[m]==ref[m]).sum())
        if not check: np.savez_compressed(f'{out}/{cam}/'+os.path.basename(f)[:-4]+'.npz',**maps)
        stats['files']+=1
stats['hit_share']=stats['cells_hit']/max(1,stats['cells'])
if check: stats['agreement_with_npz']=stats['agree']/max(1,stats['compared'])
print(json.dumps(stats)); json.dump(stats,open(out+'/recover_stats%s.json'%('_check' if check else ''),'w'),indent=1)
