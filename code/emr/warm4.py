"""compile the numba kernel once per node (both memory layouts the join uses), as it already was on the laptop"""
import json,os,sys; F=sys.argv[1]; os.environ['NUMBA_CACHE_DIR']=F+'nbcache'; sys.path.insert(0,F)
import numpy as np, pandas as pd, pyarrow, kernel as K
f=json.load(open(F+'pkg/transforms.json'))['frames'][0]; M=json.load(open(F+'segment_manifest.json')); e=M['label_views']['camera_0'][0]['eomt']; m=np.array(f['transform_matrix'])
c=dict(camera_id=0,frame_id=f['frame_id'],crop=0,R=m[:3,:3].ravel().tolist(),t=m[:3,3].tolist(),fx=f['fl_x'],fy=f['fl_y'],cx=f['cx'],cy=f['cy'],w=f['w'],h=f['h'],dw=f['depth_width'],dh=f['depth_height'],depth=f['depth_file_path'],mask=f['mask_path'],label='camera_0/camera_0__%d.npz'%f['capture_time_us'],E=[e['fx'],e['fy'],e['cx'],e['cy'],.25,.25])
R,t,Kk=K.arrays(c); D,MK,ms,L,E=K.Maps(4).get(c,dict(pkg=F+'pkg/',source='eomt',lut=K.ade_lut(M['models']['eomt']['id2label']),labels=F+'labels/'))
P=m[:3,3]-m[:3,2]*np.linspace(.3,4.9,1000)[:,None]
for q in (np.ascontiguousarray(P),np.asfortranarray(P)): print(K.see(q,R,t,Kk,D,MK,ms,L,E,K.DROP,np.empty(1000,np.int64),np.empty(1000,np.uint8),np.zeros(4,np.int64)))
