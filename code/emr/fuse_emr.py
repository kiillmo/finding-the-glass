"""PySpark label fusion. stage index: which photos see each 1 m voxel. stage fuse: vote per point, majority per point.
python fuse.py index|fuse --master N [--mod 16] [--out DIR] [--source eomt|sam3]"""
import argparse,json,math,os,time,urllib.request,sys,pickle
import numpy as np, pandas as pd
F=os.environ.get('DSAN_ROOT','/mnt/dsan/'); sys.path.insert(0,F)
ap=argparse.ArgumentParser(); ap.add_argument('stage'); ap.add_argument('--master',type=int,default=10); ap.add_argument('--mod',type=int,default=1)
ap.add_argument('--out',default=None); ap.add_argument('--source',default='eomt'); ap.add_argument('--labels',default=None); ap.add_argument('--group',type=int,default=200_000)
ap.add_argument('--target',type=int,default=30); ap.add_argument('--maxcams',type=int,default=120); ap.add_argument('--tag',default='run'); ap.add_argument('--points'); ap.add_argument('--rec'); ap.add_argument('--local',action='store_true'); a=ap.parse_args()
ENV=dict(PYTHONPATH=F,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1',NUMBA_CACHE_DIR=F+'nbcache',DSAN_ROOT=F); os.environ.update(ENV)
from pyspark.sql import SparkSession,functions as S
import kernel as K_
IDX=F+'index_%s.pkl'%a.source
PARTS=400 if a.mod==1 else max(64,400//a.mod*2)
b_=SparkSession.builder.appName('fusion-%s-%s-mod%d-w%d-%s'%(a.stage,a.source,a.mod,a.master,a.tag))
if a.local: b_=b_.master('local[10]').config('spark.driver.memory','12g').config('spark.driver.host','127.0.0.1').config('spark.driver.bindAddress','127.0.0.1')
for k,v in ENV.items(): b_=b_.config('spark.executorEnv.'+k,v)
sp=(b_.config('spark.sql.shuffle.partitions',PARTS).config('spark.sql.adaptive.coalescePartitions.enabled','false')
 .config('spark.sql.execution.arrow.maxRecordsPerBatch',200000).config('spark.ui.showConsoleProgress','false').getOrCreate())
sc=sp.sparkContext; sc.setLogLevel('ERROR')
def rest(p):
    return json.load(urllib.request.urlopen(sc.uiWebUrl+'/api/v1/applications/'+sc.applicationId+p))
def stages(since):
    time.sleep(2); r=[s for s in rest('/stages') if s['status']=='COMPLETE' and s['stageId']>=since]
    k=('stageId','name','numTasks','executorRunTime','shuffleWriteBytes','shuffleWriteRecords','shuffleReadBytes','inputBytes','inputRecords','memoryBytesSpilled','diskBytesSpilled','jvmGcTime')
    return [{x:s.get(x) for x in k} for s in r]
def cameras():
    T=json.load(open(F+'pkg/transforms.json'))['frames']; M=json.load(open(F+'segment_manifest.json')); out=[]
    for i,f in enumerate(T):
        m=np.array(f['transform_matrix']); cam='camera_%d'%f['camera_id']; crop=int(f['frame_id'].rsplit('_',1)[1]); e=M['label_views'][cam][crop]['eomt']
        lw=179 if f['camera_id']==2 else 128; lh=128 if f['camera_id']==2 else 219
        out.append(dict(camera_id=i,frame_id=f['frame_id'],rig=f['camera_id'],crop=crop,R=m[:3,:3].ravel().tolist(),t=m[:3,3].tolist(),fx=f['fl_x'],fy=f['fl_y'],cx=f['cx'],cy=f['cy'],w=f['w'],h=f['h'],dw=f['depth_width'],dh=f['depth_height'],
            depth=f['depth_file_path'],mask=f['mask_path'],label='%s/%s__%d.npz'%(cam,cam,f['capture_time_us']),E=[e['fx'],e['fy'],e['cx'],e['cy'],0.25,0.25]))
    return out,K_.ade_lut(M['models']['eomt']['id2label'])
CAMS,LUT=cameras()
cfg=dict(pkg=F+'pkg/',source=a.source,lut=LUT,labels=a.labels or F+'labels/')
CB=sc.broadcast(CAMS); CFG=sc.broadcast(cfg)
pts=sp.read.parquet(a.points)
if a.mod>1: pts=pts.where(S.pmod(S.xxhash64('point_id'),S.lit(a.mod))==0)
def boxed(d,b):
    c=S.lit(True)
    for n,(lo,hi) in zip('xyz',b): c=c&(S.col(n)>=lo)&(S.col(n)<hi)
    return d.where(c).withColumn('vkey',((S.floor('x')+100)*1000000+(S.floor('y')+100)*1000+S.floor('z')+100).cast('long'))
t0=time.time()
if a.stage=='index':
    cam=np.array([c['t'] for c in CAMS])
    # box in plan = where the cameras walked, grown until the point count levels off (adding 0.5 m gains under 0.5 %)
    ex=lambda p:S.sum(((S.col('x')>=float(cam[:,0].min()-p))&(S.col('x')<float(cam[:,0].max()+p))&(S.col('y')>=float(cam[:,1].min()-p))&(S.col('y')<float(cam[:,1].max()+p))).cast('long')).alias('p%d'%int(p*10))
    pads=[0,.5,1,1.5,2,2.5,3]; r=pts.agg(S.count('*').alias('n'),*[ex(p) for p in pads]).first().asDict(); n=r['n']; c=[r['p%d'%int(p*10)] for p in pads]
    pad=next(p for p,x,y in zip(pads,c,c[1:]) if (y-x)/n<0.005)
    bx=[(float(cam[:,i].min()-pad),float(cam[:,i].max()+pad)) for i in (0,1)]
    zc=float(np.median(cam[:,2])); hz=pts.where((S.col('x')>=bx[0][0])&(S.col('x')<bx[0][1])&(S.col('y')>=bx[1][0])&(S.col('y')<bx[1][1])&(S.abs('z')<4)).groupBy(S.floor(S.col('z')/0.05).alias('b')).count().toPandas()
    hz['z']=hz.b*.05; lo=hz[hz.z<zc-.5]; hi=hz[hz.z>zc+.3]; floor=float(lo.z[lo['count'].idxmax()]); ceil=float(hi.z[hi['count'].idxmax()])
    box=bx+[(floor-.3,ceil+.35)]
    b=boxed(pts,box); vc=b.groupBy('vkey').count().toPandas(); kept=int(vc['count'].sum())
    print('box',box,'pad',pad,'floor',floor,'ceiling',ceil,'plan counts',dict(zip(pads,c)),'total',n,'kept',kept,'voxels',len(vc),'largest',int(vc['count'].max()),flush=True)
    vc['f']=np.minimum(1,400/vc['count']); V=S.broadcast(sp.createDataFrame(vc[['vkey','f']]))
    smp=b.join(V,'vkey').where(S.rand(7)<S.col('f')).select('vkey','x','y','z').toPandas().sort_values('vkey',kind='stable')
    keys,st=np.unique(smp.vkey.to_numpy(),return_index=True); P=smp[['x','y','z']].to_numpy(np.float64); ends=np.append(st[1:],len(P))
    PB=sc.broadcast((keys,st,ends,P))
    def look(it):
        keys,st,ends,P=PB.value; mp=K_.Maps(4); oi=np.empty(len(P),np.int64); ol=np.empty(len(P),np.uint8)
        for df in it:
            o=[]
            for ci in df.id:
                cc=CB.value[int(ci)]; R,t,Kk=K_.arrays(cc); D,M,ms,L,E=mp.get(cc,CFG.value); cnt=np.zeros(4,np.int64)
                m=K_.see(P,R,t,Kk,D,M,ms,L,E,K_.DROP,oi,ol,cnt); hit=np.zeros(len(P),bool); hit[oi[:m]]=True
                for k,s,e in zip(keys,st,ends):
                    h=hit[s:e]
                    if h.any(): o.append((int(k),int(ci),np.packbits(h).tobytes()))
            yield pd.DataFrame(o,columns=['vkey','camera_id','bits'])
    L=sp.range(0,len(CAMS),1,a.master*8).mapInPandas(look,'vkey long,camera_id int,bits binary').toPandas()
    g={k:d for k,d in L.groupby('vkey')}; idx={}; need_unmet=0
    for k,s,e in zip(keys,st,ends):
        if k not in g: idx[int(k)]=[]; continue
        d=g[k]; ci=d.camera_id.to_numpy(); B=np.stack([np.unpackbits(np.frombuffer(x,np.uint8))[:e-s] for x in d.bits]).astype(np.int32)
        need=np.minimum(a.target,B.sum(0)); pick=[]
        while need.max()>0 and len(pick)<a.maxcams:             # greedy: the photo that helps most points still short of views
            j=int((B@(need>0)).argmax()); pick.append(int(ci[j])); need=need-B[j]; B[j]=0; need=np.maximum(need,0)
        need_unmet+=int((need>0).sum()); idx[int(k)]=sorted(pick)
    n_c=[len(v) for v in idx.values()]
    rec=dict(box=box,pad=pad,floor=floor,ceiling=ceil,total=n,kept=kept,voxels=len(vc),largest_voxel=int(vc['count'].max()),sample_points=len(P),voxel_camera_pairs_seen=len(L),cams_per_voxel_mean=float(np.mean(n_c)),cams_per_voxel_max=max(n_c),cameras_used=len({c for v in idx.values() for c in v}),samples_short_of_target=need_unmet,target=a.target,maxcams=a.maxcams,
        plan_counts=dict(zip(map(str,pads),c)),wall_s=time.time()-t0)
    pickle.dump(dict(rec=rec,idx=idx,counts=dict(zip(vc.vkey.tolist(),vc['count'].tolist()))),open(IDX,'wb')); json.dump(rec,open(F+'out/index_%s.json'%a.source,'w'),indent=1); print(json.dumps(rec,indent=1))
else:
    I=pickle.load(open(IDX,'rb')); box=I['rec']['box']; IB=sc.broadcast(I['idx'])
    salts=pd.DataFrame([(k,max(1,math.ceil(v/a.mod/a.group))) for k,v in I['counts'].items()],columns=['vkey','ns'])
    b=boxed(pts,box).join(S.broadcast(sp.createDataFrame(salts)),'vkey').withColumn('salt',S.pmod(S.xxhash64('point_id',S.lit(1)),S.col('ns')).cast('int'))
    ac={k:sc.accumulator(0) for k in ('points','examined','frustum','depth_ok','kept','map_loads','groups')}
    def vote(key,df):
        g=globals() if False else K_.__dict__
        mp=g.setdefault('_maps',K_.Maps(1200)); l0=mp.loads
        P=df[['x','y','z']].to_numpy(np.float64); ids=df.point_id.to_numpy(); oi=np.empty(len(P),np.int64); ol=np.empty(len(P),np.uint8); cnt=np.zeros(4,np.int64); A=[];B=[];C=[]
        for ci in IB.value.get(int(key[0]),[]):
            cc=CB.value[ci]; R,t,Kk=K_.arrays(cc); D,M,ms,L,E=mp.get(cc,CFG.value)
            m=K_.see(P,R,t,Kk,D,M,ms,L,E,K_.DROP,oi,ol,cnt)
            if m: A.append(ids[oi[:m]]); B.append(ol[:m].astype(np.int8)); C.append(np.full(m,ci,np.int16))
        for k,v in zip(('points','examined','frustum','depth_ok','kept','map_loads','groups'),(len(P),*cnt.tolist(),mp.loads-l0,1)): ac[k].add(int(v))
        if not A: return pd.DataFrame({'point_id':np.empty(0,np.int64),'label':np.empty(0,np.int8),'camera_id':np.empty(0,np.int16)})
        return pd.DataFrame({'point_id':np.concatenate(A),'label':np.concatenate(B),'camera_id':np.concatenate(C)})
    votes=b.select('vkey','salt','point_id','x','y','z').groupBy('vkey','salt').applyInPandas(vote,'point_id long,label byte,camera_id short')
    N=K_.LABELS; cols=['c_'+n for n in N]
    agg=votes.groupBy('point_id').agg(*[S.sum(S.when(S.col('label')==i,1).otherwise(0)).cast('int').alias(c) for i,c in enumerate(cols)])
    top=S.greatest(*cols); lab=S.lit(None).cast('string')
    for n,c in reversed(list(zip(N,cols))): lab=S.when(S.col(c)==S.col('top'),n).otherwise(lab)      # a tie goes to the label first in the list
    agg=agg.withColumn('views',sum(S.col(c) for c in cols)).withColumn('top',top).withColumn('label',lab).withColumn('agreement',(S.col('top')/S.col('views')).cast('float')).select('point_id','label','views','agreement')
    res=boxed(pts,box).select('point_id','x','y','z').join(agg,'point_id','left').fillna({'label':'unseen','views':0})
    out=a.out or F+'out/labeled_%s_mod%d'%(a.source,a.mod)
    t1=time.time(); res.write.mode('overwrite').parquet(out); wall=time.time()-t1
    st=stages(0); tot={k:sum(s[k] or 0 for s in st) for k in ('numTasks','executorRunTime','shuffleWriteBytes','shuffleWriteRecords','inputBytes','memoryBytesSpilled','diskBytesSpilled','jvmGcTime')}
    rec=dict(tag=a.tag,source=a.source,master=a.master,mod=a.mod,wall_s=wall,setup_s=t1-t0,partitions=PARTS,group=a.group,salted_voxels=int((salts.ns>1).sum()),groups_planned=int(salts.ns.sum()),counters={k:v.value for k,v in ac.items()},totals=tot,stages=st,out=out)
    rec.update(workers=a.master,app_id=sc.applicationId,spark=sp.version,conf={k:v for k,v in sc.getConf().getAll() if k.startswith(('spark.executor.','spark.sql.','spark.dynamic','spark.driver.memory'))})
    raw={}
    for p in ('/stages?details=false','/stages?withSummaries=true','/allexecutors','/jobs'):
        try: raw[p]=rest(p)
        except Exception as e: raw[p]=repr(e)
    rec['executors']=[{k:x.get(k) for k in ('id','hostPort','totalCores','totalTasks','totalDuration','totalGCTime','totalShuffleRead','totalShuffleWrite')} for x in raw['/allexecutors']] if isinstance(raw['/allexecutors'],list) else raw['/allexecutors']
    res2=sp.read.parquet(out).groupBy('label').count().toPandas(); rec['label_counts']=dict(zip(res2.label,map(int,res2['count'])))
    def put(name,obj):
        t=json.dumps(obj,indent=1,default=str)
        if a.rec.startswith('s3://'):
            import subprocess; subprocess.run(['aws','s3','cp','-',a.rec+name],input=t.encode(),check=True)
        else: open(a.rec+name,'w').write(t)
    n='%s_%s_mod%d_w%d'%(a.tag,a.source,a.mod,a.master); put(n+'.json',rec); put(n+'_rest.json',raw); print(json.dumps({k:v for k,v in rec.items() if k!='stages'},indent=1))
    for s in st: print(s)
sp.stop()
