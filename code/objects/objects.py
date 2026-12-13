"""Objects from labeled points, in Spark: same-label points -> 5 cm voxels -> 26-connected components per (scan,label)
-> one row per object with bounding box, gravity-aligned size (m) and, for flat classes, a least-squares plane (normal, RMS).
usage: objects.py --scans apt a3 a8 [--master 10] [--min_vox 10]"""
import argparse,json,os,sys,time,numpy as np,pandas as pd
ap=argparse.ArgumentParser(); ap.add_argument('--scans',nargs='+',required=True); ap.add_argument('--master',type=int,default=10); ap.add_argument('--min_vox',type=int,default=10); ap.add_argument('--vox',type=float,default=0.05); a=ap.parse_args()
H=os.path.expanduser('~/dsan6000-final')+'/'; FIN=os.path.expanduser('~/dsan6000-final')+'/finish/'
os.environ.update(JAVA_HOME=H+'env-spark/lib/jvm',PYSPARK_PYTHON=sys.executable,OBJC_DISABLE_INITIALIZE_FORK_SAFETY='YES',OMP_NUM_THREADS='1')
from pyspark.sql import SparkSession,functions as S
sp=(SparkSession.builder.master('local[%d]'%a.master).appName('objects').config('spark.driver.memory','12g').config('spark.sql.shuffle.partitions',200)
 .config('spark.local.dir',H+'spark-tmp').config('spark.eventLog.enabled','true').config('spark.eventLog.dir','file://'+FIN+'work/events')
 .config('spark.driver.host','127.0.0.1').config('spark.driver.bindAddress','127.0.0.1').config('spark.ui.showConsoleProgress','false').getOrCreate())
sp.sparkContext.setLogLevel('ERROR'); t0=time.time(); V=a.vox
FLAT={'wall','floor','ceiling','window','door','mirror'}
pts=None
for s in a.scans:
    d=sp.read.parquet(FIN+'work/labeled_%s_eomt_mod1'%s).where(S.col('label')!='unseen').select(S.lit(s).alias('scan'),'label','x','y','z')
    pts=d if pts is None else pts.unionByName(d)
pts=pts.withColumn('ix',S.floor(S.col('x')/V).cast('int')).withColumn('iy',S.floor(S.col('y')/V).cast('int')).withColumn('iz',S.floor(S.col('z')/V).cast('int'))
# voxel table with first and second moments (for exact least-squares planes later)
m=[S.count('*').alias('n')]+[S.sum(c).alias('s'+c) for c in 'xyz']+[S.sum(S.col(p)*S.col(q)).alias('s'+p+q) for p,q in ('xx','yy','zz','xy','xz','yz')]+[S.min(c).alias(c+'0') for c in 'xyz']+[S.max(c).alias(c+'1') for c in 'xyz']
vox=pts.groupBy('scan','label','ix','iy','iz').agg(*m).cache()
def cc(df):
    from scipy import ndimage
    I=df[['ix','iy','iz']].to_numpy(np.int64); lo=I.min(0); D=I-lo; sh=D.max(0)+1
    g=np.zeros(sh,np.bool_); g[D[:,0],D[:,1],D[:,2]]=True
    lab,n=ndimage.label(g,structure=np.ones((3,3,3),np.int8)); comp=lab[D[:,0],D[:,1],D[:,2]]
    return pd.DataFrame({'scan':df.scan.values,'label':df.label.values,'ix':df.ix.values,'iy':df.iy.values,'iz':df.iz.values,'comp':comp.astype(np.int32)})
comps=vox.select('scan','label','ix','iy','iz').groupBy('scan','label').applyInPandas(cc,'scan string,label string,ix int,iy int,iz int,comp int')
vc=vox.join(comps,['scan','label','ix','iy','iz'])
agg=[S.count('*').alias('voxels'),S.sum('n').alias('points')]+[S.sum(c).alias(c) for c in ('sx','sy','sz','sxx','syy','szz','sxy','sxz','syz')]+[S.min(c).alias(c) for c in ('x0','y0','z0')]+[S.max(c).alias(c) for c in ('x1','y1','z1')]+[S.collect_list(S.array('ix','iy')).alias('xy')]
obj=vc.groupBy('scan','label','comp').agg(*agg).where(S.col('voxels')>=a.min_vox)
def shape(df):
    out=[]
    for r in df.itertuples(index=False):
        n=r.points; mu=np.array([r.sx,r.sy,r.sz])/n
        C=np.array([[r.sxx,r.sxy,r.sxz],[r.sxy,r.syy,r.syz],[r.sxz,r.syz,r.szz]])/n-np.outer(mu,mu)
        w,E=np.linalg.eigh(C); nrm=E[:,0]*(1 if E[2,0]>=0 or abs(E[2,0])<1e-9 else -1)
        xy=(np.array(list(r.xy),np.float64)+.5)*V; c2=xy.mean(0); _,_,vt=np.linalg.svd(xy-c2,full_matrices=False); pr=(xy-c2)@vt.T
        ext=np.sort(pr.max(0)-pr.min(0)+V)[::-1]; flat=r.label in FLAT
        out.append(dict(scan=r.scan,label=r.label,comp=int(r.comp),points=int(n),voxels=int(r.voxels),cx=mu[0],cy=mu[1],cz=mu[2],
            xmin=r.x0,ymin=r.y0,zmin=r.z0,xmax=r.x1,ymax=r.y1,zmax=r.z1,length_m=float(ext[0]),width_m=float(ext[1] if len(ext)>1 else V),height_m=float(r.z1-r.z0),
            plane_nx=float(nrm[0]) if flat else None,plane_ny=float(nrm[1]) if flat else None,plane_nz=float(nrm[2]) if flat else None,
            plane_rms_m=float(np.sqrt(max(w[0],0))) if flat else None,plane_d=float(-nrm@mu) if flat else None))
    return pd.DataFrame(out)
sch=('scan string,label string,comp int,points long,voxels long,cx double,cy double,cz double,xmin float,ymin float,zmin float,xmax float,ymax float,zmax float,'
     'length_m double,width_m double,height_m double,plane_nx double,plane_ny double,plane_nz double,plane_rms_m double,plane_d double')
res=obj.groupBy('scan','label').applyInPandas(shape,sch).withColumn('object_id',S.concat_ws('-','scan','label','comp'))
out=FIN+'out/objects.parquet'; res.write.mode('overwrite').parquet(out)
tot=vox.groupBy('scan','label').agg(S.count('*').alias('voxels_all')).toPandas()
df=sp.read.parquet(out).toPandas(); allc=comps.groupBy('scan','label').agg(S.countDistinct('comp').alias('components_all')).toPandas()
summ=df.groupBy if False else df.groupby(['scan','label']).agg(objects=('object_id','count'),points=('points','sum'),median_rms_m=('plane_rms_m','median')).reset_index().merge(allc,on=['scan','label'])
rec=dict(wall_s=time.time()-t0,voxel_m=V,min_voxels=a.min_vox,objects=len(df),by_scan=df.groupby('scan').size().to_dict(),table=summ.to_dict('records'))
json.dump(rec,open(FIN+'out/objects_summary.json','w'),indent=1,default=float); print(json.dumps(rec,indent=1,default=float)); sp.stop()
