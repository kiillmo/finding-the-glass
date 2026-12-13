"""Per 5 cm voxel features for the glass model, in Spark. One Parquet per scan: finish/work/glassfeat_<scan>.
geometry: point count, height above floor, 15 cm neighbourhood PCA (planarity, linearity, scattering, normal, |nz|)
LiDAR: intensity mean/std; colour: luminance mean/std, chroma
behind: occupied voxels sampled 0.2-1.5 m along the normal on the side away from the nearest camera (and toward it)
photo vote: shares of EoMT labels (window, mirror, door, wall) in the voxel and its 15 cm neighbourhood, agreement, views
usage: features.py SCAN [--master 10]"""
import argparse,json,os,sys,time,numpy as np,pandas as pd
ap=argparse.ArgumentParser(); ap.add_argument('scan'); ap.add_argument('--master',type=int,default=10); a=ap.parse_args()
H=os.path.expanduser('~/dsan6000-final')+'/'; FIN=os.path.expanduser('~/dsan6000-final')+'/finish/'; V=0.05
os.environ.update(JAVA_HOME=H+'env-spark/lib/jvm',PYSPARK_PYTHON=sys.executable,OBJC_DISABLE_INITIALIZE_FORK_SAFETY='YES',OMP_NUM_THREADS='1')
from pyspark.sql import SparkSession,functions as S,Window
sp=(SparkSession.builder.master('local[%d]'%a.master).appName('glassfeat-'+a.scan).config('spark.driver.memory','12g').config('spark.sql.shuffle.partitions',200)
 .config('spark.local.dir',H+'spark-tmp').config('spark.eventLog.enabled','true').config('spark.eventLog.dir','file://'+FIN+'work/events')
 .config('spark.driver.host','127.0.0.1').config('spark.driver.bindAddress','127.0.0.1').config('spark.ui.showConsoleProgress','false').getOrCreate())
sp.sparkContext.setLogLevel('ERROR'); t0=time.time()
SC=json.load(open(FIN+'join/scans.json'))[a.scan]; IX=json.load(open(FIN+'out/index_%s_eomt.json'%a.scan)); floor=IX['floor']
cams=np.array([np.array(f['transform_matrix'])[:3,3] for f in json.load(open(SC['pkg']+'transforms.json'))['frames']])
lab=sp.read.parquet(FIN+'work/labeled_%s_eomt_mod1'%a.scan)
pts=sp.read.parquet(SC['points']).select('point_id','intensity'); rgb=sp.read.parquet(FIN+'work/rgb_%s.parquet'%a.scan)
p=(lab.join(pts,'point_id').join(rgb,'point_id')
   .withColumn('lum',(0.2126*S.col('r')+0.7152*S.col('g')+0.0722*S.col('b'))/255.0)
   .withColumn('chroma',(S.greatest('r','g','b')-S.least('r','g','b'))/255.0)
   .withColumn('ix',S.floor(S.col('x')/V).cast('int')).withColumn('iy',S.floor(S.col('y')/V).cast('int')).withColumn('iz',S.floor(S.col('z')/V).cast('int')))
isl=lambda n:S.avg((S.col('label')==n).cast('double'))
m=[S.count('*').alias('n')]+[S.sum(c).alias('s'+c) for c in 'xyz']+[S.sum(S.col(q[0])*S.col(q[1])).alias('s'+q) for q in ('xx','yy','zz','xy','xz','yz')]
m+=[S.avg('intensity').alias('int_mean'),S.stddev_pop('intensity').alias('int_std'),S.avg('lum').alias('lum_mean'),S.stddev_pop('lum').alias('lum_std'),S.avg('chroma').alias('chroma_mean'),
    isl('window').alias('v_window'),isl('mirror').alias('v_mirror'),isl('door').alias('v_door'),isl('wall').alias('v_wall'),isl('unseen').alias('v_unseen'),
    S.avg(S.when(S.col('views')>0,S.col('agreement'))).alias('agree_mean'),S.avg('views').alias('views_mean')]
vox=p.groupBy('ix','iy','iz').agg(*m).cache(); nv=vox.count()
# 15 cm neighbourhood: each voxel adds its moments to its 26 neighbours
off=sp.createDataFrame([(i,j,k) for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1)],'dx int,dy int,dz int')
mom=['n','sx','sy','sz','sxx','syy','szz','sxy','sxz','syz']
nb=(vox.select('ix','iy','iz',*mom,(S.col('v_window')*S.col('n')).alias('nw'),(S.col('v_mirror')*S.col('n')).alias('nm')).crossJoin(S.broadcast(off))
    .select((S.col('ix')+S.col('dx')).alias('ix'),(S.col('iy')+S.col('dy')).alias('iy'),(S.col('iz')+S.col('dz')).alias('iz'),*mom,'nw','nm')
    .groupBy('ix','iy','iz').agg(*[S.sum(c).alias('N'+c) for c in mom+['nw','nm']]))
f=vox.join(nb,['ix','iy','iz'])
def pca(it):
    from scipy.spatial import cKDTree
    T=cKDTree(cams)
    for d in it:
        n=d.Nn.to_numpy(float); mu=np.stack([d.Nsx,d.Nsy,d.Nsz],1)/n[:,None]
        C=np.stack([np.stack([d.Nsxx,d.Nsxy,d.Nsxz],1),np.stack([d.Nsxy,d.Nsyy,d.Nsyz],1),np.stack([d.Nsxz,d.Nsyz,d.Nszz],1)],1)/n[:,None,None]-mu[:,:,None]*mu[:,None,:]
        w,E=np.linalg.eigh(C); w=np.clip(w,1e-12,None); l1,l2,l3=w[:,2],w[:,1],w[:,0]; nrm=E[:,:,0]
        c=(np.stack([d.ix,d.iy,d.iz],1)+.5)*V; dist,j=T.query(c); tocam=cams[j]-c; s=np.sign((nrm*tocam).sum(1)); s[s==0]=1; nrm=nrm*s[:,None]   # normal points toward the nearest camera
        d=d.assign(planarity=(l2-l3)/l1,linearity=(l1-l2)/l1,scattering=l3/l1,nx=nrm[:,0],ny=nrm[:,1],nz=nrm[:,2],abs_nz=np.abs(nrm[:,2]),cam_dist=dist,height=c[:,2]-floor,
                   nb_points=n,nb_window=d.Nnw/n,nb_mirror=d.Nnm/n)
        yield d.drop(columns=['N'+c for c in mom+['nw','nm']])
cols=['ix','iy','iz','n','int_mean','int_std','lum_mean','lum_std','chroma_mean','v_window','v_mirror','v_door','v_wall','v_unseen','agree_mean','views_mean']
sch=','.join(c+(' int' if c in('ix','iy','iz') else ' long' if c=='n' else ' double') for c in cols)+',planarity double,linearity double,scattering double,nx double,ny double,nz double,abs_nz double,cam_dist double,height double,nb_points double,nb_window double,nb_mirror double'
g=f.select(*cols,*['N'+c for c in mom+['nw','nm']]).mapInPandas(pca,sch).cache()
# behind / in front: sample 8 points 0.2..1.5 m along -normal (behind) and +normal (front), look them up in the occupancy set
steps=[0.2,0.35,0.5,0.7,0.9,1.1,1.3,1.5]
occ=vox.where(S.col('n')>=2).select('ix','iy','iz').withColumn('o',S.lit(1))
smp=g.select('ix','iy','iz','nx','ny','nz').withColumn('k',S.explode(S.array(*[S.lit(s*sg) for s in steps for sg in (-1,1)])))
smp=smp.select('ix','iy','iz',S.signum('k').alias('side'),S.floor((S.col('ix')+.5)+S.col('nx')*S.col('k')/V).cast('int').alias('jx'),S.floor((S.col('iy')+.5)+S.col('ny')*S.col('k')/V).cast('int').alias('jy'),S.floor((S.col('iz')+.5)+S.col('nz')*S.col('k')/V).cast('int').alias('jz'))
hit=smp.join(occ.withColumnRenamed('ix','jx').withColumnRenamed('iy','jy').withColumnRenamed('iz','jz'),['jx','jy','jz'],'left').fillna({'o':0})
bf=hit.groupBy('ix','iy','iz').agg(S.sum(S.when(S.col('side')<0,S.col('o')).otherwise(0)).alias('behind_occ'),S.sum(S.when(S.col('side')>0,S.col('o')).otherwise(0)).alias('front_occ'))
out=g.join(bf,['ix','iy','iz']).withColumn('scan',S.lit(a.scan))
dst=FIN+'work/glassfeat_%s'%a.scan; out.write.mode('overwrite').parquet(dst)
rec=dict(scan=a.scan,voxels=nv,wall_s=time.time()-t0,floor=floor,cameras=len(cams)); json.dump(rec,open(FIN+'out/glassfeat_%s.json'%a.scan,'w'),indent=1); print(rec); sp.stop()
