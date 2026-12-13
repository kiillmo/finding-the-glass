"""Glass per 5 cm voxel: ground-truth labels from the checked rectangles, then Spark MLlib GBTClassifier with
leave-one-scan-out (train on the other scans, test on the held-out one). Compared against the photo vote alone
(voxel is glass when most of its points carry the EoMT label window or mirror). Runs logged to MLflow (local file store).
usage: train_glass.py --scans apt a3 a8 [--master 10]"""
import argparse,json,os,sys,time,numpy as np,pandas as pd
ap=argparse.ArgumentParser(); ap.add_argument('--scans',nargs='+',required=True); ap.add_argument('--master',type=int,default=10); ap.add_argument('--iters',type=int,default=60); ap.add_argument('--depth',type=int,default=5); a=ap.parse_args()
H=os.path.expanduser('~/dsan6000-final')+'/'; FIN=os.path.expanduser('~/dsan6000-final')+'/finish/'; V=0.05
os.environ.update(JAVA_HOME=H+'env-spark/lib/jvm',PYSPARK_PYTHON=sys.executable,OBJC_DISABLE_INITIALIZE_FORK_SAFETY='YES',OMP_NUM_THREADS='1',MLFLOW_DISABLE_AGENT_HINT='1')
import mlflow
from pyspark.sql import SparkSession,functions as S
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
sp=(SparkSession.builder.master('local[%d]'%a.master).appName('glass-gbt').config('spark.driver.memory','12g').config('spark.sql.shuffle.partitions',64)
 .config('spark.local.dir',H+'spark-tmp').config('spark.eventLog.enabled','true').config('spark.eventLog.dir','file://'+FIN+'work/events')
 .config('spark.driver.host','127.0.0.1').config('spark.driver.bindAddress','127.0.0.1').config('spark.ui.showConsoleProgress','false').getOrCreate())
sp.sparkContext.setLogLevel('ERROR')
def gt_labels(scan):
    """pandas: ix,iy,iz -> glass (0/1), kind, surface, ignore (bool), from glass/gt_<scan>.json"""
    G=json.load(open(FIN+f'glass/gt_{scan}.json')); d=pd.read_parquet(FIN+f'work/glassfeat_{scan}',columns=['ix','iy','iz'])
    C=(d[['ix','iy','iz']].to_numpy(float)+.5)*V; glass=np.zeros(len(d),np.int8); surf=np.full(len(d),-1,np.int16); ign=np.zeros(len(d),bool)
    for k,g in enumerate(G['surfaces']):
        q=np.array(g['quad'],float); e1=q[1]-q[0]; e2=q[3]-q[0]; w=np.linalg.norm(e1); h=np.linalg.norm(e2); e1/=w; e2/=h; n=np.cross(e1,e2); n/=np.linalg.norm(n)
        P=C-q[0]; s=P@n; u=P@e1; v=P@e2; m=(np.abs(s)<=g.get('slab_m',0.06))&(u>=0)&(u<=w)&(v>=0)&(v<=h); glass[m]=1; surf[m]=k
    for z in G.get('ignore',[]): ign|=np.linalg.norm(C-np.array(z['center']),axis=1)<=z['radius_m']
    d['glass']=glass; d['surface']=surf; d['ignore']=ign; return d
FEAT_GEOM=['n','int_mean','int_std','lum_mean','lum_std','chroma_mean','planarity','linearity','scattering','abs_nz','cam_dist','height','nb_points','behind_occ','front_occ']
FEAT_VOTE=['v_window','v_mirror','v_door','v_wall','v_unseen','agree_mean','views_mean','nb_window','nb_mirror']
data=None; gtstats={}
for s in a.scans:
    lab=gt_labels(s); gtstats[s]=dict(voxels=len(lab),glass_voxels=int(lab.glass.sum()),ignored_voxels=int(lab.ignore.sum()),surfaces=int(lab.surface.max()+1),
        glass_voxels_per_surface=lab[lab.glass==1].groupby('surface').size().to_dict())
    f=sp.read.parquet(FIN+f'work/glassfeat_{s}').join(sp.createDataFrame(lab),['ix','iy','iz']).where(~S.col('ignore')).fillna(0)
    data=f if data is None else data.unionByName(f)
data=data.withColumn('vote',((S.col('v_window')+S.col('v_mirror'))>0.5).cast('double')).withColumn('label',S.col('glass').cast('double')).cache()
print('rows',data.count()); json.dump(gtstats,open(FIN+'out/glass_gt_voxels.json','w'),indent=1,default=int); print(json.dumps(gtstats,default=int))
def prf(df,col):
    r=df.groupBy().agg(S.sum(((S.col(col)==1)&(S.col('label')==1)).cast('int')).alias('tp'),S.sum(((S.col(col)==1)&(S.col('label')==0)).cast('int')).alias('fp'),S.sum(((S.col(col)==0)&(S.col('label')==1)).cast('int')).alias('fn')).first()
    tp,fp,fn=r.tp or 0,r.fp or 0,r.fn or 0; P=tp/(tp+fp) if tp+fp else 0.; R=tp/(tp+fn) if tp+fn else 0.; F=2*P*R/(P+R) if P+R else 0.
    return dict(tp=tp,fp=fp,fn=fn,precision=P,recall=R,f1=F)
mlflow.set_tracking_uri('sqlite:///'+FIN+'mlflow.db'); mlflow.set_experiment('glass-gbt-loso'); res=[]
evpr=BinaryClassificationEvaluator(labelCol='label',rawPredictionCol='rawPrediction',metricName='areaUnderPR')
for test in a.scans:
    tr=data.where(S.col('scan')!=test); te=data.where(S.col('scan')==test)
    npos=tr.where('label=1').count(); nneg=tr.where('label=0').count(); wpos=nneg/max(1,npos)
    tr=tr.withColumn('w',S.when(S.col('label')==1,S.lit(wpos)).otherwise(S.lit(1.0)))
    base=prf(te,'vote'); row=dict(test_scan=test,train_scans=[x for x in a.scans if x!=test],test_glass_voxels=te.where('label=1').count(),test_voxels=te.count(),photo_vote=base)
    for name,feats in (('gbt_geometry_lidar',FEAT_GEOM),('gbt_all',FEAT_GEOM+FEAT_VOTE)):
        t0=time.time(); va=VectorAssembler(inputCols=feats,outputCol='features')
        gbt=GBTClassifier(labelCol='label',featuresCol='features',weightCol='w',maxIter=a.iters,maxDepth=a.depth,stepSize=0.1,subsamplingRate=0.8,seed=7)
        with mlflow.start_run(run_name=f'{name}-test-{test}'):
            mlflow.log_params(dict(model=name,test_scan=test,train_scans=','.join(row['train_scans']),maxIter=a.iters,maxDepth=a.depth,stepSize=0.1,subsamplingRate=0.8,pos_weight=round(wpos,2),features=','.join(feats),voxel_m=V,label_source='EoMT ADE20K'))
            m=gbt.fit(va.transform(tr)); pr=m.transform(va.transform(te)); met=prf(pr,'prediction'); met['pr_auc']=evpr.evaluate(pr); met['fit_s']=time.time()-t0
            # decision threshold chosen without the test scan: inner leave-one-out over the training scans, pooled F1
            from pyspark.ml.functions import vector_to_array
            inner=[]
            for iv in row['train_scans']:
                itr=tr.where(S.col('scan')!=iv); ite=tr.where(S.col('scan')==iv)
                ip=gbt.fit(va.transform(itr)).transform(va.transform(ite)).select('label',vector_to_array('probability')[1].alias('p')).toPandas(); inner.append(ip)
            ip=pd.concat(inner); best=(0,0.5)
            for th in np.arange(0.05,0.991,0.01):
                y=ip.label.values==1; yh=ip.p.values>=th; tp=(y&yh).sum(); fp=(~y&yh).sum(); fn=(y&~yh).sum(); f=2*tp/max(1,2*tp+fp+fn)
                if f>best[0]: best=(f,float(th))
            pr=pr.withColumn('pred_t',(vector_to_array('probability')[1]>=best[1]).cast('double')); mt=prf(pr,'pred_t')
            met.update({'thr_inner':best[1],'inner_f1':best[0],'precision_t':mt['precision'],'recall_t':mt['recall'],'f1_t':mt['f1'],'tp_t':mt['tp'],'fp_t':mt['fp'],'fn_t':mt['fn'],'fit_s':time.time()-t0})
            imp=sorted(zip(feats,m.featureImportances.toArray().tolist()),key=lambda x:-x[1])
            mlflow.log_metrics({k:float(v) for k,v in met.items()}); mlflow.log_metrics({'vote_'+k:float(v) for k,v in base.items()})
            mlflow.log_dict(dict(importances=imp),'importances.json')
            met['importances_top8']=imp[:8]; row[name]=met
            pr.select('scan','ix','iy','iz','label','vote','prediction',S.col('probability').getItem(1).alias('p') if False else S.lit(None).alias('p')).limit(0)
            if name=='gbt_all':
                pr.select('scan','ix','iy','iz','label','vote','prediction','pred_t',vector_to_array('probability')[1].alias('p_glass')).write.mode('overwrite').parquet(FIN+f'work/glass_pred_{test}')
    res.append(row); print(json.dumps(row,indent=1,default=float))
json.dump(res,open(FIN+'out/glass_loso.json','w'),indent=1,default=float); sp.stop()
