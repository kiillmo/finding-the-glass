"""Per-scan numbers from a labeled Parquet (fuse_scan.py output) + its run JSONs. usage: summarize.py SCAN"""
import os
import sys,json,numpy as np,pyarrow.dataset as ds,pyarrow.compute as pc
scan=sys.argv[1]; FIN=os.path.expanduser('~/dsan6000-final')+'/finish/'
run=json.load(open(FIN+f'out/join_{scan}_eomt_mod1_l10.json')); idx=json.load(open(FIN+f'out/index_{scan}_eomt.json'))
t=ds.dataset(run['out']).to_table(columns=['label','views','agreement'])
lab=t['label'].to_numpy(zero_copy_only=False); v=t['views'].to_numpy(); ag=np.nan_to_num(t['agreement'].to_numpy(zero_copy_only=False).astype(np.float64))
seen=v>0; N=len(v); names,cnt=np.unique(lab,return_counts=True)
c=run['counters']; tot=run['totals']
R=dict(scan=scan,label_source=run['label_source'],points_in_map_las=idx['total'],points_in_box=N,labeled_points=int(seen.sum()),labeled_share=float(seen.mean()),
 median_photos_per_point=float(np.median(v[seen])),mean_photos_per_point=float(v[seen].mean()),mean_agreement=float(ag[seen].mean()),
 photos=None,cameras_used_by_index=idx['cameras_used'],voxels_1m=idx['voxels'],
 pairs_examined=c['examined'],pairs_in_frustum=c['frustum'],pairs_depth_ok=c['depth_ok'],pairs_kept=c['kept'],kept_share_of_examined=c['kept']/max(1,c['examined']),
 index_wall_s=idx['wall_s'],join_wall_s=run['wall_s'],cores=run['master'],
 shuffle_write_bytes=tot['shuffleWriteBytes'],shuffle_write_records=tot['shuffleWriteRecords'],memory_spill_bytes=tot['memoryBytesSpilled'],disk_spill_bytes=tot['diskBytesSpilled'],executor_run_ms=tot['executorRunTime'],tasks=tot['numTasks'],gc_ms=tot['jvmGcTime'],
 labels={str(n):dict(points=int(k),share=float(k/N)) for n,k in zip(names,cnt)})
sc=json.load(open(FIN+'join/scans.json'))[scan]; R['photos']=len(json.load(open(sc['pkg']+'transforms.json'))['frames'])
json.dump(R,open(FIN+f'out/summary_{scan}.json','w'),indent=1); print(json.dumps({k:v for k,v in R.items() if k!='labels'},indent=1))
