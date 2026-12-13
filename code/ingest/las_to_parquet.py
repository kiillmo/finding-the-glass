"""map.las -> Parquet (20 files). point_id = row number in the LAS file."""
import laspy,numpy as np,pyarrow as pa,pyarrow.parquet as pq,os,sys,time
src,dst=sys.argv[1:3]; os.makedirs(dst,exist_ok=True); t=time.time()
with laspy.open(src) as f:
    h=f.header; n=h.point_count; print('points',n,'format',h.point_format.id,list(h.point_format.dimension_names),'mins',h.mins,'maxs',h.maxs,'scale',h.scales)
    step=-(-n//20); off=0
    for i,c in enumerate(f.chunk_iterator(step)):
        m=len(c); d=dict(point_id=np.arange(off,off+m,dtype=np.int64),x=np.asarray(c.x,np.float32),y=np.asarray(c.y,np.float32),z=np.asarray(c.z,np.float32),intensity=np.asarray(c.intensity,np.int32))
        pq.write_table(pa.table(d),f'{dst}/part-{i:02d}.parquet',row_group_size=1_000_000); off+=m
print('rows written',off,'s',round(time.time()-t,1))
