"""map.las -> Parquet of per-point colour (point_id = row number, same as las_to_parquet.py). usage: las_extras.py MAP_LAS OUT_DIR"""
import laspy,numpy as np,pyarrow as pa,pyarrow.parquet as pq,os,sys
src,dst=sys.argv[1:3]; os.makedirs(dst,exist_ok=True); off=0
with laspy.open(src) as f:
    n=f.header.point_count; step=-(-n//20)
    for i,c in enumerate(f.chunk_iterator(step)):
        m=len(c); pq.write_table(pa.table(dict(point_id=np.arange(off,off+m,dtype=np.int64),r=np.asarray(c.red,np.uint16),g=np.asarray(c.green,np.uint16),b=np.asarray(c.blue,np.uint16))),f'{dst}/part-{i:02d}.parquet'); off+=m
print('rows',off)
