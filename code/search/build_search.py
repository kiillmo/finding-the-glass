"""Object search: one short template sentence per object, embedded with a small local sentence-transformer
(all-MiniLM-L6-v2, 384-d), stored in a LanceDB vector table; then a few example queries.
usage: build_search.py"""
import json,os,time,numpy as np,pandas as pd
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
FIN=os.path.expanduser('~/dsan6000-final')+'/finish/'
NAMES={'apt':'my apartment','a3':'empty unit A3','a8':'empty unit A8','b7':'empty unit B7'}
d=pd.read_parquet(FIN+'out/objects.parquet'); I={s:json.load(open(FIN+f'out/index_{s}_eomt.json')) for s in d.scan.unique()}
def text(r):
    fl=I[r.scan]['floor']; above=r.zmin-fl; vert=None if pd.isna(r.plane_nz) else ('vertical' if abs(r.plane_nz)<0.3 else 'horizontal' if abs(r.plane_nz)>0.9 else 'tilted')
    size=f"{r.length_m:.1f} m long, {r.width_m:.1f} m deep and {r.height_m:.1f} m tall" if r.label in ('furniture','other') else f"{r.length_m:.1f} m wide and {r.height_m:.1f} m tall"
    t=f"{r.label}, {size}"+(f", {vert}" if vert else "")+(", reaching the floor" if above<0.15 else f", starting {above:.1f} m above the floor")+f", in {NAMES.get(r.scan,r.scan)}"
    return t
d['text']=[text(r) for r in d.itertuples()]
from sentence_transformers import SentenceTransformer
t0=time.time(); M=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu'); E=M.encode(d.text.tolist(),batch_size=128,normalize_embeddings=True,show_progress_bar=False); t_emb=time.time()-t0
import lancedb
db=lancedb.connect(FIN+'work/lancedb'); rows=[dict(vector=E[i].tolist(),object_id=r.object_id,scan=r.scan,label=r.label,text=r.text,points=int(r.points),cx=float(r.cx),cy=float(r.cy),cz=float(r.cz)) for i,r in enumerate(d.itertuples())]
tb=db.create_table('objects',data=rows,mode='overwrite')
Q=['full-length mirror','large window','glass door to the balcony','small bathroom mirror above the sink','tall cabinet or wardrobe']
out=[]
for q in Q:
    v=M.encode([q],normalize_embeddings=True)[0]; hits=tb.search(v).metric('cosine').limit(5).to_pandas()
    out.append(dict(query=q,hits=[dict(rank=i+1,object_id=h.object_id,scan=h.scan,label=h.label,text=h.text,cosine_similarity=round(1-float(h.dist),3),points=int(h.points)) for i,h in enumerate(hits.rename(columns={'_distance':'dist'}).itertuples())]))
rec=dict(model='sentence-transformers/all-MiniLM-L6-v2',dim=int(E.shape[1]),objects=len(d),embed_s=t_emb,store='LanceDB '+lancedb.__version__+' at finish/work/lancedb (table objects)',queries=out)
json.dump(rec,open(FIN+'out/search_results.json','w'),indent=1); d[['object_id','scan','label','text']].to_csv(FIN+'out/object_texts.csv',index=False)
for o in out:
    print('\nQUERY:',o['query'])
    for h in o['hits']: print('  %d  %.3f  %s  | %s'%(h['rank'],h['cosine_similarity'],h['object_id'],h['text']))
