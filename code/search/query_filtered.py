"""Same LanceDB table and queries as build_search.py, but only objects with at least MIN points (a metadata prefilter),
so tiny label fragments cannot outrank whole windows and mirrors. Writes out/search_results_min<MIN>.json.
usage: query_filtered.py [MIN=1000]"""
import json,os,sys
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
FIN=os.path.expanduser('~/dsan6000-final')+'/finish/'; MIN=int(sys.argv[1]) if len(sys.argv)>1 else 1000
from sentence_transformers import SentenceTransformer; import lancedb
M=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu'); tb=lancedb.connect(FIN+'work/lancedb').open_table('objects')
n=tb.count_rows(f'points >= {MIN}')
Q=['full-length mirror','large window','glass door to the balcony','small bathroom mirror above the sink','tall cabinet or wardrobe']; out=[]
for q in Q:
    v=M.encode([q],normalize_embeddings=True)[0]
    h=tb.search(v).metric('cosine').where(f'points >= {MIN}',prefilter=True).limit(5).to_pandas().rename(columns={'_distance':'dist'})
    out.append(dict(query=q,hits=[dict(rank=i+1,object_id=r.object_id,scan=r.scan,label=r.label,text=r.text,cosine_similarity=round(1-float(r.dist),3),points=int(r.points)) for i,r in enumerate(h.itertuples())]))
json.dump(dict(min_points=MIN,objects_searched=n,queries=out),open(FIN+f'out/search_results_min{MIN}.json','w'),indent=1)
print('objects searched',n)
for o in out:
    print('\nQUERY:',o['query'])
    for r in o['hits'][:3]: print('  %d  %.3f  %s (%d pts) | %s'%(r['rank'],r['cosine_similarity'],r['object_id'],r['points'],r['text']))
