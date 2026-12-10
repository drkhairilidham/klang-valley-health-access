import fsspec, pyarrow.parquet as pq, pyarrow as pa, re, requests, concurrent.futures as cf, time
B='https://overturemaps-us-west-2.s3.amazonaws.com/'; P='release/2026-11-18.0/theme=transportation/type=segment/'
keys=re.findall(r'<Key>([^<]*)',requests.get(B+'?list-type=2&prefix='+P,timeout=60).text)
W,S,E,N=100.66,2.45,102.11,4.01
fs=fsspec.filesystem('https',block_size=2**20)
def stats(md,rg,name):
  for c in range(md.row_group(rg).num_columns):
    col=md.row_group(rg).column(c)
    if col.path_in_schema==name and col.statistics is not None and col.statistics.has_min_max: return col.statistics.min,col.statistics.max
  return None
def job(k):
  f=pq.ParquetFile(fs.open(B+k,'rb')); md=f.metadata; hits=[]
  for rg in range(md.num_row_groups):
    xmin=stats(md,rg,'bbox.xmin'); xmax=stats(md,rg,'bbox.xmax'); ymin=stats(md,rg,'bbox.ymin'); ymax=stats(md,rg,'bbox.ymax')
    if xmin and not (xmin[0]<E and xmax[1]>W and ymin[0]<N and ymax[1]>S): continue
    hits.append(rg)
  if not hits: return k,None
  cols=['id','subtype','class','subclass','road_surface','speed_limits','connectors','geometry','bbox']
  t=f.read_row_groups(hits,columns=cols).to_pandas()
  t=t[[ (b['xmin']<E and b['xmax']>W and b['ymin']<N and b['ymax']>S) for b in t.bbox]]
  return k,t
t0=time.time(); out=[]
with cf.ThreadPoolExecutor(16) as ex:
  for k,t in ex.map(job,keys):
    if t is not None and len(t): out.append(t); print(k[-60:],len(t),round(time.time()-t0),flush=True)
import pandas as pd
df=pd.concat(out); df.drop(columns='bbox').to_parquet('/tmp/kv/data/kv_segments.parquet'); print('total',len(df),round(time.time()-t0))
print(df.groupby(['subtype','class']).size().sort_values(ascending=False).head(25))
