# Download Overture Maps places in the Klang Valley box (+15 km buffer) and keep health-related ones
import fsspec, pyarrow.parquet as pq, re, requests, concurrent.futures as cf, time, sys, pandas as pd
B='https://overturemaps-us-west-2.s3.amazonaws.com/'; P='release/2026-11-18.0/theme=places/type=place/'
keys=re.findall(r'<Key>([^<]*)',requests.get(B+'?list-type=2&prefix='+P,timeout=60).text)
W,S,E,N=100.66,2.45,102.11,4.01
fs=fsspec.filesystem('https',block_size=2**20)
def mm(md,rg,name):
  for c in range(md.row_group(rg).num_columns):
    col=md.row_group(rg).column(c)
    if col.path_in_schema==name and col.statistics is not None and col.statistics.has_min_max: return col.statistics.min,col.statistics.max
def job(k):
  f=pq.ParquetFile(fs.open(B+k,'rb')); md=f.metadata; hits=[]
  for rg in range(md.num_row_groups):
    a=mm(md,rg,'bbox.xmin'); b=mm(md,rg,'bbox.ymin')
    if a and not (a[0]<E and a[1]>W and b[0]<N and b[1]>S): continue
    hits.append(rg)
  if not hits: return None
  t=f.read_row_groups(hits,columns=['id','names','confidence','operating_status','basic_category','taxonomy','bbox','addresses','sources']).to_pandas()
  t=t[[W<b['xmin']<E and S<b['ymin']<N for b in t.bbox]]
  return t
t0=time.time(); out=[]
with cf.ThreadPoolExecutor(16) as ex:
  for t in ex.map(job,keys):
    if t is not None and len(t): out.append(t); print(len(out),len(t),round(time.time()-t0),flush=True)
df=pd.concat(out)
df['name']=[n['primary'] if n is not None else None for n in df.names]
df['lon']=[b['xmin'] for b in df.bbox]; df['lat']=[b['ymin'] for b in df.bbox]
df['tax']=[t['primary'] if t is not None else None for t in df.taxonomy]
df['hier']=['/'.join(t['hierarchy']) if t is not None and t['hierarchy'] is not None else '' for t in df.taxonomy]
df['src']=[','.join(sorted({s['dataset'] for s in x})) if x is not None else '' for x in df.sources]
df['addr']=[x[0]['freeform'] if x is not None and len(x) else None for x in df.addresses]
df[['id','name','confidence','operating_status','basic_category','tax','hier','src','addr','lon','lat']].to_parquet(sys.argv[1])
print('total',len(df),round(time.time()-t0))
