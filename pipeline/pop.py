import rasterio, numpy as np, time
from rasterio.windows import from_bounds
url='/vsicurl/https://dataforgood-fb-data.s3.amazonaws.com/hrsl-cogs/hrsl_general/hrsl_general-latest.vrt'
W,S,E,N=100.66,2.45,102.11,4.01
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MULTIRANGE='YES', VSI_CACHE='TRUE', GDAL_CACHEMAX=512):
  src=rasterio.open(url); print(src.res, src.nodata, src.dtypes)
  # aggregate to 0.01 deg blocks = 36 px
  blk=18
  win=from_bounds(W,S,E,N,src.transform).round_offsets().round_lengths()
  c0,r0=int(win.col_off),int(win.row_off); nc=int(win.width)//blk*blk; nr=int(win.height)//blk*blk
  out=np.zeros((nr//blk,nc//blk),dtype='float64')
  step=blk*20; t=time.time()
  for r in range(0,nr,step):
    h=min(step,nr-r)
    a=src.read(1,window=rasterio.windows.Window(c0,r0+r,nc,h)).astype('float64')
    a[~np.isfinite(a)]=0; 
    if src.nodata is not None: a[a==src.nodata]=0
    a[a<0]=0
    out[r//blk:(r+h)//blk]=a.reshape(h//blk,blk,nc//blk,blk).sum(axis=(1,3))
    print(r,nr,round(time.time()-t),flush=True)
  tr=src.transform*rasterio.Affine.translation(c0,r0)*rasterio.Affine.scale(blk)
  np.save('/tmp/kv/data/kv_pop_0005.npy',out); open('/tmp/kv/data/kv_pop5_tr.txt','w').write(repr(tuple(tr)[:6]))
  print(out.sum())
