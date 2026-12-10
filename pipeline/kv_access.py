# Klang Valley tiered E2SFCA + Squeeze Index. Inputs in /tmp/raw and /tmp/kv/data; outputs in /tmp/kv/out
import numpy as np, pandas as pd, geopandas as gpd, h3, json, re, time, os
from shapely import wkb
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree
R='/tmp/raw/'; D='/tmp/kv/data/'; O='/tmp/kv/out/'; os.makedirs(O,exist_ok=True); CRS=32647; t0=time.time()
# ---------- study zones: 56 Selangor DUNs + 11 KL parliaments + Putrajaya (68), and 15 km buffer
dun=gpd.read_file(R+'electoral_1_dun.geojson'); par=gpd.read_file(R+'electoral_0_parlimen.geojson')
z1=dun[dun.state=='Selangor'][['state','parlimen','dun','geometry']].rename(columns={'dun':'zone'}); z1['level']='DUN'
z2=par[par.state.isin(['W.P. Kuala Lumpur','W.P. Putrajaya'])][['state','parlimen','geometry']].copy(); z2['zone']=z2.parlimen; z2['level']='Parlimen'
Z=pd.concat([z1,z2],ignore_index=True); Z=gpd.GeoDataFrame(Z,crs=4326)
cd=pd.read_csv(R+'census_dun.csv',encoding='utf-8-sig'); cp=pd.read_csv(R+'census_parlimen.csv',encoding='utf-8-sig')
cols=['population_total','income_median','income_avg','gini','poverty_incidence','age_proportion_65_above','household_total']
c1=cd[cd.state=='Selangor'].set_index('dun')[cols]; c2=cp[cp.state.isin(['W.P. Kuala Lumpur','W.P. Putrajaya'])].set_index('parlimen')[cols]
Z=Z.join(pd.concat([c1,c2]),on='zone'); assert Z.income_median.notna().all(), Z[Z.income_median.isna()]
Zu=Z.to_crs(CRS); core=Zu.union_all(); buf=core.buffer(15000)
print('zones',len(Z),'pop',Z.population_total.sum())
# ---------- road graph (Overture), off-peak and peak minutes per edge
seg=pd.read_parquet(D+'kv_segments.parquet'); seg=seg[seg.subtype!='rail']
geom=gpd.GeoSeries([wkb.loads(g) for g in seg.geometry],crs=4326).to_crs(CRS).values
# ASSUMED free-flow speeds (km/h) by road class, and ASSUMED peak-hour speed multipliers
SPD={'motorway':90,'trunk':70,'primary':50,'secondary':40,'tertiary':35,'unclassified':30,'residential':25,'living_street':15,
     'service':15,'track':15,'unknown':25,'footway':4,'path':4,'steps':3,'pedestrian':4,'bridleway':4,'cycleway':4}
PEAK={'motorway':0.40,'trunk':0.40,'primary':0.45,'secondary':0.5,'tertiary':0.6,'unclassified':0.75,'residential':0.8,'unknown':0.75}
nid={}; xs=[]; ys=[]; ei=[]; ej=[]; et=[]; ep=[]
def node(cid,pt):
  if cid not in nid: nid[cid]=len(xs); xs.append(pt.x); ys.append(pt.y)
  return nid[cid]
for (sub,cls,con),g in zip(seg[['subtype','class','connectors']].itertuples(index=False),geom):
  if con is None or len(con)<2: continue
  v=12 if sub=='water' else SPD.get(cls,25); vp=v*PEAK.get(cls,1.0)
  cs=sorted(con,key=lambda c:c['at']); L=g.length
  ids=[node(c['connector_id'],g.interpolate(c['at'],normalized=True)) for c in cs]
  for k in range(len(cs)-1):
    d=L*(cs[k+1]['at']-cs[k]['at'])
    if d<=0: continue
    ei.append(ids[k]); ej.append(ids[k+1]); et.append(d/1000/v*60); ep.append(d/1000/vp*60)
n=len(xs); X=np.c_[xs,ys]; print('nodes',n,'edges',len(ei),round(time.time()-t0))
def graph(w): return coo_matrix((np.r_[w,w],(np.r_[ei,ej],np.r_[ej,ei])),shape=(n,n)).tocsr()
G={'off':graph(np.array(et)),'peak':graph(np.array(ep))}
ncomp,lab=connected_components(G['off'],directed=False); sz=np.bincount(lab); valid=np.where(sz[lab]>=200)[0]
vt=cKDTree(X[valid])
def snap(P): d,i=vt.query(P); return d,valid[i]
# ---------- demand: HRSL ~550 m blocks inside core + buffer; core rescaled to census 2020 by zone
pop=np.load(D+'kv_pop_0005.npy'); a,b,c,dd,e,f=eval(open(D+'kv_pop5_tr.txt').read())
rr,cc=np.nonzero(pop>0); pts=gpd.GeoDataFrame({'pop':pop[rr,cc]},geometry=gpd.points_from_xy(c+(cc+.5)*a,f+(rr+.5)*e),crs=4326).to_crs(CRS)
pts=pts[pts.within(buf)].reset_index(drop=True)
pts=gpd.sjoin(pts,Zu[['zone','geometry']],predicate='within',how='left').drop(columns='index_right')
pts=pts[~pts.index.duplicated()]
sc=Z.set_index('zone').population_total/pts.groupby('zone')['pop'].sum(); pts['pop']=np.where(pts.zone.notna(),pts['pop']*pts.zone.map(sc),pts['pop'])
pts['core']=pts.zone.notna(); print('demand pts',len(pts),'core pop',pts.loc[pts.core,'pop'].sum().round(),'buffer pop',pts.loc[~pts.core,'pop'].sum().round())
od,on=snap(np.c_[pts.geometry.x,pts.geometry.y]); OFF=10.0  # ASSUMED km/h for home -> nearest mapped road
leg=od/1000/OFF*60
# ---------- supply
fm=pd.read_csv(R+'facilities_master.csv'); fm=gpd.GeoDataFrame(fm,geometry=gpd.points_from_xy(fm.LONGITUD,fm.LATITUD),crs=4326).to_crs(CRS); fm=fm[fm.within(buf)]
PUBW={'KLINIK KESIHATAN':6.0,'KLINIK KOMUNITI':1.0,'KLINIK KESIHATAN IBU DAN ANAK':1.0}   # ASSUMED doctors per facility (brief: median 6 per KK)
pub=fm[fm.JENIS_FASILITI.isin(PUBW)].copy(); pub['cap']=pub.JENIS_FASILITI.map(PUBW); pub['tier']='public'
pub['name']=pub.NAMA.str.title(); pub['type']=pub.JENIS_FASILITI.str.title()
gp=pd.read_csv(D+'private_gp.csv'); gp=gpd.GeoDataFrame(gp,geometry=gpd.points_from_xy(gp.lon,gp.lat),crs=4326).to_crs(CRS); gp=gp[gp.within(buf)].copy()
gp['cap']=1.0; gp['tier']='private'; gp['type']='Private GP clinic'
F=pd.concat([pub[['name','type','tier','cap','geometry']],gp[['name','type','tier','cap','geometry']]],ignore_index=True)
fd,fn=snap(np.c_[F.geometry.x,F.geometry.y]); F['snap_m']=fd; print(F.groupby('tier').agg(n=('cap','size'),cap=('cap','sum'),snap=('snap_m','median')))
# ---------- travel times facility -> demand points, within 30 min (+ leg). Sparse.
CAT=30.0; un,inv=np.unique(on,return_inverse=True)
TT={}
for sc_ in ['off','peak']:
  rows=[];colsI=[];vals=[]
  ufn,finv=np.unique(fn,return_inverse=True)
  for k0 in range(0,len(ufn),200):
    Dm=dijkstra(G[sc_],directed=False,indices=ufn[k0:k0+200],limit=CAT)[:,un][:,inv]
    for j in range(Dm.shape[0]):
      tt=Dm[j]+leg; m=np.where(tt<=CAT)[0]; rows.append(np.full(len(m),k0+j)); colsI.append(m); vals.append(tt[m])
    print(sc_,k0,len(ufn),round(time.time()-t0),flush=True)
  M=csr_matrix((np.concatenate(vals)+1e-3,(np.concatenate(rows),np.concatenate(colsI))),shape=(len(ufn),len(pts)))
  TT[sc_]=M[finv]   # one row per facility
  # snapped facility leg (facility to its road node) is small in the city; ignored
# ---------- E2SFCA: step weights 0-10 / 10-20 / 20-30 min = 1 / 0.68 / 0.22 (Luo & Qi 2009)
def wfun(t): return np.where(t<=10,1.0,np.where(t<=20,0.68,0.22))
P=pts['pop'].values
for sc_ in ['off','peak']:
  M=TT[sc_].tocoo(); W=csr_matrix((wfun(M.data-1e-3),(M.row,M.col)),shape=M.shape)
  dem=W@P; Rj=np.where(dem>0,F.cap.values/np.maximum(dem,1),0)
  for tier in ['public','private']:
    r=np.where(F.tier.values==tier,Rj,0); pts[f'a_{tier}_{sc_}']=(W.T@r)*1e4   # doctors per 10,000 people
  # nearest facility of each tier (minutes), inf -> 31
  for tier in ['public','private']:
    sub=TT[sc_][np.where(F.tier.values==tier)[0]].tocsc(); mn=np.full(len(pts),np.inf)
    for jj in range(len(pts)):
      s,e_=sub.indptr[jj],sub.indptr[jj+1]
      if e_>s: mn[jj]=sub.data[s:e_].min()
    pts[f't_{tier}_{sc_}']=np.minimum(mn,CAT+1)
pts['lon']=pts.to_crs(4326).geometry.x; pts['lat']=pts.to_crs(4326).geometry.y
pts.drop(columns='geometry').to_parquet(O+'kv_points.parquet'); F.to_crs(4326).assign(lon=lambda d:d.geometry.x,lat=lambda d:d.geometry.y).drop(columns='geometry').to_csv(O+'kv_facilities.csv',index=False)
Z.to_file(O+'kv_zones.geojson',driver='GeoJSON')
# export graph and demand for R
pd.DataFrame({'from':ei,'to':ej,'min_off':np.round(et,3),'min_peak':np.round(ep,3)}).to_csv(O+'kv_road_edges.csv.gz',index=False)
xy=gpd.GeoSeries(gpd.points_from_xy(X[:,0],X[:,1]),crs=CRS).to_crs(4326)
pd.DataFrame({'node':range(n),'lon':xy.x.round(6),'lat':xy.y.round(6)}).to_csv(O+'kv_road_nodes.csv.gz',index=False)
pts[['zone','pop','lon','lat']].round(6).to_csv(O+'kv_points.csv',index=False)
print('done',round(time.time()-t0))
