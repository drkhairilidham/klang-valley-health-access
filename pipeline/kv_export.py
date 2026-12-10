# Export web data: hexes (H3 res 8), zones (simplified GeoJSON with stats), facilities, public hospitals with bed use
import numpy as np, pandas as pd, geopandas as gpd, h3, json, re, libpysal, esda
from libpysal.weights import Queen, KNN, attach_islands
O='/tmp/kv/out/'; W='/tmp/kv/site/data/'; import os; os.makedirs(W,exist_ok=True)
p=pd.read_parquet(O+'kv_points.parquet'); Z=gpd.read_file(O+'kv_zones_out.geojson')
# LISA with Putrajaya island attached to its nearest neighbour
wq=Queen.from_dataframe(Z,use_index=False,silence_warnings=True); wk=KNN.from_dataframe(Z.to_crs(32647).set_geometry(Z.to_crs(32647).centroid),k=1)
w=attach_islands(wq,wk); w.transform='r'
li=esda.Moran_Local(Z.squeeze_off.values,w,permutations=999,seed=1); Z['lisa']=np.array(['ns','HH','LH','LL','HL'])[np.where(li.p_sim<0.05,li.q,0)]
print('Moran I',round(esda.Moran(Z.squeeze_off.values,w).I,3),'p',esda.Moran(Z.squeeze_off.values,w,permutations=999).p_sim, Z.lisa.value_counts().to_dict(), Z.loc[Z.lisa!='ns',['zone','lisa']].values.tolist())
# hexes
c=p[p.core].copy(); c['h']=[h3.latlng_to_cell(la,lo,8) for la,lo in zip(c.lat,c.lon)]
K=['a_public_off','a_private_off','a_public_peak','a_private_peak','t_public_off','t_private_off','t_public_peak','t_private_peak']
g=c.groupby('h'); hx=g.apply(lambda t:pd.Series({**{k:np.average(t[k],weights=t['pop']) for k in K},'pop':t['pop'].sum(),'zone':t.zone.mode()[0]}),include_groups=False).reset_index()
hx=hx[hx['pop']>=1]
zi={z:i for i,z in enumerate(Z.zone)}
rows=[[r.h,round(r.pop),zi[r.zone]]+[round(getattr(r,k),2) for k in K] for r in hx.itertuples()]
json.dump({'cols':['h','pop','z']+K,'rows':rows},open(W+'kv_hex.json','w'),separators=(',',':'))
print('hexes',len(rows))
# zones
keep=['zone','state','parlimen','level','population_total','income_median','income_avg','gini','poverty_incidence','age_proportion_65_above']+K+['pop_far_pub','pop_far_pub_peak','lisa']
Zs=Z[keep+['geometry']].copy(); Zs['geometry']=Zs.to_crs(32647).simplify(60).to_crs(4326)
for k in K+['pop_far_pub','pop_far_pub_peak']: Zs[k]=Zs[k].round(3)
Zs['i']=range(len(Zs)); Zs.to_file(W+'kv_zones.geojson',driver='GeoJSON',COORDINATE_PRECISION=5)
# facilities: public clinics, private GPs, public hospitals (beds/use), private hospitals (approx.)
F=pd.read_csv(O+'kv_facilities.csv')
fac=[[round(r.lon,5),round(r.lat,5),{'Klinik Kesihatan':'kk','Klinik Komuniti':'kkom','Klinik Kesihatan Ibu Dan Anak':'kkia'}.get(r.type,'gp'),r.name] for r in F.itertuples()]
fm=pd.read_csv('/tmp/raw/facilities_master.csv'); bu=pd.read_csv('/tmp/raw/bedutil_facility.csv')
hp=fm[(fm.KATEGORI_FASILITI=='HOSPITAL')&fm.LONGITUD.between(100.66,102.11)&fm.LATITUD.between(2.45,4.01)&(fm.SUBSEKTOR!='ATM')]
def key(s): return re.sub(r'[^a-z]','',re.sub(r'\(.*?\)|hospital|,.*','',s.lower()))
bk={key(h):r for h,r in zip(bu.hospital,bu.itertuples())}
alias={'tengkupermaisurinorashikin':'kajang','canselortuankumuhrizukm':'universitikebangsaanmalaysia','pusatperubatanuniversitimalaya':'pusatperubatanuniversitimalaya'}
hos=[]
for r in hp.itertuples():
  k=key(r.NAMA); b=bk.get(alias.get(k,k)) or bk.get(k)
  beds=b.beds_nonicu if b is not None and b.beds_nonicu>0 else None; ut=b.util_nonicu if b is not None and b.util_nonicu and b.util_nonicu>0 else None
  hos.append([round(r.LONGITUD,5),round(r.LATITUD,5),'ph',r.NAMA.title(),r.JENIS_FASILITI.title(),None if beds is None else int(beds),None if ut is None else round(ut)])
print(sum(h[5] is not None for h in hos),'of',len(hos),'public hospitals have beds;',sum(h[6] is not None for h in hos),'have use %')
ph=pd.read_csv('/tmp/kv/data/private_hosp.csv')
CH=r'kpj|columbia|sunway|pantai|gleneagles|prince court|sime darby|ramsay|assunta|tung shin|beacon|thomson|pusrawi|az-zahrah|al islam|an-nur|an nur|avisena|damansara specialist|ara damansara|subang jaya medical|tropicana|parkcity|kelana jaya medical|selgate|umra|mahameru|msu medical|bukit tinggi medical|kajang plaza|putra medical|lourdes|sentosa medical|sungai long|manipal|metro|salam|kemuning medical|cengild|azalea|ohana|regen|mawar|cmh|primanora|iheal|anson bay|naluri|andorra|britannia|chinese maternity|sentul medical|gombak medical|kpmc|setia alam|kinrara|tawakal|ampang puteri|negri medical|dsh2|tmc|twin towers|mont.? ?kiara|alps|mahsa|picaso|danau kota|bersalin|islam az|darul ehsan|puteri klang|taman desa medical|dhillon|aleen|roopi|century medical|kwan|port medical|aniza|joe medical|sarmukh|wanita'
BAD=r'eye|x-ray|xray|physio|rehab|tcm|chinese medical|acupunct|homeopath|aesthetic|hair|oral|endodont|laborator|cancer center|cancer &|heart centre|dr |consultant|suite|level|dept|imaging|convention|endoscopy|ijn|national eye|sungai buloh|sg\.? buloh|fuda|guangzhou|ipoh|seremban|nilai|senawang|kuala lumpur$'
ph=ph[ph.name.str.lower().str.contains(CH)&~ph.name.str.lower().str.contains(BAD)]
ph=ph[ph.lon.between(100.66,102.11)]
from scipy.spatial import cKDTree
x=np.c_[ph.lon*111.3,ph.lat*110.6]; t=cKDTree(x); keepm=np.ones(len(ph),bool)
for i,j in sorted(t.query_pairs(0.35)): 
  if keepm[i] and keepm[j]: keepm[j]=False
ph=ph[keepm]; print('private hospitals kept',len(ph))
hos+= [[round(r.lon,5),round(r.lat,5),'xh',r.name,'Private hospital',None,None] for r in ph.itertuples()]
json.dump({'clinics':fac,'hospitals':hos},open(W+'kv_facilities.json','w'),separators=(',',':'),default=str)
Zs.drop(columns='geometry').to_csv(W+'kv_zones.csv',index=False)
