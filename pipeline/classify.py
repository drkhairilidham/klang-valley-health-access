# Pick private GP clinics and private hospitals out of Overture places (name + category rules), drop public duplicates
import pandas as pd, numpy as np, re, sys
from scipy.spatial import cKDTree
d=pd.read_parquet('/tmp/kv/data/kv_places.parquet'); d=d[d.name.notna()]
n=d.name.str.lower()
health=d.hier.str.startswith('health')
GP=r'\b(klinik|kelinik|clinic|clinics|poliklinik|polyclinic|polyclinics|medical practice|klinik dan surgeri|dispensary|dispensari)\b'
EXC=(r'dental|denta|pergigian|gigi|orthodont|haiwan|veterin|\bvet\b|animal|\bpet\b|aesthetic|estetik|beauty|kecantikan|slim|skin|derma|hair|rambut|'
 r'\beye\b|mata|optom|optic|lasik|physio|fisio|chiro|dialysis|dialisis|haemodialysis|hemodialisis|renal|kidney|fertility|ivf|wellness|\bspa\b|'
 r'tcm|chinese|herba|bekam|hijama|rehab|lab\b|laborator|diagnos|x-ray|imaging|scan|psych|counsel|kaunseling|therapy|terapi|speech|autism|'
 r'\bwad\b|\bward\b|\bunit\b|jabatan|department|kaunter|pejabat|tadika|pharm|farmasi|kesihatan|klinik desa|komuniti|1malaysia|1 malaysia|'
 r'pakar|specialist|hospital|ent\b|cardio|heart|jantung|ortho|o&g|gynae|women.s specialist|ivf|baby|ibu dan anak|ibu & anak|kkia|universiti|'
 r'university|uitm|ukm|\bum\b|upm|ipt|angkatan|tentera|perkeso|socso|sekolah|school|kolej|college|jabatan|bomba|polis|police|penjara|prison|'
 r'mentari|hearing|audio|vaccine|vaksin only|men.s health|circumcision|sunat|weight|obesity|ultrasound|scan|confinement|pantang|massage|urut|reflex')
d['gp']=n.str.contains(GP) & ~n.str.contains(EXC) & (health | n.str.contains(r'\bklinik\b|poliklinik'))
HOSP=r'\b(hospital|medical cent(re|er)|pusat perubatan|specialist cent(re|er)|specialist hospital)\b'
PUB=(r'hospital (kuala lumpur|selayang|sungai buloh|ampang|kajang|serdang|putrajaya|shah alam|banting|tengku|sultan|tunku|cyberjaya|orang asli|kuala kubu|tanjong karang|'
 r'tanjung karang|sabak|seremban|port dickson|jelebu|rembau|bentong|raub|slim river|teluk intan|rehabilitasi|canselor|angkatan|tuanku|al-sultan|al sultan|'
 r'pakar kanak|permai|bahagia)|ukm|hukm|ppum|universiti|university|uitm|upm|htar|hkl|\bum\b|kusta|respiratori|kanser negara|institut|tentera|'
 r'pusat perubatan (universiti|uitm|ukm)|hsaas|hctm')
BAD=(r'\b(wad|ward|unit|jabatan|department|klinik pakar|parking|car park|station|stesen|cafe|kafe|cafeteria|canteen|kantin|surau|block|blok|wing|dewan|'
 r'kaunter|counter|pharmacy|farmasi|lab|emergency|kecemasan|entrance|pintu|lobby|lif|lift|bus|bas|stop|hentian|apartment|residen|hostel|asrama|'
 r'mortuary|bilik|room|clinic|klinik|dental|vet|animal|haiwan|tower|menara|office|pejabat|centre for|sdn bhd|daycare|day care|dialysis|lounge|atm)\b')
d['ph']=(n.str.contains(HOSP)&~n.str.contains(PUB)&~n.str.contains(BAD)&(health|d.basic_category.eq('hospital'))&(d.confidence>=0.6))
d['conf_ok']=d.confidence>=0.45
g=d[d.gp&d.conf_ok].copy()
# dedupe: same normalised name within 250 m, or any GP within 15 m with first token match
def norm(s): return re.sub(r'[^a-z0-9 ]','',re.sub(r'\b(klinik|clinic|poliklinik|polyclinic|dan|and|&|surgeri|surgery|24 jam|24 hours|sdn bhd|dr\.?|the)\b','',s.lower())).split('|')[0].strip()
def dedupe(g,r):
  g=g.sort_values('confidence',ascending=False).reset_index(drop=True)
  x=np.c_[g.lon*111.32*np.cos(np.radians(3.1)),g.lat*110.57]
  t=cKDTree(x); keep=np.ones(len(g),bool); nm=[norm(s)[:14] for s in g.name]
  for i,j in sorted(t.query_pairs(r/1000)):
    if keep[i] and keep[j] and (nm[i]==nm[j] or np.hypot(*(x[i]-x[j]))<0.012): keep[j]=False
  return g[keep]
g=dedupe(g,250); h=dedupe(d[d.ph].copy(),400)
# drop GPs that sit on a public facility (within 60 m of an MOH clinic/hospital)
f=pd.read_csv('/tmp/raw/facilities_master.csv'); f=f[f.LONGITUD.between(100.6,102.2)&f.LATITUD.between(2.4,4.1)&(f.KATEGORI_FASILITI.isin(['KLINIK','HOSPITAL']))]
ft=cKDTree(np.c_[f.LONGITUD*111.32*np.cos(np.radians(3.1)),f.LATITUD*110.57])
dg,_=ft.query(np.c_[g.lon*111.32*np.cos(np.radians(3.1)),g.lat*110.57]); g=g[dg>0.06]
dh,_=ft.query(np.c_[h.lon*111.32*np.cos(np.radians(3.1)),h.lat*110.57]); h=h[dh>0.3]
print('private GP clinics',len(g),'private hospitals',len(h))
g[['id','name','confidence','tax','lon','lat']].to_csv('/tmp/kv/data/private_gp.csv',index=False)
h[['id','name','confidence','tax','lon','lat']].to_csv('/tmp/kv/data/private_hosp.csv',index=False)
print(h.name.tolist())
print(g.sample(40,random_state=2).name.tolist())
