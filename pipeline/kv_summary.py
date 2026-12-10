# Aggregate to zones (DUN/Parlimen) and H3 res-8 hexes; Squeeze Index; Local Moran's I; export web JSON
import numpy as np, pandas as pd, geopandas as gpd, h3, json, libpysal, esda
O='/tmp/kv/out/'
p=pd.read_parquet(O+'kv_points.parquet'); Z=gpd.read_file(O+'kv_zones.geojson')
c=p[p.core].copy()
A=['a_public_off','a_private_off','a_public_peak','a_private_peak']; T=['t_public_off','t_private_off','t_public_peak','t_private_peak']
def wavg(g,cols): w=g['pop']; return pd.Series({k:np.average(g[k],weights=w) for k in cols})
zs=c.groupby('zone').apply(lambda g:pd.concat([wavg(g,A+T),pd.Series({'pop_far_pub':g.loc[g.t_public_off>15,'pop'].sum()/g['pop'].sum(),
   'pop_far_pub_peak':g.loc[g.t_public_peak>15,'pop'].sum()/g['pop'].sum()})]),include_groups=False)
Z=Z.join(zs,on='zone')
Mref=np.average(Z.income_median,weights=Z.population_total)  # population-weighted median of zone medians
def squeeze(df,sc,pp=0.0,mref=Mref):
  pub=df[f'a_public_{sc}']; pri=df[f'a_private_{sc}']; tot=pub+pri; prot=pub+pp*pri
  share=np.where(tot>0,1-prot/tot,0); return share, share*(mref/df.income_median)
for sc in ['off','peak']:
  Z[f'unprot_{sc}'],Z[f'squeeze_{sc}']=squeeze(Z,sc)
print('Mref',Mref)
pd.set_option('display.width',250)
show=Z[['zone','state','population_total','income_median','a_public_off','a_private_off','unprot_off','squeeze_off','t_public_off','t_private_off','t_public_peak','pop_far_pub']].sort_values('squeeze_off',ascending=False)
print(show.round(2).to_string())
w=libpysal.weights.Queen.from_dataframe(Z,use_index=False); w.transform='r'
li=esda.Moran_Local(Z.squeeze_off.values,w,permutations=999,seed=1)
Z['lisa']=np.array(['ns','HH','LH','LL','HL'])[np.where(li.p_sim<0.05,li.q,0)]
print('Moran I',esda.Moran(Z.squeeze_off.values,w).I, Z.lisa.value_counts().to_dict())
# key totals
tot=c['pop'].sum()
for sc in ['off','peak']:
  print(sc,'pop >15 min to public clinic',round(c.loc[c[f't_public_{sc}']>15,'pop'].sum()), round(c.loc[c[f't_public_{sc}']>15,'pop'].sum()/tot*100,1),'%',
        '| median t pub',np.round(np.average(c[f't_public_{sc}'],weights=c['pop']),1),'t priv',np.round(np.average(c[f't_private_{sc}'],weights=c['pop']),1))
cA=c.a_public_off.sum(); print('pop-wtd A_pub',np.average(c.a_public_off,weights=c['pop']),'A_priv',np.average(c.a_private_off,weights=c['pop']))
# income quintile of zones vs access
Z['inc_q']=pd.qcut(Z.income_median,5,labels=['Q1 (lowest)','Q2','Q3','Q4','Q5 (highest)'])
print(Z.groupby('inc_q',observed=True).apply(lambda g:pd.Series({'pop':g.population_total.sum(),'A_pub':np.average(g.a_public_off,weights=g.population_total),
   'A_priv':np.average(g.a_private_off,weights=g.population_total),'unprot':np.average(g.unprot_off,weights=g.population_total),'t_pub':np.average(g.t_public_off,weights=g.population_total)}),include_groups=False).round(2))
Z.to_file(O+'kv_zones_out.geojson',driver='GeoJSON'); Z.drop(columns='geometry').to_csv(O+'kv_zones.csv',index=False)
