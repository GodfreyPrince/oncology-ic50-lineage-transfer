from evaluate_oncology import *
from sklearn.metrics import r2_score
base=ROOT/'results'; d=json.loads((base/'oncology_eval_results.json').read_text());p=pd.read_csv(base/'oncology_predictions.csv.gz',float_precision='round_trip');assert len(p)==12637 and not p.duplicated(['ModelID','drug']).any() and not p.isna().any().any(); assert p.ModelID.nunique()==642
q=pd.read_csv(ROOT/'data/processed/p8_drug_response.csv.gz');z=p.merge(q,on=['drug','ModelID','lineage'],validate='1:1');assert len(z)==len(p) and np.allclose(z.y,z.ln_ic50)
for drug,g in p.groupby('drug',sort=False):
 old=d['drugs'][drug]; y=g.y.to_numpy(); l=g.lineage.to_numpy(); R={}
 for a,b in [('random','random_cv'),('loco','loco')]:
  R[a]=dict(fold_infos=old['fold_info'][a],algos={},preds={k:g[a+'__'+k].to_numpy() for k in MODEL_KEYS})
  for k,v in R[a]['preds'].items():
   if old[b][k]['pearson_r'] is not None: assert abs(old[b][k]['pearson_r']-np.corrcoef(v,y)[0,1])<.000051
  v=R[a]['preds'][MODEL_KEYS[2]];idx,m,*_=make_cluster_bootstrap(l,20,np.random.default_rng(8));t=boot_global(y,{'v':v},idx,m)['v']
  for i,ids in enumerate(idx):
   ids=ids[m[i]];assert np.allclose([t['r'][i],t['r2'][i]],[np.corrcoef(y[ids],v[ids])[0,1],r2_score(y[ids],v[ids])])
 new,_=score_saved(drug,old,g.ModelID.to_numpy(),y,l,np.array([old['biomarker_prevalence']]),R,2000,2026)
 for b in ['random_cv','loco']:
  for k in MODEL_KEYS:
   if 'by_algorithm' in old[b][k]:new[b][k]['by_algorithm']=old[b][k]['by_algorithm']
 d['drugs'][drug]=new
 print(drug,flush=True)
d['summary']=summarize(d['drugs']);(base/'oncology_eval_results.json').write_text(json.dumps(sanitize(d),indent=2,allow_nan=False));build_summary_table(d['drugs']).to_csv(base/'oncology_summary_table.csv',index=False);print(d['summary']['wins'])
