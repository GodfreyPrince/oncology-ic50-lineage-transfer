"""Compare models on identical, rankable drug-lineage strata. No refitting."""
from pathlib import Path
import numpy as np
import pandas as pd
base = Path(__file__).resolve().parents[1] / 'results'
p = pd.read_csv(base / 'oncology_predictions.csv.gz')
rows = []
for (drug, lineage), g in p.groupby(['drug','lineage']):
    row = dict(drug=drug, lineage=lineage, n=len(g))
    for label, name in [('proxy','Single-Mutation Biomarker'), ('rna','Multi-Gene Transcriptomic ML'), ('combined','Combined Expression + Mutations')]:
        v = g['loco__'+name]
        row[label] = v.corr(g.y) if v.nunique()>1 else np.nan
    rows.append(row)
s = pd.DataFrame(rows)
s.to_csv(base/'within_lineage.csv',index=False,float_format='%.6f')
a = s.dropna()
print(len(a), a[['proxy','rna','combined']].mean(),(a.rna>a.proxy).sum())
print(a.groupby('drug')[['proxy','rna']].mean())
for subgroup in [p,p[~p.lineage.isin(['Myeloid','Lymphoid'])]]:
    print(len(subgroup),subgroup.groupby('drug').apply(lambda g: pd.Series({k:g.y.corr(g[k]) for k in ('loco__Tissue-Mean Only','loco__Multi-Gene Transcriptomic ML','random__Multi-Gene Transcriptomic ML')})).mean())
