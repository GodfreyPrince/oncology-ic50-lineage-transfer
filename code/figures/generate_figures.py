from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
F=Path(__file__).resolve().parent
p=pd.read_csv(F.parent/'results/oncology_summary_table.csv')
navy='#17304a';teal='#00796f';coral='#b64829'
for i,(title,subtitle,filename) in enumerate([('Holding out a lineage reduced pooled correlation for every drug','RNA ensemble · one point per validation scheme and drug','random_vs_loco_transfer'),('How much did RNA improve on a binary mutation proxy?','Held-out lineages · paired differences and 95% percentile intervals','multigene_vs_single_biomarker'),('Pooled correlation was higher than within-lineage correlation','RNA ensemble · held-out lineages · within-lineage correlations averaged equally','pooled_vs_within')],1):
 fig,ax=plt.subplots(figsize=(10,8));fig.subplots_adjust(left=.235,right=.94,top=.80,bottom=.14);fig.text(.05,.94,title,fontsize=16,color=navy,weight='bold');fig.text(.05,.899,subtitle,fontsize=12,color=navy);y=np.arange(len(p));ax.set_yticks(y,p.drug+('  ·  '+p.biomarker if i==2 else ''));ax.invert_yaxis();ax.grid(axis='x',color='#e6eaed');ax.set_axisbelow(True);ax.tick_params(length=0,pad=7,colors=navy);ax.spines[:].set_visible(False)
 if i==2:
  a,b,c=[p['mg_minus_single_loco_delta_'+x] for x in ['lo','r','hi']];color=np.where(a>0,teal,coral);ax.hlines(y,a,c,color,lw=2);ax.scatter(b,y,c=color,s=35);ax.axvline(0,color=navy,ls=':');ax.set_xlabel('Difference in pooled Pearson r (RNA minus mutation proxy)');ax.set_title('Orange intervals include zero  •  2,000 paired resamples  •  no multiplicity adjustment',fontsize=10,pad=14)
 else:
  a=p.random_multigene_r if i==1 else p.loco_multigene_within_r;b=p.loco_multigene_r;ax.hlines(y,a,b,'#b2c1c9',lw=2);ax.scatter(a,y,c=coral,label='Random five-fold' if i==1 else 'Within lineage');ax.scatter(b,y,c=teal,label='Leave one lineage out' if i==1 else 'Pooled');ax.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=2,frameon=False);ax.set_xlabel('Pearson r: predicted versus observed log IC50');ax.set_xlim(.10,.8)
 fig.text(.05,.035,'GDSC2 × DepMap 24Q4   /   642 cell lines   /   16 lineages   /   525–642 lines per drug   /   12,637 responses',fontsize=10,color=navy);fig.savefig(F/f'fig{i}_{filename}.png',dpi=300);plt.close(fig)
