from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
out=Path('outputs/discovery_step3');r=json.loads((out/'results.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(11,4.6))
for ax,k,title in zip(axes,['decisive','reject'],['A vs. B: decisive votes','Both answers rejected vs. other votes']):
    a=r['analyses'][k];m=a['models'];ys=[m[t]['auc'] for t in ['baseline','length','full']]
    ax.bar(range(3),ys,color=['#a5b4be','#6198a4','#2f6675'],width=.62)
    ax.set_xticks(range(3),['Baseline','+ length','+ linguistic\nfeatures'])
    ax.set_ylim(.5,.75);ax.set_ylabel('Held-out AUC')
    for i,v in enumerate(ys):ax.text(i,v+.006,f'{v:.3f}',ha='center',fontsize=10)
    ax.set_title(title+f'\n(n={a["test_n"]:,})',fontsize=11,fontweight='bold')
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('Linguistic markers add more predictive value for dual rejection',fontweight='bold')
fig.text(.5,.015,'Baseline: model identity; rejection baseline also includes prompt length and publisher code flag. AUC axis begins at 0.5.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.06,1,.92));fig.savefig(out/'predictive_performance.png',dpi=180);plt.close(fig)

names={'heading':'Markdown heading','preamble':'Opening preamble','followup_offer':'Follow-up offer','example_marker':'Example marker','uncertainty':'Uncertainty marker','number':'Numeric string','list':'List marker','code_fence':'Code fence'}
fig,axes=plt.subplots(1,2,figsize=(11,5.4),sharey=True)
order=list(names)
for ax,k,lab in zip(axes,['decisive','reject'],['Odds of winning','Odds of both answers rejected']):
    terms={t['term']:t for t in r['analyses'][k]['models']['full']['terms']}
    ts=[terms[t+('_mean' if k=='reject' else '')] for t in order]
    for i,t in enumerate(ts):
        v=t['odds_ratio'];lo=t['ci_low'];hi=t['ci_high'];ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color='#2f6675' if t.get('q_approx',1)<.05 else '#8795a0',capsize=3)
    ax.axvline(1,color='#666',ls='--');ax.set_xscale('log');ax.set_xlim(.4,2.5);ax.set_xticks([.5,.75,1,1.5,2],labels=['0.5','0.75','1','1.5','2'])
    ax.minorticks_off()
    ax.set_title(lab,fontweight='bold',fontsize=11);ax.grid(axis='x',alpha=.15);ax.spines[['top','right']].set_visible(False)
axes[0].set_yticks(range(len(order)),[names[t] for t in order]);axes[0].invert_yaxis()
fig.suptitle('Different associations for winning and avoiding rejection',fontweight='bold')
fig.text(.5,.02,'Exploratory adjusted odds ratios; approximate two-way cluster 95% intervals. Left: one answer has the marker, other does not.\nRight: both answers have the marker vs. neither (holding marker gap at zero). Not causal. Training data only.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.08,1,.93));fig.savefig(out/'marker_associations.png',dpi=180);plt.close(fig)
