from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
out=Path('outputs/robustness_step4')
r=json.loads((out/'results.json').read_text())['specs']
fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
labels=['Terminal offer','Other offer','Example marker (outside fences)','Repeated bigrams (10 points)']
terms=['offer_terminal','offer_other','example_prose','repeat_prose']
for ax,target in zip(axes,['decisive','reject']):
    a=r[target+'_refined_pair']['terms']
    for j,g in enumerate(['noncode','code']):
        lookup={(t['term'],t['group']):t for t in a}
        for i,f in enumerate(terms):
            t=lookup[(f+('_mean' if target=='reject' else ''),g)]
            if t['lo'] is None:continue
            ax.errorbar(t['OR'],i+(-.12 if j==0 else .12),xerr=[[t['OR']-t['lo']],[t['hi']-t['OR']]],fmt='o',capsize=3,color=['#276e83','#b16e4e'][j],label=g if i==0 else None)
    ax.axvline(1,c='#777',ls='--');ax.set_xscale('log');ax.minorticks_off();ax.set_xticks([.25,.5,1,2,4],labels=['0.25','0.5','1','2','4']);ax.set_title('Decisive win odds' if target=='decisive' else 'Dual-rejection odds',fontweight='bold')
    ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,loc='best')
axes[0].set_yticks(range(len(labels)),labels);axes[0].invert_yaxis()
fig.suptitle('Do linguistic associations differ for code-labeled requests?',fontweight='bold')
fig.text(.5,.015,'Discovery-only estimates, regularized exact model-pair controls, approximate two-way clustered 95% intervals.\nPublisher code flag; not independently validated. Right: both-present vs neither (binary markers), or average repetition at fixed gap.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.075,1,.91));fig.savefig(out/'task_associations.png',dpi=180);plt.close(fig)
