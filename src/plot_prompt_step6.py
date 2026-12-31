import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
out=Path('outputs/prompt_step6');r=json.loads((out/'results.json').read_text())
fig,ax=plt.subplots(figsize=(9,4.7))
keys=['decisive','reject','reject'];terms=['offer_terminal','example_prose_mean','repeat_prose_mean']
labels=['Closing offer: decisive win','Example marker: dual rejection','Repetition: dual rejection']
for i,(target,term) in enumerate(zip(keys,terms)):
    for j,(key,label,col) in enumerate([('publisher_restricted','Publisher label, same rows','#89939c'),('prompt_vote','Prompt cue, same rows','#276e83'),('prompt_judge','Prompt cue, equal judge weight','#b16e4e'),('prompt_prompt','Prompt cue, equal prompt weight','#7e6598')]):
        t=next(x for x in r['specs'][target+'_'+key]['terms'] if x['term']==term and x['group']=='interaction')
        if t['lo'] is None:continue
        ax.errorbar(t['OR'],i+(j-1.5)*.13,xerr=[[t['OR']-t['lo']],[t['hi']-t['OR']]],fmt='o',capsize=3,color=col,label=label if i==0 else None)
ax.axvline(1,color='#666',ls='--');ax.set_xscale('log');ax.minorticks_off();ax.set_yticks(range(3),labels);ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
ax.set_xlabel('Interaction odds ratio (code-to-residual ratio)')
ax.legend(frameon=False,loc='best',fontsize=8)
fig.suptitle('Does task heterogeneity depend on the classification?',fontweight='bold')
fig.text(.5,.015,'Discovery estimates only; approximate two-way cluster 95% intervals; ambiguous technical prompts excluded.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.06,1,.92));fig.savefig(out/'classification_sensitivity.png',dpi=180);plt.close(fig)
