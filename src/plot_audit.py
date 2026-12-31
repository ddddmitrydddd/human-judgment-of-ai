"""Plot aggregate audit results (no raw conversations)."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

out=Path('outputs/audit_step2')
data=json.loads((out/'weighting_sensitivity.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(9.5,4.2),sharey=True)
for ax,year,group in zip(axes,['2024','2025'],['judge hash','session']):
    d=data[year]; x=np.arange(4); colors=['#38798a','#bb795d']
    for j,key in enumerate(['vote_weighted','equal_group_weight']):
        y=[d[key][k]['percent'] for k in ['model_a','model_b','tie','both_bad']]
        ax.bar(x+(j-.5)*.36,y,width=.34,color=colors[j],label=['Per vote',f'Equal {group} weight'][j])
    ax.set_title(f'{year}: {d["n"]:,} votes',loc='left',fontweight='bold')
    ax.set_xticks(x,['A wins','B wins','Tie','Both bad']);ax.set_ylim(0,42)
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.legend(frameon=False,fontsize=9)
    for s in ['top','right']:ax.spines[s].set_visible(False)
axes[0].set_ylabel('Share of outcomes (%)')
fig.suptitle('Does weighting each observed group equally change the result?',fontweight='bold',fontsize=13)
fig.text(.5,.02,'Judge hashes and evaluation sessions are different units; comparisons across years are descriptive.',ha='center',fontsize=8,color='#444444')
fig.tight_layout(rect=(0,.065,1,.93));fig.savefig(out/'weighting.png',dpi=180);plt.close(fig)
