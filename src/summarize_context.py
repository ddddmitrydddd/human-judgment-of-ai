"""Summarize the single-reviewer, stratified, vote-blind contextual audit."""
import json,math
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
OUT=Path('outputs/context_step5')
ANNOT=OUT/'annotations.json'
def wilson(k,n,z=1.96):
    p=k/n;den=1+z*z/n;center=(p+z*z/(2*n))/den
    delta=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [center-delta,center+delta]
def main():
    d=pd.DataFrame(json.loads(ANNOT.read_text()))
    rows=[]
    for kind in ['offer','example']:
      for group in ['positive','near_negative','random_negative']:
        for code in ['all',False,True]:
          s=d[d.kind.eq(kind)&d.stratum.eq(group)]
          if code!='all':s=s[s.code.eq(code)]
          labels=s.annotation.value_counts().to_dict()
          yes=sum(labels.get(k,0) for k in (['generic','specific','deferred'] if kind=='offer' else ['yes']))
          rows.append({'kind':kind,'stratum':group,'publisher_code':code,'n':len(s),'visible_target':yes,'fraction':yes/len(s),'wilson95_descriptive':wilson(yes,len(s)),'labels':labels})
    task=d.groupby('code').actual_task.value_counts().unstack(fill_value=0)
    summary={'n':len(d),'method':'one AI reviewer, outcome/model/publisher-label masked; stratified enriched sample, excerpts only; no sampling weights; no independent reliability estimate','marker_counts':rows,'task_label_counts':{str(k):{str(c):int(v) for c,v in r.items()} for k,r in task.iterrows()}}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4.7))
    for ax,kind,title in zip(axes,['offer','example'],['Closing offer','Example']):
        s=[r for r in rows if r['kind']==kind and r['publisher_code']=='all']
        yes=[r['visible_target'] for r in s];n=[r['n'] for r in s]
        ax.bar(range(3),[100*y/t for y,t in zip(yes,n)],color=['#32778a','#9aaeb9','#c7cdd2'])
        for i,(y,t) in enumerate(zip(yes,n)):ax.text(i,100*y/t+3,f'{y}/{t}',ha='center',fontweight='bold')
        ax.set_ylim(0,112);ax.set_xticks(range(3),['Marker\npositive','Alternate-phrase\nnegative','Other\nnegative'])
        ax.set_title(title,fontweight='bold');ax.set_ylabel('Target visible in excerpt (%)');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    fig.suptitle('Context review: marker presence is not construct coverage',fontweight='bold')
    fig.text(.5,.02,'Single AI reviewer, vote-blind enriched sample; negatives are not population representative. Uncertain examples counted as not visible.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,.91));fig.savefig(OUT/'context_audit.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
