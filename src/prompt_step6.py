"""Prompt-only task sensitivity, same 2024 discovery rows; no new holdout exposure."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from src.prompt_tasks import prompt_task,intent_cues,INTENTS
from src.robustness_step4 import extract,fit
from src.context_audit import excerpt
OUT=Path('outputs/prompt_step6')
def classifier(p):return {'prompt_task':prompt_task(p),'intents':intent_cues(p),'review_excerpt':excerpt(p,380)}
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    digest=hashlib.file_digest(open('data/raw/pilot.parquet','rb'),'sha256').hexdigest()
    assert digest==json.loads(Path('outputs/audit_step2/2024.json').read_text())['files'][0]['sha256']
    d=extract(classifier)
    tr,_=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=309).split(d,groups=d.judge));d=d.iloc[tr].copy()
    assert len(d)==34436
    # Fresh distinct-prompt sample: exclude previous Step 5 sampled prompt excerpts (approx via exact review excerpt prefix? reconstruct below).
    # Actual previous review prompts are available privately; exact 380-char excerpt of raw derived from step5's larger 450-char excerpt not equivalent.
    # Exclude based on normalized first 150 characters of scrubbed excerpts, including short strings.
    prev=json.loads(Path('data/raw/context_step5/review.json').read_text())
    prefix=lambda s:' '.join(s.split())[:150]
    excluded={prefix(r['prompt']) for r in prev}
    rng=np.random.default_rng(90231)
    picked=[];used=set()
    for g in ['explicit_code_cue','ambiguous_technical','no_code_cue']:
        s=d[d.prompt_task.eq(g)].drop_duplicates('prompt')
        s=s[~s.review_excerpt.map(prefix).isin(excluded)]
        for i in rng.permutation(len(s)):
            r=s.iloc[i]
            if r.prompt in used:continue
            picked.append({'task':g,'prompt':r.review_excerpt});used.add(r.prompt)
            if sum(x['task']==g for x in picked)==24:break
    rng.shuffle(picked)
    private=Path('data/raw/prompt_step6');private.mkdir(parents=True,exist_ok=True)
    key=[{'id':f'P{i+1:03}','task':r['task']} for i,r in enumerate(picked)]
    review=[{'id':f'P{i+1:03}','prompt':r['prompt']} for i,r in enumerate(picked)]
    (private/'key.json').write_text(json.dumps(key,indent=2));(private/'review.json').write_text(json.dumps(review,indent=2))
    print('fresh review ready',len(review),flush=True)
    d=d.drop(columns='review_excerpt')
    ctab=pd.crosstab(d.prompt_task,d.code)
    res={'source_sha256':digest,'train_rows':len(d),'task_counts':{k:int(v) for k,v in d.prompt_task.value_counts().items()},'cross_tab_publisher':{k:{str(c):int(v) for c,v in r.items()} for k,r in ctab.iterrows()},'specs':{},'support':{},'intent_descriptive':{}}
    # Strict explicit vs no-code-cue; discard ambiguous; compare publisher label on SAME restricted rows.
    for target in ['decisive','reject']:
        s=d[d.winner.isin(['model_a','model_b'])].copy() if target=='decisive' else d.copy()
        s['y']=(s.winner==('model_a' if target=='decisive' else 'tie (bothbad)')).astype(int)
        res['support'][target]={}
        for cat,t in s.groupby('prompt_task'):
            r={'rows':len(t),'outcomes':{str(k):int(v) for k,v in t.winner.value_counts().items()}}
            for k in ['offer_terminal','example_prose']:
                a,b=t[k+'_a'],t[k+'_b'];r[k]={'discordant':int((a!=b).sum()),'both_present':int(((a==1)&(b==1)).sum())}
            res['support'][target][cat]=r
        v=s[s.prompt_task.ne('ambiguous_technical')].copy()
        res['specs'][target+'_publisher_restricted']=fit(v,target,True,True)
        v['code']=v.prompt_task.eq('explicit_code_cue')
        for w in ['vote','judge','prompt']:
            res['specs'][target+'_prompt_'+w]=fit(v,target,True,True,w)
            print(target,w,flush=True)
        # Sensitivity include ambiguous in the residual category; not considered independent evidence.
        v=s.copy();v['code']=v.prompt_task.eq('explicit_code_cue')
        res['specs'][target+'_prompt_inclusive']=fit(v,target,True,True)
    # Nonexclusive broad request cue categories: simple outcome summaries, not adjusted effects.
    for k in INTENTS:
        s=d[d.intents.map(lambda x:k in x)]
        res['intent_descriptive'][k]={'rows':len(s),'both_bad_pct':100*s.winner.eq('tie (bothbad)').mean()}
    (OUT/'results.json').write_text(json.dumps(res,indent=2))
    print('done',flush=True)
if __name__=='__main__':main()
