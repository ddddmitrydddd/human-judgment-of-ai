"""Descriptive aggregation sensitivity only. Not causal, not formal cross-year test."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ORDER=['model_a','model_b','tie','both_bad']

def summarize(d,group,seed=211,rep=1000):
    d=d[[group,'winner']].copy();d.winner=d.winner.replace({'tie (bothbad)':'both_bad'})
    assert not d[group].isna().any() and set(d.winner)==set(ORDER)
    t=pd.crosstab(d[group],d.winner).reindex(columns=ORDER,fill_value=0).to_numpy(dtype=float)
    sizes=t.sum(axis=1); proportions=t/sizes[:,None]
    vote=t.sum(axis=0)/sizes.sum(); equal=proportions.mean(axis=0)
    rng=np.random.default_rng(seed); boot=np.empty((rep,2,4))
    for i in range(rep):
        ix=rng.integers(0,len(t),size=len(t)); boot[i,0]=t[ix].sum(axis=0)/sizes[ix].sum();boot[i,1]=proportions[ix].mean(axis=0)
    def row(vals,b):
        return {k:{'percent':100*float(v),'ci95_cluster_bootstrap':[100*float(x) for x in np.quantile(b[:,j],[.025,.975])]} for j,(k,v) in enumerate(zip(ORDER,vals))}
    return {'n':len(d),'groups':len(t),'bootstrap_reps':rep,'vote_weighted':row(vote,boot[:,0]),'equal_group_weight':row(equal,boot[:,1]),'difference_equal_minus_vote_percentage_points':{k:100*float(a-b) for k,a,b in zip(ORDER,equal,vote)}}

if __name__=='__main__':
    out=Path('outputs/audit_step2');out.mkdir(parents=True,exist_ok=True)
    a=pq.read_table('data/raw/pilot.parquet',columns=['judge_hash','winner']).to_pandas()
    paths=sorted(Path('data/raw/arena2025').glob('*.parquet'));assert len(paths)==7
    b=pd.concat([pq.read_table(p,columns=['evaluation_session_id','evaluation_order','winner','language']).to_pandas() for p in paths],ignore_index=True)
    g=b.groupby('evaluation_session_id').evaluation_order.agg(['min','max','size','nunique']);valid=g[(g['min']==1)&(g['max']==g['nunique'])&(g['size']==g['nunique'])&(g['size']>=2)].index
    s=b[b.evaluation_session_id.isin(valid)].sort_values(['evaluation_session_id','evaluation_order']); previous=s.groupby('evaluation_session_id').language.shift(); later=s.evaluation_order.gt(1)
    support={'multirow_contiguous_sessions':len(valid),'observed_adjacent_transitions':int(later.sum()),'both_adjacent_rows_english':int((later & s.language.eq('en') & previous.eq('en')).sum()),'sessions_with_at_least_one_english_adjacent_pair':int(s.loc[later & s.language.eq('en') & previous.eq('en'),'evaluation_session_id'].nunique())}
    r={'2024':summarize(a,'judge_hash'),'2025':summarize(b,'evaluation_session_id'),'2025_sequence_language_support':support,'interpretation':'2024 grouping is anonymized judge hash, 2025 grouping is evaluation session, not person. Bootstrap uncertainty assumes groups approximately independent; intervals are not population-representative and cross-year differences are not causal. This is a corpus aggregation sensitivity audit, not new vote-feature hypothesis testing.'}
    (out/'weighting_sensitivity.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
