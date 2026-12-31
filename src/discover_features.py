"""2024 exploratory analysis; 2025 outcomes untouched. No raw content/IDs exported."""
from pathlib import Path
from collections import Counter
import hashlib, json, math, re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from scipy.stats import norm
from src.pilot import cue

ROOT=Path('outputs/discovery_step3')
TOKEN=re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+(?:\.\d+)?")
PATTERNS={
 'heading':re.compile(r'^\s*#{1,6}\s+\S',re.M),
 'list':re.compile(r'^\s*(?:[-*+]\s+|\d+[.)]\s+)\S',re.M),
 'uncertainty':re.compile(r"\b(?:i(?:'m| am) not sure|i (?:cannot|can't) (?:verify|confirm|determine)|it(?:'s| is) unclear|i don(?:'t| not) know|uncertain|possibly|might be|may be)\b",re.I),
 'preamble':re.compile(r"^\s*(?:sure[!,. :]|certainly[!,. :]|of course[!,. :]|absolutely[!,. :]|here(?:'s| is| are)\b|great question\b)",re.I),
 'followup_offer':re.compile(r"\b(?:let me know|would you like me|if you(?:'d| would) like|feel free to (?:ask|reach out))\b",re.I),
 'example_marker':re.compile(r"\b(?:for example|for instance|e\.g\.)",re.I),
 'number':re.compile(r"\b\d+(?:\.\d+)?\b"),
 'code_fence':re.compile(r"```"),
}
# Note: lexical markers are not measures of cognitive constructs or truth.
FEATURES=['length','heading','list','uncertainty','preamble','followup_offer','example_marker','number','code_fence','prompt_coverage','bigram_repeat']
def tokens(t):return TOKEN.findall(t.lower())
def content_words(t):return {w for w in tokens(t) if len(w)>2 and w not in ENGLISH_STOP_WORDS and w.isalpha()}
def feats(s,pt):
    ts=tokens(s)
    bigrams=list(zip(ts,ts[1:]))
    d={k:int(bool(p.search(s))) for k,p in PATTERNS.items()}
    d.update(length=math.log2(max(1,len(ts))),prompt_coverage=len(pt.intersection(ts))/max(1,len(pt))*10,
             bigram_repeat=(1-len(set(bigrams))/max(1,len(bigrams)))*10 if bigrams else 0.)
    return d

def extract():
    rows=[]; flow=Counter()
    cols=['question_id','model_a','model_b','winner','conversation_a','conversation_b','turn','anony','language','is_code','is_refusal','judge_hash']
    for batch in pq.ParquetFile('data/raw/pilot.parquet').iter_batches(batch_size=512,columns=cols):
      for r in batch.to_pylist():
        flow['all']+=1
        if r['language']!='English' or r['anony'] is not True or r['turn']!=1:continue
        flow['english_anonymous_single_turn']+=1
        a,b=r['conversation_a'],r['conversation_b']
        if not a or not b or [m['role'] for m in a]!=['user','assistant'] or [m['role'] for m in b]!=['user','assistant']:continue
        p,x,y=a[0]['content'],a[1]['content'],b[1]['content']
        if not all(isinstance(t,str) and t.strip() for t in [p,x,y]) or p!=b[0]['content']:continue
        if not r['judge_hash'] or not r['model_a'] or not r['model_b']:continue
        if r['winner'] not in ['model_a','model_b','tie','tie (bothbad)']:continue
        # Exclude publisher refusal flag to match primary nonrefusal discovery scope; record exclusions.
        flow['valid_all_outcomes']+=1
        if r['is_refusal'] is not False:continue
        pt=content_words(p);fa,fb=feats(x,pt),feats(y,pt)
        d={'judge':r['judge_hash'],'prompt':hashlib.sha256(' '.join(p.split()).encode()).hexdigest(),
           'a':r['model_a'],'b':r['model_b'],'winner':r['winner'],'code':bool(r['is_code']),'cue':cue(p),
           'prompt_length':math.log2(max(1,len(tokens(p))))}
        for k in FEATURES:d[k+'_a']=fa[k];d[k+'_b']=fb[k]
        rows.append(d);flow['nonrefusal_valid']+=1
    return pd.DataFrame(rows),dict(flow)

def design(r,mode,target):
    d={}
    for m,s in [(r.a,1),(r.b, -1 if target=='decisive' else 1)]:
        d['model:'+m]=d.get('model:'+m,0)+s
    if target=='reject':
        d['code']=int(r.code);d['prompt_length']=r.prompt_length
    for k in (FEATURES[:1] if mode=='length' else FEATURES if mode=='full' else []):
        a,b=r[k+'_a'],r[k+'_b']
        if target=='decisive':d[k]=a-b
        else:d[k+'_mean']=(a+b)/2;d[k+'_gap']=abs(a-b)
    return d

def fit_split(d,train,test,target):
    data=d.iloc[train]; dt=d.iloc[test]; y=data.y.to_numpy();yt=dt.y.to_numpy()
    results={}; preds={}
    for mode in ['baseline','length','full']:
        v=DictVectorizer();x=v.fit_transform([design(r,mode,target) for _,r in data.iterrows()]);xt=v.transform([design(r,mode,target) for _,r in dt.iterrows()])
        m=LogisticRegression(max_iter=1500,C=1).fit(x,y); p=m.predict_proba(xt)[:,1]
        preds[mode]=p
        results[mode]={'log_loss':float(log_loss(yt,p)),'auc':float(roc_auc_score(yt,p))}
        if mode=='full':
            # Approximate two-way cluster-robust sandwich covariance for ridge logit.
            # Intercept unpenalized. Cluster by judge and prompt, subtract intersections.
            z=np.column_stack([np.ones(len(y)),x.toarray()]);ph=m.predict_proba(x)[:,1]
            weights=ph*(1-ph); bread=np.linalg.pinv(z.T@(z*weights[:,None])+np.diag([0]+[1.]*(z.shape[1]-1)))
            scores=z*(y-ph)[:,None]
            def meat(keys):
                ix,_=pd.factorize(keys,sort=False); sums=np.zeros((ix.max()+1,z.shape[1])); np.add.at(sums,ix,scores)
                return sums.T@sums
            cov=bread@(meat(data.judge)+meat(data.prompt)-meat(pd.MultiIndex.from_frame(data[['judge','prompt']])))@bread
            terms=[]
            for j,(k,b) in enumerate(zip(v.get_feature_names_out(),m.coef_[0]),1):
                if k.startswith('model:'):continue
                var=float(cov[j,j]); se=math.sqrt(var) if var>0 else None
                terms.append({'term':k,'coefficient':float(b),'odds_ratio':math.exp(b),'ci_low':math.exp(b-1.96*se) if se else None,'ci_high':math.exp(b+1.96*se) if se else None,'p_approx':float(2*norm.sf(abs(b/se))) if se else None})
            # BH per outcome model.
            valid=sorted([t for t in terms if t['p_approx'] is not None],key=lambda t:t['p_approx'])
            q=1.
            for rank,t in reversed(list(enumerate(valid,1))):
                q=min(q,t['p_approx']*len(valid)/rank);t['q_approx']=q
            results[mode]['terms']=terms
    # Paired out-of-sample incremental log-loss; bootstrap by judge.
    rng=np.random.default_rng(817)
    def loss(p):return -(yt*np.log(np.clip(p,1e-12,1))+(1-yt)*np.log(np.clip(1-p,1e-12,1)))
    improve=loss(preds['length'])-loss(preds['full'])
    tmp=pd.DataFrame({'judge':dt.judge.to_numpy(),'diff':improve}).groupby('judge').agg(['sum','size']).to_numpy()
    boots=[]
    for _ in range(1500):
        ix=rng.integers(0,len(tmp),len(tmp)); boots.append(tmp[ix,0].sum()/tmp[ix,1].sum())
    results['full_vs_length_heldout']={'log_loss_reduction':float(improve.mean()),'judge_bootstrap_ci95':[float(x) for x in np.quantile(boots,[.025,.975])]}
    return results

def main():
    ROOT.mkdir(parents=True,exist_ok=True);d,flow=extract()
    # Split before exploring new feature-outcome associations, then remove any test prompt
    # seen in training. Split selection doesn't use outcome.
    tr,te0=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=309).split(d,groups=d.judge))
    train=d.iloc[tr].copy(); test0=d.iloc[te0].copy(); test=test0[~test0.prompt.isin(train.prompt)].copy()
    assert not set(train.judge)&set(test.judge) and not set(train.prompt)&set(test.prompt)
    result={'flow':flow,'all_outcomes':d.winner.value_counts().to_dict(),'split':{'train_rows':len(train),'test_before_prompt_filter':len(test0),'test_rows':len(test),'train_judges':train.judge.nunique(),'test_judges':test.judge.nunique(),'test_prompt_groups':test.prompt.nunique()},'analyses':{}}
    for target in ['decisive','reject']:
        if target=='decisive':
            a=train[train.winner.isin(['model_a','model_b'])].copy();b=test[test.winner.isin(['model_a','model_b'])].copy();a['y']=(a.winner=='model_a').astype(int);b['y']=(b.winner=='model_a').astype(int)
        else:
            a=train.copy();b=test.copy();a['y']=(a.winner=='tie (bothbad)').astype(int);b['y']=(b.winner=='tie (bothbad)').astype(int)
        n=len(a);e=pd.concat([a,b],ignore_index=True)
        res=fit_split(e,np.arange(n),np.arange(n,len(e)),target)
        result['analyses'][target]={'train_n':n,'test_n':len(b),'train_positive_rate':float(a.y.mean()),'test_positive_rate':float(b.y.mean()),'models':res}
        print(target,n,len(b),res['baseline'],res['length'],{k:v for k,v in res['full'].items() if k!='terms'},flush=True)
    # Descriptive rates by task proxy and unequal presence of each binary marker.
    rows=[]
    for g,sub in [('all',train),('publisher_code',train[train.code]),('publisher_noncode',train[~train.code])]:
      sub=sub[sub.winner.isin(['model_a','model_b'])]
      for k in PATTERNS:
        ss=sub[sub[k+'_a']!=sub[k+'_b']]
        win=((ss[k+'_a']>ss[k+'_b'])==(ss.winner=='model_a'))
        rows.append({'group':g,'marker':k,'n':len(ss),'marker_win_pct':float(100*win.mean()) if len(ss) else None})
    pd.DataFrame(rows).to_csv(ROOT/'marker_discordance.csv',index=False)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2));print('done',result['split'],flush=True)
if __name__=='__main__':main()
