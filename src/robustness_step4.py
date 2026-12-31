"""Discovery-only robustness: task heterogeneity, pair controls, code-stripped markers.
No raw text or per-row identifiers exported. 2025 not accessed.
"""
import hashlib,json,math,re
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from src.discover_features import FEATURES,PATTERNS,feats,tokens,content_words

OUT=Path('outputs/robustness_step4')
FENCE=re.compile(r'```[^\n]*\n[\s\S]*?(?:```|\Z)')
REQUEST_EXAMPLE=re.compile(r'\b(?:examples?|for instance|e\.g\.)\b',re.I)
FOCAL=['followup_offer','example_marker','bigram_repeat']
NEW=['offer_terminal','offer_other','example_prose','repeat_prose']
def strip_code(s):return FENCE.sub(' ',s)
def extra(s,pt):
    prose=strip_code(s).strip()
    hits=list(PATTERNS['followup_offer'].finditer(prose))
    terminal=any(m.start()>=.75*len(prose) for m in hits)
    return {'offer_terminal':int(terminal),'offer_other':int(bool(hits) and not terminal),
            'example_prose':int(bool(PATTERNS['example_marker'].search(prose))),
            'repeat_prose':feats(prose,pt)['bigram_repeat']}
def extract(prompt_classifier=None):
    rows=[]
    cols=['model_a','model_b','winner','conversation_a','conversation_b','turn','anony','language','is_code','is_refusal','judge_hash']
    for batch in pq.ParquetFile('data/raw/pilot.parquet').iter_batches(batch_size=512,columns=cols):
      for r in batch.to_pylist():
        if r['language']!='English' or r['anony'] is not True or r['turn']!=1 or r['is_refusal'] is not False:continue
        a,b=r['conversation_a'],r['conversation_b']
        if not a or not b or [m['role'] for m in a]!=['user','assistant'] or [m['role'] for m in b]!=['user','assistant']:continue
        p,x,y=a[0]['content'],a[1]['content'],b[1]['content']
        if not all(isinstance(t,str) and t.strip() for t in [p,x,y]) or p!=b[0]['content']:continue
        if not r['judge_hash'] or not r['model_a'] or not r['model_b'] or r['winner'] not in ['model_a','model_b','tie','tie (bothbad)']:continue
        pt=content_words(p);fa,fb=feats(x,pt)|extra(x,pt),feats(y,pt)|extra(y,pt)
        d={'judge':r['judge_hash'],'prompt':hashlib.sha256(' '.join(p.split()).encode()).hexdigest(),
           'a':r['model_a'],'b':r['model_b'],'winner':r['winner'],'code':bool(r['is_code']),
           'prompt_length':math.log2(max(1,len(tokens(p)))),'example_request':int(bool(REQUEST_EXAMPLE.search(p)))}
        if prompt_classifier is not None:d.update(prompt_classifier(p))
        for k in FEATURES+NEW:d[k+'_a']=fa[k];d[k+'_b']=fb[k]
        rows.append(d)
    return pd.DataFrame(rows)

def matrix(d,target,refined,pair):
    features=[k for k in FEATURES if not refined or k not in FOCAL]+(NEW if refined else [])
    z={}; focal=NEW if refined else FOCAL
    for f in features:
        a,b=d[f+'_a'].to_numpy(),d[f+'_b'].to_numpy()
        if target=='decisive':z[f]=a-b
        else:z[f+'_mean']=(a+b)/2;z[f+'_gap']=abs(a-b)
    if target=='reject':
        z.update(code=d.code.astype(int),prompt_length=d.prompt_length,example_request=d.example_request)
    # Interactions with publisher code flag; allow focal associations to differ.
    fn=[k for k in z if k in focal or k.removesuffix('_mean').removesuffix('_gap') in focal]
    for k in fn:z[k+'*code']=z[k]*d.code.to_numpy()
    numeric=pd.DataFrame(z,index=d.index)
    if pair:
        canonical=[tuple(sorted((a,b))) for a,b in zip(d.a,d.b)]
        ix,labels=pd.factorize(pd.Series(canonical),sort=True)
        sign=np.where(d.a<=d.b,1.,-1.) if target=='decisive' else np.ones(len(d))
        same=d.a.eq(d.b)
        if target=='decisive':sign[same]=0.
        mx=sparse.csr_matrix((sign,(np.arange(len(d)),ix)),shape=(len(d),len(labels)))
    else:
        labels=sorted(set(d.a)|set(d.b)); lookup={v:i for i,v in enumerate(labels)}
        rr=np.tile(np.arange(len(d)),2);cc=[lookup[v] for v in d.a]+[lookup[v] for v in d.b]
        vv=np.r_[np.ones(len(d)),np.ones(len(d))*(-1 if target=='decisive' else 1)]
        mx=sparse.csr_matrix((vv,(rr,cc)),shape=(len(d),len(labels)))
    return sparse.hstack([sparse.csr_matrix(numeric.to_numpy(dtype=float)),mx],format='csr'),list(numeric.columns),fn

def fit(d,target,refined,pair,weighting='vote'):
    x,names,fn=matrix(d,target,refined,pair);y=d.y.to_numpy()
    w=np.ones(len(d))
    if weighting=='judge':w=1/d.groupby('judge').judge.transform('size').to_numpy()
    if weighting=='prompt':w=1/d.groupby('prompt').prompt.transform('size').to_numpy()
    w=w/w.mean()
    m=LogisticRegression(C=1,max_iter=2000,tol=1e-7).fit(x,y,sample_weight=w)
    p=m.predict_proba(x)[:,1]
    # Ridge influence approximation for targeted contrasts; two-way cluster sandwich.
    z=sparse.hstack([np.ones((len(d),1)),x],format='csc')
    h=z.T@z.multiply((w*p*(1-p))[:,None])+sparse.diags(np.r_[0.,np.ones(x.shape[1])],format='csc')
    solve=splu(h.tocsc());beta=np.r_[m.intercept_,m.coef_[0]]
    keys=[pd.factorize(d.judge)[0],pd.factorize(d.prompt)[0],pd.factorize(pd.MultiIndex.from_frame(d[['judge','prompt']]))[0]]
    def var(s):return sum(sign*np.sum(np.bincount(k,weights=s)**2) for sign,k in zip([1,1,-1],keys))
    result=[]
    for f in fn:
        for typ in ['noncode','code','interaction']:
            c=np.zeros(len(beta))
            if typ!='interaction':c[names.index(f)+1]=1
            if typ!='noncode':c[names.index(f+'*code')+1]=1
            b=float(c@beta);v=var(np.asarray(z@solve.solve(c)).ravel()*w*(y-p))
            se=math.sqrt(v) if v>0 else None
            result.append(dict(term=f,group=typ,OR=math.exp(b),lo=math.exp(b-1.96*se) if se else None,hi=math.exp(b+1.96*se) if se else None,p=2*norm.sf(abs(b/se)) if se else None))
    return {'n':len(d),'n_code':int(d.code.sum()),'model_controls':'regularized exact unordered pair' if pair else 'regularized model identity','weighted_by':weighting,'converged':bool(m.n_iter_[0]<m.max_iter),'terms':result}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    digest=hashlib.file_digest(open('data/raw/pilot.parquet','rb'),'sha256').hexdigest()
    assert digest==json.loads(Path('outputs/audit_step2/2024.json').read_text())['files'][0]['sha256']
    d=extract();tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=309).split(d,groups=d.judge));d=d.iloc[tr].copy()
    assert len(d)==34436
    print('extracted discovery rows',len(d),flush=True)
    res={'source_sha256':digest,'train_rows':len(d),'specs':{},'support':{}}
    for target in ['decisive','reject']:
        s=d[d.winner.isin(['model_a','model_b'])].copy() if target=='decisive' else d.copy()
        s['y']=(s.winner==('model_a' if target=='decisive' else 'tie (bothbad)')).astype(int)
        for name,refined,pair,weight in [('original_marker_identity',False,False,'vote'),('original_marker_pair',False,True,'vote'),('refined_pair',True,True,'vote'),('refined_pair_judge',True,True,'judge'),('refined_pair_prompt',True,True,'prompt')]:
            v=fit(s,target,refined,pair,weight);res['specs'][target+'_'+name]=v
            print(target,name,v['converged'],flush=True)
        counts={}
        for g,t in [('code',s[s.code]),('noncode',s[~s.code])]:
            counts[g]={'rows':len(t),'example_request_marker':int(t.example_request.sum())}
            for k in FOCAL+NEW:
                a,b=t[k+'_a'],t[k+'_b']
                if k not in ['bigram_repeat','repeat_prose']:
                    counts[g][k]={'discordant':int((a!=b).sum()),'both_present':int(((a==1)&(b==1)).sum()),'neither':int(((a==0)&(b==0)).sum())}
        res['support'][target]=counts
        (OUT/'results.json').write_text(json.dumps(res,indent=2))
    print('done',flush=True)
if __name__=='__main__':main()
