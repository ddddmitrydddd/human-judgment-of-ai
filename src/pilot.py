"""Exploratory secondary dataset audit; no raw text is exported."""
import argparse, collections, hashlib, json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import log_loss, roc_auc_score

BREVITY = re.compile(r'\b(?:be (?:very )?(?:brief|concise|short|succinct)|(?:keep|make) (?:it|your (?:answer|response)) (?:very )?(?:short|brief|concise)|(?:briefly|concisely|succinctly) (?:explain|describe|summari[sz]e|answer|tell)|(?:one|two|three|1|2|3) sentences?\b|in (?:a few|one|two|three) words|(?:short|brief|concise) (?:answer|response|summary))\b', re.I)
DETAIL = re.compile(r'\b(?:in (?:great |full |more )?detail|(?:detailed|comprehensive|thorough) (?:answer|response|explanation|analysis|description)|explain (?:it )?(?:thoroughly|fully)|step[- ]by[- ]step)\b', re.I)

def cue(s):
    b,d=bool(BREVITY.search(s)),bool(DETAIL.search(s))
    return 'mixed' if b and d else 'brevity' if b else 'detail' if d else 'neither'

def main(path, out):
    out.mkdir(parents=True,exist_ok=True)
    p=pq.ParquetFile(path)
    flow=collections.Counter(); votes=collections.Counter(); data=[]; seen=set()
    for batch in p.iter_batches(batch_size=1024,columns=['question_id','model_a','model_b','winner','conversation_a','conversation_b','turn','anony','language','is_code','is_refusal','judge_hash']):
      for r in batch.to_pylist():
        flow['all']+=1; votes[str(r['winner'])]+=1
        if r['question_id'] in seen: continue
        seen.add(r['question_id']); flow['unique_question_id']+=1
        if r['language']!='English': continue
        flow['english']+=1
        if r['anony'] is not True: continue
        flow['anonymous']+=1
        if r['turn']!=1: continue
        flow['single_turn']+=1
        if r['is_refusal'] is not False: continue
        flow['nonrefusal']+=1
        a,b=r['conversation_a'],r['conversation_b']
        if not a or not b or len(a)!=2 or len(b)!=2 or [m['role'] for m in a]!=['user','assistant'] or [m['role'] for m in b]!=['user','assistant']: continue
        prompt=a[0]['content']; ta,tb=a[1]['num_tokens'],b[1]['num_tokens']
        if not isinstance(prompt,str) or not prompt.strip() or prompt!=b[0]['content'] or not ta or not tb or ta<1 or tb<1 or not a[1]['content'] or not b[1]['content']: continue
        flow['valid_pair']+=1
        if r['winner'] not in ['model_a','model_b']: continue
        flow['decisive']+=1
        if not r['judge_hash'] or not r['model_a'] or not r['model_b']: continue
        flow['complete']+=1
        data.append({'cue':cue(prompt),'tokens_a':ta,'tokens_b':tb,'diff':math.log2(ta/tb),'prompt_tokens':a[0]['num_tokens'] or 0,'y':int(r['winner']=='model_a'),'a':r['model_a'],'b':r['model_b'],'judge':r['judge_hash'],'code':bool(r['is_code'])})
    df=pd.DataFrame(data)
    rows=[]
    for k,g in df.groupby('cue'):
        unequal=g[g['diff']!=0]; longer=(unequal['diff']>0)==(unequal['y']==1)
        rows.append(dict(cue=k,n=len(g),judges=g.judge.nunique(),unequal_n=len(unequal),longer_win_n=int(longer.sum()),longer_win_pct=round(100*longer.mean(),2),median_prompt_tokens=float(g.prompt_tokens.median())))
    pd.DataFrame(rows).to_csv(out/'descriptive.csv',index=False)
    # Exclude mixed cues; train/test by judge, model identity effects as signed one-hot.
    d=df[df.cue!='mixed'].reset_index(drop=True)
    def design(r, mode):
        x={}
        for m,s in [(r.a,1),(r.b,-1)]: x['model:'+m]=x.get('model:'+m,0)+s
        if mode!='model_only': x['log2_length_ratio']=r['diff']
        if mode=='interaction':
            for c in ('brevity','detail'): x['length_x_'+c]=r['diff']*int(r.cue==c)
            x['length_x_code']=r['diff']*int(r.code)
            x['length_x_prompt']=r['diff']*(math.log2(1+r.prompt_tokens)-5)
        return x
    train,test=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(d,groups=d.judge))
    results={}
    for mode in ('model_only','length','interaction'):
        v=DictVectorizer(); X=v.fit_transform([design(r,mode) for _,r in d.iloc[train].iterrows()]); Xt=v.transform([design(r,mode) for _,r in d.iloc[test].iterrows()]); m=LogisticRegression(max_iter=1000,C=1).fit(X,d.y.iloc[train]); pr=m.predict_proba(Xt)[:,1]
        results[mode]={'test_log_loss':float(log_loss(d.y.iloc[test],pr)),'test_auc':float(roc_auc_score(d.y.iloc[test],pr)),'length_terms':{k:float(c) for k,c in zip(v.get_feature_names_out(),m.coef_[0]) if not k.startswith('model:')}}
    status={'input_sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),'schema_names':p.schema_arrow.names,'flow':dict(flow),'all_votes':dict(votes),'split':{'train_n':len(train),'test_n':len(test),'train_judges':d.iloc[train].judge.nunique(),'test_judges':d.iloc[test].judge.nunique()},'models':results}
    (out/'audit.json').write_text(json.dumps(status,indent=2)); print(json.dumps(status,indent=2)); print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('path',type=Path); ap.add_argument('--out',type=Path,default=Path('outputs')); args=ap.parse_args(); main(args.path,args.out)
