"""Seeded, vote-blind contextual review sample. Text stays in private scratch.
Annotations are a single AI reviewer, not ground truth. Public outputs aggregate only.
"""
import hashlib,json,re
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from sklearn.model_selection import GroupShuffleSplit
from src.robustness_step4 import strip_code
from src.discover_features import PATTERNS
OUT=Path('outputs/context_step5');PRIVATE=Path('data/raw/context_step5')
ALT=re.compile(r"\b(?:if you (?:need|have|want)|happy to (?:help|provide|clarify)|ask me|don't hesitate|any (?:other|further) questions|need (?:more|further)|can (?:also|provide|help|assist)|would you prefer|anything else)\b",re.I)
ALT_EX=re.compile(r"(?i)\b(?:such as|e\.g\.|example[s]?:|imagine|consider the following|suppose|let's say|for instance)\b")
def scrub(t):
    t=re.sub(r'http[s]?://\S+','[URL]',t)
    t=re.sub(r'\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b','[EMAIL]',t)
    t=re.sub(r'\b(?:\+?\d[\s().-]*){9,}\d\b','[NUMBER]',t)
    return t
def excerpt(t,n=850):
    t=scrub(t)
    return t if len(t)<=n else t[:n//2]+' … [middle omitted] … '+t[-n//2:]
def flags(s):
    p=strip_code(s).strip()
    hits=list(PATTERNS['followup_offer'].finditer(p))
    terminal=any(m.start()>=.75*len(p) for m in hits)
    return terminal,bool(ALT.search(p[int(.65*len(p)):])),bool(PATTERNS['example_marker'].search(p)),bool(ALT_EX.search(p))
def main():
    OUT.mkdir(parents=True,exist_ok=True);PRIVATE.mkdir(parents=True,exist_ok=True)
    digest=hashlib.file_digest(open('data/raw/pilot.parquet','rb'),'sha256').hexdigest()
    assert digest==json.loads(Path('outputs/audit_step2/2024.json').read_text())['files'][0]['sha256']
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
        rows.append((r['judge_hash'],hashlib.sha256(' '.join(p.split()).encode()).hexdigest(),bool(r['is_code']),p,x,y))
    d=pd.DataFrame(rows,columns=['judge','prompt_hash','code','prompt','a','b'])
    tr,_=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=309).split(d,groups=d.judge));d=d.iloc[tr]
    assert len(d)==34436
    # random response side per pair, then sample distinct normalized prompts within feature groups
    rng=np.random.default_rng(5721)
    sides=rng.integers(0,2,len(d)); responses=[a if k==0 else b for a,b,k in zip(d.a,d.b,sides)]
    f=np.array([flags(s) for s in responses]);d=d.assign(response=responses,term=f[:,0],alt=f[:,1],ex=f[:,2],alt_ex=f[:,3])
    # Outcome never retained. Stratified samples, 12/stratum; negative enriched controls separate.
    picked=[];used=set()
    for kind,n in [('offer',12),('example',10)]:
      for code in [False,True]:
        for group in ['positive','near_negative','random_negative']:
          pos=d.term if kind=='offer' else d.ex; alt=d.alt if kind=='offer' else d.alt_ex
          m=pos if group=='positive' else (~pos&alt) if group=='near_negative' else (~pos&~alt)
          cand=d[d.code.eq(code)&m].iloc[rng.permutation(int((d.code.eq(code)&m).sum()))]
          ct=0
          for _,r in cand.iterrows():
            if r.prompt_hash in used:continue
            used.add(r.prompt_hash)
            picked.append({'kind':kind,'code':bool(code),'stratum':group,'prompt':r.prompt,'response':r.response})
            ct+=1
            if ct==n:break
          assert ct==n
    rng.shuffle(picked)
    # Mask strata, model, vote, code tags; private text not included in checkpoint.
    key=[];review=[]
    for i,r in enumerate(picked,1):
        uid=f'R{i:03d}'; key.append({'id':uid,'kind':r['kind'],'code':r['code'],'stratum':r['stratum']})
        p=excerpt(r['prompt'],450); s=strip_code(r['response']).strip()
        # offer: suffix only, example: explicit example span + context where feasible, otherwise excerpt.
        if r['kind']=='offer':
            q=scrub(s); response=q[-630:]; truncated=len(q)>630
        else:
            q=scrub(s); hits=list(PATTERNS['example_marker'].finditer(q)) or list(ALT_EX.finditer(q))
            if hits:
                i0=max(0,hits[0].start()-220);i1=min(len(q),hits[0].start()+570);response=q[i0:i1];truncated=i0>0 or i1<len(q)
            else:response=excerpt(q,790);truncated=len(q)>790
        review.append({'id':uid,'kind':r['kind'],'prompt':p,'response':response,'truncated':truncated})
    (PRIVATE/'key.json').write_text(json.dumps(key,indent=2));(PRIVATE/'review.json').write_text(json.dumps(review,indent=2))
    print('review records:',len(review),'offer',sum(r['kind']=='offer' for r in review),'example',sum(r['kind']=='example' for r in review))
if __name__=='__main__':main()
