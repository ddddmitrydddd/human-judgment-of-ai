"""Check the reported vote counts independently of the feature pipeline."""
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
import json
import numpy as np
root=Path(__file__).resolve().parent
rows=[]
for batch in pq.ParquetFile(root/'data/raw/pilot.parquet').iter_batches(batch_size=512,columns=['language','turn','anony','is_refusal','judge_hash','conversation_a','conversation_b','winner']):
    for r in batch.to_pylist():
        if (r['language'],r['turn'],r['anony'],r['is_refusal'])!=('English',1,True,False):continue
        a,b=r['conversation_a'],r['conversation_b']
        assert a[0]['content']==b[0]['content']
        rows.append((r['judge_hash'],' '.join(a[0]['content'].split()),r['winner']))
expected=json.loads((root/'outputs/discovery_step3/results.json').read_text())
assert Counter(t[2] for t in rows)==expected['all_outcomes']
judges=sorted(set(t[0] for t in rows))
rng=np.random.RandomState(309)
test_ids={judges[i] for i in rng.permutation(len(judges))[:int(np.ceil(len(judges)/4))]}
train=[r for r in rows if r[0] not in test_ids]
seen={r[1] for r in train}
test=[r for r in rows if r[0] in test_ids and r[1] not in seen]
for sample,k in [(train,'train'),(test,'test')]:
    ct=Counter(t[2] for t in sample)
    print(k,len(sample),ct)
    assert len(sample)==expected['split'][k+'_rows']
    assert ct['model_a']+ct['model_b']==expected['analyses']['decisive'][k+'_n']
    assert ct['tie (bothbad)']/len(sample)==expected['analyses']['reject'][k+'_positive_rate']
