"""Summarize frozen prompt-only review labels without exporting prompt text."""
import json
from pathlib import Path
from collections import Counter

def main():
    out=Path('outputs/prompt_step6')
    labels=json.loads((out/'review_labels.json').read_text())
    key=json.loads(Path('data/raw/prompt_step6/key.json').read_text())
    by={r['id']:r['task'] for r in key}
    assert len(labels)==len(by)==72 and {r['id'] for r in labels}==set(by)
    counts={}
    for r in labels:
        counts.setdefault(by[r['id']],Counter())[r['review_label']]+=1
    summary={'n':72,'reviewer':'single AI reviewer; prompt-only excerpt, no labels or outcome shown during individual coding; aggregate results already known','counts':{k:dict(v) for k,v in counts.items()},'limitations':'24 per classifier category; not prevalence or sensitivity, truncated excerpts, no independent human agreement; overlap with step 5 excluded by approximate excerpt prefix only.'}
    (out/'review_summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    main()
