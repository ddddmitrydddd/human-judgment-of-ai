"""Rebuild the paper's 2024 analyses in temporary storage and compare results."""
from pathlib import Path
import hashlib, json, math, os, shutil, subprocess, sys, tempfile
root=Path(__file__).resolve().parent
raw=root/'data/raw/pilot.parquet'
with raw.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest()!='d4c95e481b42920a19ff10eeaf1d81310b7feefb69433dffdb3af39c2c9291df':
        raise ValueError('Unexpected 2024 input')
def compare(a,b,where):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),where
        for k in a: compare(a[k],b[k],where+'/'+k)
    elif isinstance(a,list):
        assert len(a)==len(b),where
        for i,v in enumerate(a):compare(v,b[i],where+'/'+str(i))
    elif isinstance(a,float):assert math.isclose(a,b,rel_tol=1e-5,abs_tol=1e-7),where
    else:assert a==b,where
if not __debug__:raise ValueError('Run without -O')
with tempfile.TemporaryDirectory() as temp:
    d=Path(temp)
    for name in ['src','tests']:shutil.copytree(root/name,d/name)
    for name in ['context_step5/annotations.json','prompt_step6/review_labels.json']:
        dest=d/'outputs'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy(root/'outputs'/name,dest)
    (d/'data/raw').mkdir(parents=True)
    (d/'data/raw/pilot.parquet').symlink_to(raw)
    for cmd in ['-m unittest discover -s tests','src/audit_datasets.py --only24','-m src.discover_features','-m src.robustness_step4','-m src.context_audit','-m src.summarize_context','-m src.prompt_step6','-m src.summarize_prompt_step6']:
        subprocess.run([sys.executable,*cmd.split()],cwd=d,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg'))
    for name in ['audit_step2/2024.json','discovery_step3/results.json','robustness_step4/results.json','context_step5/summary.json','prompt_step6/results.json','prompt_step6/review_summary.json']:
        compare(json.loads((root/'outputs'/name).read_text()),json.loads((d/'outputs'/name).read_text()),name)
        print('Matched',name)
