"""Data provenance and structural audit. No new preference-feature analyses.
Raw text, prompts and IDs never exported; only aggregate counts, file hashes and schemas.
"""
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, math
import pandas as pd
import pyarrow.parquet as pq


def hashfile(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def hist(x):
    return {str(k):int(v) for k,v in x.value_counts(dropna=False).items()}

def group_stats(s):
    x=s.dropna().value_counts()
    return {'groups':int(len(x)),'rows_nonmissing':int(x.sum()),'missing_rows':int(s.isna().sum()),'singleton_groups':int((x==1).sum()),'groups_2plus':int((x>=2).sum()),'groups_5plus':int((x>=5).sum()),'groups_10plus':int((x>=10).sum()),'max_rows_per_group':int(x.max()) if len(x) else 0,'rows_in_repeated_groups':int(x[x>=2].sum())}

def read_meta(paths, cols):
    frames=[]; files=[]
    for path in paths:
        p=pq.ParquetFile(path)
        absent=set(cols)-set(p.schema_arrow.names)
        if absent: raise ValueError(f'{path.name}: missing {absent}')
        files.append({'filename':path.name,'bytes':path.stat().st_size,'sha256':hashfile(path),'rows':p.metadata.num_rows,'schema':str(p.schema_arrow)})
        frames.append(p.read(columns=cols).to_pandas())
    return pd.concat(frames,ignore_index=True),files

def common(df, idcol, timecol, time_seconds=False):
    times=pd.to_datetime(df[timecol],unit='s' if time_seconds else None,utc=True,errors='coerce')
    pairs=Counter(tuple(sorted((str(a),str(b)))) for a,b in zip(df.model_a,df.model_b) if pd.notna(a) and pd.notna(b))
    langs=df.language.fillna('MISSING').astype(str)
    return {'rows':int(len(df)),'unique_ids':int(df[idcol].nunique()),'duplicate_id_rows':int(df[idcol].duplicated().sum()),'missing_ids':int(df[idcol].isna().sum()),'field_nulls':{k:int(v) for k,v in df.isna().sum().items()},'votes':hist(df.winner),'models':int(pd.concat([df.model_a,df.model_b]).nunique()),'unordered_model_pairs':len(pairs),'pairs_with_20plus':sum(v>=20 for v in pairs.values()),'pairs_with_100plus':sum(v>=100 for v in pairs.values()),'same_model_rows':int((df.model_a==df.model_b).sum()),'languages':int(df.language.nunique()),'english_rows':int(langs.str.lower().isin(['english','en']).sum()),'top_languages':dict(list(hist(langs).items())[:10]),'min_timestamp_utc':str(times.min()),'max_timestamp_utc':str(times.max()),'bad_timestamp':int(times.isna().sum()),'monthly_rows':{str(k):int(v) for k,v in times.dt.strftime('%Y-%m').value_counts().sort_index().items()},'is_code':hist(df.is_code)}

def prompt_audit_2024(path):
    prompts=Counter(); missing=0; mismatches=0; single=0; malformed=0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512,columns=['conversation_a','conversation_b','turn']):
        for r in batch.to_pylist():
            a,b=r['conversation_a'],r['conversation_b']
            if not a or not b: malformed+=1; continue
            firsta,firstb=a[0],b[0]
            if not firsta or not firstb or firsta.get('role')!='user' or firstb.get('role')!='user': malformed+=1;continue
            p,q=firsta.get('content'),firstb.get('content')
            if not isinstance(p,str) or not p.strip() or not isinstance(q,str) or not q.strip(): missing+=1;continue
            if p!=q: mismatches+=1;continue
            if r['turn']==1:
                single+=1
                # Exact text equality after whitespace normalization; no hashes leave this function.
                prompts[hashlib.sha256(' '.join(p.split()).encode()).digest()]+=1
    return {'malformed_or_missing_conversation':malformed,'missing_first_user_text':missing,'first_prompt_mismatch':mismatches,'matched_single_turn_prompts':single,'unique_whitespace_normalized_single_turn_prompts':len(prompts),'single_turn_rows_in_repeated_prompt_groups':sum(v for v in prompts.values() if v>1),'maximum_prompt_group_size':max(prompts.values(),default=0)}

def audit24(p):
    df,files=read_meta([p],['question_id','model_a','model_b','winner','turn','anony','language','tstamp','is_code','is_refusal','judge_hash'])
    out=common(df,'question_id','tstamp',True);out.update({'files':files,'anonymous':hist(df.anony),'turn_counts':hist(df.turn),'is_refusal':hist(df.is_refusal),'judge_groups':group_stats(df.judge_hash),'prompt_integrity':prompt_audit_2024(p)});return out

def sessions(df):
    group='evaluation_session_id'; order='evaluation_order'
    s=df.loc[df[group].notna() & df[order].notna(),[group,order,'timestamp']].copy()
    s[order]=s[order].astype(int)
    g=s.groupby(group,sort=False)[order].agg(['size','min','max','nunique'])
    complete=(g['min']==1)&(g['max']==g['nunique'])&(g['size']==g['nunique'])
    dup=s.duplicated([group,order]).sum()
    ordered=s.sort_values([group,order]); time=pd.to_datetime(ordered.timestamp,utc=True,errors='coerce')
    nonmonotone=(time.groupby(ordered[group]).diff().dt.total_seconds()<0).sum()
    groups2=g[complete & (g['size']>=2)]
    result={'session_groups':group_stats(df[group]),'rows_with_missing_session_or_order':int(len(df)-len(s)),'rows_by_order':{str(k):int(v) for k,v in s[order].value_counts().sort_index().items()},'unique_session_order_pairs':int(len(s)-dup),'duplicate_session_order_rows':int(dup),'sessions_missing_order1':int((g['min']!=1).sum()),'sessions_with_internal_order_gaps':int(((g['max']-g['min']+1)>g['nunique']).sum()),'sessions_contiguous_from_1':int(complete.sum()),'multirow_sessions_contiguous_from_1':int(len(groups2)),'rows_in_contiguous_multirow_sessions':int(groups2['size'].sum()),'observed_adjacent_transitions_contiguous_sessions':int((groups2['size']-1).sum()),'nonmonotonic_timestamp_transitions':int(nonmonotone),'observed_session_length_distribution':{str(k):int(v) for k,v in g['size'].value_counts().sort_index().items()}}
    return result

def audit25(paths):
    df,files=read_meta(paths,['id','model_a','model_b','winner','evaluation_session_id','evaluation_order','language','is_code','timestamp'])
    out=common(df,'id','timestamp');out['files']=files;out['session_integrity']=sessions(df)
    t=pd.to_datetime(df.timestamp,utc=True,errors='coerce'); boundary=pd.Timestamp('2025-05-27',tz='UTC')
    out['calendar_UI_boundary_proxy']={k:{'rows':int(m.sum()),'order_gt1':int((m & (df.evaluation_order>1)).sum())} for k,m in [('before_2025_05_27',t<boundary),('on_or_after_2025_05_27',t>=boundary)]}
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--data24',type=Path,default=Path('data/raw/pilot.parquet'));ap.add_argument('--data25',type=Path,default=Path('data/raw/arena2025'));ap.add_argument('--only24',action='store_true');ap.add_argument('--out',type=Path,default=Path('outputs/audit_step2'));a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    o=audit24(a.data24); (a.out/'2024.json').write_text(json.dumps(o,indent=2)); print('2024',json.dumps({k:v for k,v in o.items() if k!='files'},indent=2),flush=True)
    if not a.only24:
        paths=sorted(a.data25.glob('train-*-of-00007.parquet'))
        if len(paths)!=7: raise RuntimeError(f'Need all 7 pinned shards; found {len(paths)}')
        o=audit25(paths); (a.out/'2025.json').write_text(json.dumps(o,indent=2));print('2025',json.dumps({k:v for k,v in o.items() if k!='files'},indent=2),flush=True)
