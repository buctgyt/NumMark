"""Reusable explicit-constraint filtering of evaluated message configurations.

No embedding or inference. Unknown fields fail closed with a visible reason.
Objectives are losses (lower is better); retain all Pareto/non-dominated ties.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def choose(table,request):
    if request.get('function')!='message_recovery':
        raise ValueError('This selector requires message_recovery; use native verification for zero/presence methods')
    objectives=request.get('objectives',[])
    if not objectives or len(objectives)!=len(set(objectives)):
        raise ValueError('Provide unique lower-is-better objective columns')
    required=['dataset','block','method','input_sha256','input_shape','message_bits','BER_max','constraints_ok']+objectives
    missing=set(required)-set(table.columns)
    if missing:raise ValueError('Missing result columns: '+','.join(sorted(missing)))
    data=table[(table.dataset==request['dataset'])&(table.block.astype(str)==str(request['block']))].copy()
    if data.empty:raise ValueError('No evaluated configurations for this dataset/block')
    if data.method.duplicated().any():
        raise ValueError('Multiple configurations per method: select a fixed configuration table first')
    if data[['input_sha256','input_shape','message_bits']].drop_duplicates().shape[0]!=1:
        raise ValueError('Mixed input/message groups: select one comparison group first')
    reasons={}
    for i,r in data.iterrows():
        why=[]
        if r.message_bits!=request['message_bits']:why.append('message_bits_mismatch')
        if pd.isna(r.BER_max) or r.BER_max!=0:why.append('saved_recovery_not_zero_BER')
        if pd.isna(r.constraints_ok) or not isinstance(r.constraints_ok,(bool,np.bool_)) or not r.constraints_ok:why.append('constraints_failed_or_unknown')
        if request.get('candidate_methods') and r.method not in request['candidate_methods']:why.append('outside_frozen_shortlist')
        if request.get('empty_side_information'):
            if 'side_empty' not in data or pd.isna(r.get('side_empty')) or not isinstance(r.side_empty,(bool,np.bool_)) or not r.side_empty:why.append('nonempty_or_unknown_side_information')
        if 'max_auxiliary_bytes' in request:
            if 'side_bytes_mean' not in data or not np.isfinite(r.side_bytes_mean) or r.side_bytes_mean>request['max_auxiliary_bytes']:why.append('auxiliary_bytes_exceeded_or_unknown')
        fields=request.get('protected_fields',[])
        if fields:
            reference=request.get('protection_reference')
            if reference not in ['raw','X0']:raise ValueError('Choose raw or X0 for protected field comparison')
            if sorted(fields)!=sorted(str(r.get('protected_fields','')).split(';')):why.append('protected_fields_not_evaluated')
            col=f'protected_{reference}_changed_percent'
            if col not in data or not np.isfinite(r[col]) or r[col]!=0:why.append('protected_field_changed_or_unknown')
        if not np.isfinite(r[objectives].to_numpy(dtype=float)).all():why.append('objective_missing')
        reasons[i]=why
    eligible=data.loc[[i for i in data.index if not reasons[i]]].copy()
    selected=[]
    for i,r in eligible.iterrows():
        x=r[objectives].to_numpy(dtype=float)
        dominated=any(np.all(other[objectives].to_numpy(dtype=float)<=x) and np.any(other[objectives].to_numpy(dtype=float)<x) for _,other in eligible.iterrows())
        if not dominated:selected.append(r.method)
    for i,r in data.iterrows():
        if not reasons[i] and r.method not in selected:reasons[i]=['dominated_on_requested_objectives']
    return dict(dataset=request['dataset'],block=str(request['block']),objectives=objectives,
        eligible_methods=eligible.method.tolist(),selected_methods=selected,
        exclusions=[dict(method=data.loc[i,'method'],reasons=why) for i,why in reasons.items() if why],
        interpretation='Conditional selection among evaluated configurations; no prediction for untested data')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--results',required=True);ap.add_argument('--request',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
    result=choose(pd.read_csv(args.results),json.loads(Path(args.request).read_text()))
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
