"""Fresh receivers and fixed-model recomputation; no embedding or training."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import selection_rules_v2 as e
from scripts.rp1.select_watermark_configurations_v1 import choose

def check_tree(actual,expected):
    if isinstance(expected,dict):
        for k,v in expected.items():check_tree(actual[k],v)
    elif isinstance(expected,(float,int)):
        np.testing.assert_allclose(actual,expected,rtol=1e-8,atol=1e-10)
    else:assert actual==expected

def main():
    cfg=e.freeze_check();out=ROOT/'reports/rp1_selection_rules_v2';counts=0;groups={}
    for p in sorted((e.OUT/'execution').glob('*/*/*/*/record.json')):
        r=e.read(p);assert r['protocol_sha256']==e.sha(e.CFG)
        for f,h in r['artifacts'].items():assert e.sha(ROOT/f)==h
        did,block,method=r['dataset'],r['block'],r['method']
        source,raw,idx,ids,y,ctrl=e.input_data(did,block,cfg)
        assert e.sha(source)==r['input_source_sha256']
        assert e.A.fingerprint(raw)==r['input_sha256']
        assert e.A.fingerprint(ids)==r['row_ids_sha256']
        reg,c,obj,policy,x0,reference=e.construct(did,method,raw,idx,ids)
        assert e.m.parameters(obj)==r['method_parameters']
        assert policy==r['export_policy']
        check_tree(c['rep'].to_dict(),r['representation'])
        credential=reg['configurations'][r['repeat']]
        key=bytes.fromhex(credential['key_hex']);payload=bytes.fromhex(credential['payload_hex'])
        artifact=lambda name:ROOT/next(f for f in r['artifacts'] if f.endswith('/'+name))
        marked=e.arrays(artifact('candidate.npz'))['values'];side=e.read(artifact('side.json'))
        decoded=e.m.decode(obj,c,e.m.restored(c,marked),side,key,payload)
        assert decoded['ber']==r['recovery']['ber']==0
        assert len(payload)*8==64
        if did=='D18':
            np.testing.assert_array_equal(x0,ctrl['represented_values'])
            pred=lambda x:e.ind.predict(did,block,x)
            praw,p0=pred(raw),pred(x0)
            np.testing.assert_allclose(praw,ctrl['raw_prediction'],rtol=1e-10,atol=1e-10)
            np.testing.assert_allclose(p0,ctrl['represented_prediction'],rtol=1e-10,atol=1e-10)
        else:
            model=e.arrays(ROOT/'data/derived/scientific_expansion_v3/D19/model.npz')
            pred=lambda x:e.cam.predict(x,model)
            praw,p0=pred(raw),pred(x0)
        pw=pred(marked)
        np.testing.assert_allclose(pw,e.arrays(artifact('prediction.npz'))['prediction'],rtol=1e-10,atol=1e-10)
        metrics=e.metric(did,raw,x0,marked,y,praw,p0,pw,c['rep'])
        check_tree(metrics,r['metrics'])
        # Same reference values and scoring inputs across methods and credentials.
        signature=(e.A.fingerprint(raw),e.A.fingerprint(x0),e.A.fingerprint(y))
        if (did,block) in groups:assert groups[did,block]==signature
        groups[did,block]=signature;counts+=1
        print(did,block,method,r['repeat'],'fresh receiver and predictions verified',flush=True)
    assert counts==36
    table=pd.read_csv(out/'configuration_results.csv')
    repeats=pd.read_csv(out/'repeat_results.csv')
    for _,r in table.iterrows():
        g=repeats[(repeats.dataset==r.dataset)&(repeats.block==r.block)&(repeats.method==r.method)]
        assert len(g)==3
        np.testing.assert_allclose(r.task_change_mean_percent,g.task_change_percent.mean(),rtol=1e-8,atol=1e-12)
        np.testing.assert_allclose(r.task_harm_percent,max(0.,g.task_change_percent.mean()),rtol=1e-8,atol=1e-12)
    expected={'era5_no_side':['QIM'],'era5_task':['HGW','NSHGW'],'camels_raw_protection':[],'camels_X0_protection':['HGW']}
    outputs={}
    for name,wanted in expected.items():
        request=e.read(e.CFG.parent/(name+'_request.json'));result=choose(table,request)
        assert sorted(result['selected_methods'])==wanted,(name,result)
        e.save(out/(name+'_selection.json'),result);outputs[name]=result['selected_methods']
    # A mixed input group must never silently become a ranking.
    request=e.read(e.CFG.parent/'era5_no_side_request.json')
    invalid=table.copy();index=invalid[(invalid.dataset=='D18')&(invalid.block.astype(str)=='2020')].index[0]
    invalid.loc[index,'input_sha256']='different_input'
    try:choose(invalid,request)
    except ValueError as ex:assert 'Mixed input' in str(ex)
    else:raise AssertionError('Mixed inputs accepted')
    missing=table.drop(columns=['BER_max'])
    try:choose(missing,request)
    except ValueError as ex:assert 'Missing result' in str(ex)
    else:raise AssertionError('Missing BER accepted')
    result=dict(status='PASS',fresh_receivers=counts,fixed_model_predictions_recomputed=counts,
        shared_input_groups=len(groups),configuration_summaries=len(table),requests=outputs,
        checks=['source and artifact hashes','frozen parameters and numerical representation','saved-product zero BER with fresh receiver',
        'paired fixed-model predictions','raw/X0/marked science comparisons','mean aggregation','explicit selection constraints','mixed inputs and missing BER rejected'],
        protocol_sha256=e.sha(e.CFG),verification_code_sha256=e.sha(Path(__file__)),
        limitation='CAMELS development reuse is not an unseen test; historical independent outputs previously inspected')
    e.save(out/'verification.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
