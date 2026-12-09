#!/usr/bin/env python3
"""Finalize wrapper provenance only and verify protected RQ1 evidence."""
from __future__ import annotations
import json
from pathlib import Path
import importlib.util

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('longsupport',ROOT/'scripts/generate_rq2_long_support_v1_42.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
OUT=module.OUT

def main():
    summary=json.loads((OUT/'summary.json').read_text())
    index=json.loads((OUT/'artifact_index.json').read_text())
    wrapper_schema=json.loads((ROOT/'schemas/benchmark_wrapper_metadata.json').read_text())
    edits=[]
    for row in index['cells']:
        method,kid=row['method'],row['key_id']
        folder=OUT/'artifacts'/method/kid
        wrapper_path=folder/'benchmark_wrapper_metadata.json'
        wrapper=json.loads(wrapper_path.read_text())
        expected_class='blind_ownership' if method in ('AK','SRP-WM') else 'semi_blind_reference'
        if wrapper['detection_class']!=expected_class:
            wrapper['detection_class']=expected_class
            module.dump(wrapper_path,wrapper)
            edits.append({'method':method,'key_id':kid,'field':'wrapper.detection_class','value':expected_class})
        errors=module.schema_errors(wrapper,wrapper_schema)
        if errors:raise ValueError(errors)
        row['validation']['benchmark_wrapper_sha256']=module.sha(wrapper_path)
        # Native points are in ascending latitude. Wrapper provenance declares
        # canonical descending latitude indices; correct this metadata only.
        if method=='ST-Mark':
            meta_path=folder/'generation_metadata.json'
            meta=json.loads(meta_path.read_text())
            if meta.get('carrier_indices_coordinate_order')!='canonical_descending_latitude':
                meta['carrier_points_canonical_indices']=[[179-p[0],p[1]] for p in meta['carrier_points_canonical_indices']]
                meta['carrier_indices_coordinate_order']='canonical_descending_latitude'
                module.dump(meta_path,meta)
                edits.append({'method':method,'key_id':kid,'field':'generation_metadata.carrier_indices_coordinate_order','value':'canonical_descending_latitude'})
    # Compare every protected path against the existing immutable v1.40 ledger.
    protected=json.loads((ROOT/'results/rq2_v1.40/input_integrity.json').read_text())['after']
    observed={p:module.sha(ROOT/p) for p in protected}
    changed=[p for p in protected if protected[p]!=observed[p]]
    module.dump(OUT/'rq1_protected_input_verification.json',{
        'status':'PASS' if not changed else 'FAIL',
        'baseline':'results/rq2_v1.40/input_integrity.json:after',
        'tracked_file_count':len(protected),'changed_paths':changed,
        'before':protected,'after':observed})
    if changed:raise ValueError('Protected inputs changed: '+str(changed))
    module.dump(OUT/'artifact_index.json',index)
    summary['protected_rq1_inputs_unchanged']=not changed
    summary['protected_rq1_file_count']=len(protected)
    summary['packaging_metadata_schema_pass']=True
    summary['embedding_call_counts']={'AK':20,'SRP-WM':20,'ST-Mark':1,'HGW-OISST-adapted':20}
    summary['unique_artifact_file_count']=len({r['artifact'] for r in index['cells']})
    summary['logical_artifact_count']=len(index['cells'])
    summary['generator_script_sha256']=module.sha(ROOT/'scripts/generate_rq2_long_support_v1_42.py')
    summary['finalizer_script_sha256']=module.sha(Path(__file__))
    # No value artifact is edited during metadata finalization. Verify readback
    # content hashes against generation records once more.
    artifact_hashes={r['artifact']:r['validation']['artifact_sha256'] for r in index['cells']}
    bad=[p for p,h in artifact_hashes.items() if module.sha(ROOT/p)!=h]
    summary['value_artifacts_unchanged_during_finalization']=not bad
    if bad:raise ValueError('Candidate value artifact changed: '+str(bad))
    module.dump(OUT/'metadata_finalization.json',{
        'status':'PASS','edits':edits,'value_artifacts_modified':False,
        'watermark_semantics_modified':False,'detector_semantics_modified':False,
        'scope':'benchmark metadata corrections only before v1.42 output lock'})
    summary['output_bytes']=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    module.dump(OUT/'summary.json',summary)
    module.dump(OUT/'artifact_hashes.json',artifact_hashes)
    print(summary['status'],summary['logical_artifact_count'],summary['unique_artifact_file_count'],flush=True)

if __name__=='__main__':main()
