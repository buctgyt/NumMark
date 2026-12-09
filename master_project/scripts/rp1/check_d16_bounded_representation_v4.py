"""Real D16 clean-representation regression; no watermark embedding or detector runs."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import scientific_expansion_v3 as old
from watermark.benchmark.legacy_adapters_v4 import fit_representation
from watermark.benchmark.common import sha256,dump

def main():
    folder=old.entry('D16');a,m=old.load('D16');names=a['field_names'].astype(str).tolist()
    cfg=ROOT/'configs/rp1/scientific_expansion_v3/D16.json'
    controls=ROOT/'results/rp1_scientific_expansion_v3/baselines/D16/validation/controls.npz'
    frozen={str(p.relative_to(ROOT)):sha256(p) for p in (cfg,controls,folder/'prepared.npz',folder/'metadata.json')}
    registration=json.loads(cfg.read_text())
    assert sha256(controls)==registration['phases']['validation']['controls_sha256']
    with np.load(controls,allow_pickle=False) as z:idx=z['indices'];prior=z['represented']
    integers,low,high=old.constraints(m,names)
    raw=a['values'][idx];train=a['values'][(a['split']==0)&a.get('eligible',np.ones(len(a['split']),bool))]
    rep=fit_representation(train,names,integers,tuple(np.flatnonzero(low==0)),dict(m,_field_bounds=(low,high)))
    ticks=rep.encode(raw);bounded=rep.decode(ticks).astype(a['values'].dtype)
    out=ROOT/'results/rp1_legacy_uniform_v4/preparation';out.mkdir(parents=True,exist_ok=True)
    artifact=out/'D16_bounded_clean_control.npz'
    np.savez_compressed(artifact,indices=idx,represented=bounded,ticks=ticks)
    with np.load(artifact,allow_pickle=False) as z:
        saved=z['represented'];saved_ticks=z['ticks'];assert np.array_equal(z['indices'],idx)
    prior_invalid=(prior<low)|(prior>high);new_invalid=(saved<low)|(saved>high)
    rh=names.index('RH_out')
    assert prior_invalid.sum()==8 and np.count_nonzero(prior_invalid[:,rh])==8
    assert not new_invalid.any() and np.array_equal(saved,bounded) and saved.dtype==a['values'].dtype
    assert not integers or np.array_equal(saved[:,integers],np.rint(saved[:,integers]))
    assert np.array_equal(rep.encode(saved),saved_ticks)
    changed=np.argwhere(saved!=prior)
    assert len(changed)==8 and np.all(changed[:,1]==rh)
    assert all(sha256(ROOT/p)==h for p,h in frozen.items())
    result=dict(audit_pass=True,operation='clean representation only; no new watermark embedding, detector calls or old-result replacement',
        dataset='D16',same_validation_support=True,support_rows=len(idx),support_cells=raw.size,
        previous_raw_field_violations=int(np.count_nonzero((raw<low)|(raw>high))),previous_represented_field_violations=int(prior_invalid.sum()),
        bounded_represented_field_violations=int(new_invalid.sum()),integer_columns_checked=[names[i] for i in integers],
        all_integer_fields_preserved=True,all_declared_bounds_preserved=True,native_dtype=str(saved.dtype),native_dtype_roundtrip_equal=True,
        tick_roundtrip_equal=True,only_changed_field='RH_out',changed_cells=len(changed),
        changes=[dict(original_row=int(idx[i]),field=names[j],raw=float(raw[i,j]),old_represented=float(prior[i,j]),new_represented=float(saved[i,j]),upper_bound=float(high[j])) for i,j in changed],
        old_files_unchanged=True,old_frozen_inputs=frozen,new_control_file=str(artifact.relative_to(ROOT)),new_control_sha256=sha256(artifact),
        regression_code_sha256=sha256(Path(__file__)),bounded_adapter_sha256=sha256(ROOT/'src/watermark/benchmark/legacy_adapters_v4.py'),
        interpretation='This validates bounded clean preprocessing on identical historical support only. It does not update historical D16 watermark detections, budget outcomes or scientific task results.')
    dump(out/'D16_representation_regression.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
