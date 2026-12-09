#!/usr/bin/env python3
"""Mechanism diagnostics only. These probes are NOT runnable baselines."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[name]="2"
import numpy as np
import full_task_extension_v21 as v
OUT=v.OUT
def de_pair_probe():
    values=np.arange(-200,201,dtype=np.int64)
    a,b=np.meshgrid(values,values,indexing="ij");a=a.ravel();b=b.ravel()
    cases=0
    for bit in (0,1):
        mean=(a+b)//2;diff=a-b;expanded=2*diff+bit
        aa=mean+(expanded+1)//2;bb=mean-expanded//2
        recovered_bit=(aa-bb)%2;recovered_diff=(aa-bb)//2;recovered_mean=(aa+bb)//2
        ra=recovered_mean+(recovered_diff+1)//2;rb=recovered_mean-recovered_diff//2
        np.testing.assert_array_equal(ra,a);np.testing.assert_array_equal(rb,b)
        assert np.all(recovered_bit==bit);cases+=len(a)
    # Native-boundary examples: never let int16 wrap or clip an invertible transform.
    boundary=np.array([-32768,-32767,-1,0,1,32766,32767],np.int64)
    invalid=valid=0
    for a in boundary:
        for b in boundary:
            for bit in (0,1):
                m=(a+b)//2;d=2*(a-b)+bit;aa=m+(d+1)//2;bb=m-d//2
                okay=(-32768<=aa<=32767 and -32768<=bb<=32767)
                valid+=okay;invalid+=not okay
    return dict(scope="generic DE pair algebra only; no GADEW optimizer or ownership detector",
        source="https://onlinelibrary.wiley.com/doi/10.1155/2017/1387375",
        source_scope="Section 2.1 DE mechanism; not the GADEW objective",
        exhaustive_signed_roundtrips=cases,decoded_bit_and_original_exact=True,
        int16_boundary_cases=98,representable=int(valid),would_overflow_rejected=int(invalid),
        nonmarked_warning="Parity exists for every original pair too; a roundtrip is not evidence of valid watermark detection.")
def indexed_formula_probe():
    coeff=np.array([1.,2.]);mu=float(np.mean(coeff**2));target=3.5
    scaled=coeff*target/mu;actual=float(np.mean(scaled**2))
    assert not np.isclose(actual,target)
    return dict(scope="conditional algebra diagnostic of indexed OCR formula; not a verified publisher-page erratum or an implementation",
        source="https://projet.liris.cnrs.fr/imagine/pub/proceedings/ICPR-2016/media/files/1109.pdf",
        source_scope="indexed text, equations labelled (5) and (8); PDF download unavailable",
        input_coefficients=coeff.tolist(),mean_squared_coefficient=mu,target=target,
        literal_linear_rescaling_mean_squared=float(actual),
        consequence="If mu means coefficient energy and coefficients scale by target/mu, energy becomes target^2/mu, not target. Resolve energy/amplitude definition against original typeset source before adaptation.",
        other_open_questions=["reference-bit notation vs owner-bit notation", "four-level feature length vs L/2 in indexed training vector", "SVDD class construction and synchronization"] )
def failure_trace():
    result=[]
    for dataset in v.DATASETS:
        s=v.b.state(dataset) if dataset=="weekly_2019" else v.g.load_state(dataset)
        lat=s["c"]["lat"][:,None]
        for p in sorted((OUT/"runs"/dataset).glob("*/r*/metrics.json")):
            r=v.read(p);z=v.g.base.load_candidate(p.parent,s["q"])
            d=(z.astype(np.int64)-s["q"].astype(np.int64))*s["scale"];changed=z!=s["q"]
            known=changed&np.isfinite(s["sigma"])&(abs(d)>=s["sigma"])
            missing=changed&~np.isfinite(s["sigma"])
            for label,condition in [("known_uncertainty_violation",known),("missing_uncertainty_evidence",missing)]:
                for band,mask in [("abs_lat_le30",abs(lat)<=30),("abs_lat_30to60",(abs(lat)>30)&(abs(lat)<=60)),("abs_lat_gt60",abs(lat)>60)]:
                    use=condition&mask
                    result.append(dict(dataset=dataset,point=r["point"],method=r["method"],repeat=r["repeat"],
                        failure=label,latitude_band=band,changed_values=int(use.sum()),
                        cells=int(np.count_nonzero(use.any(axis=1))),weeks=int(np.count_nonzero(use.any(axis=0)))))
            assert int(known.sum())==r["uncertainty_violations"]
            assert int(missing.sum())==r["missing_uncertainty_modified"]
    v.write_csv(OUT/"input_failure_locations.csv",result)
    # Explicit model-access explanation for unchanged weak DEM LSTM output.
    rr=v.g.core.rows(OUT/"all25_reconstruction.csv")
    weak=[r for r in rr if r["source_batch"]=="v21" and r["point"]=="dem_B1" and r["condition"]=="lstm_seed0"]
    assert len(weak)==9 and all(float(r["output_RMS_C"])==0 and int(r["observed_modified_values"])==0 for r in weak)
    v.dump(OUT/"input_failure_verification.json",dict(status="PASS",products=54,trace_rows=len(result),
        weak_DEM_LSTM_unchanged_due_to_no_modified_sensor_inputs=9))
if __name__=="__main__":
    v.dump(OUT/"mechanism_probes.json",dict(new_baselines=0,GADEW_subcomponent=de_pair_probe(),
        S05_indexed_formula=indexed_formula_probe()))
    failure_trace()
    print("Mechanism and input-failure diagnostics complete",flush=True)
