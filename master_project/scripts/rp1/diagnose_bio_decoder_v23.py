#!/usr/bin/env python3
"""Post-result diagnostic: localize weekly biomedical message-decoding failures.

The energy-order decoder below is a diagnostic reference, not a substituted
baseline detector. Frozen detector outputs and scientific results are untouched.
"""
import remaining3_full_tasks_v23 as v
import argparse
import numpy as np
from scipy.spatial.distance import cdist


def energy_trace():
    """Post-result arithmetic trace of the largest zero-margin edit."""
    rows=[]
    for dataset in ["daily_2020","daily_2024","daily_2025"]+v.DATASETS:
        daily=dataset.startswith("daily")
        s=v.g.load_state(dataset) if daily else v.state(dataset)
        length=64 if daily else 32
        x=s["q"]*s["scale"]
        keys=v.old.key if daily else v.key
        embed=v.a.bio_embed if daily else v.adapter.bio_embed
        for repeat in range(3):
            k=keys(s,"embedding",repeat)
            bits=np.unpackbits(np.frombuffer(keys(s,"message",repeat)[:2],np.uint8))
            floating,_,_=embed(x,k,bits,0.)
            delta=floating-x
            cell,time=np.unravel_index(np.argmax(abs(delta)),delta.shape)
            record=int(cell)*(x.shape[1]//length)+int(time)//length
            records,ids,pilots=v.a.bio_layout(x,k) if daily else v.adapter.layout(x,k)
            selected=int(np.flatnonzero(ids==record)[0])
            frame=records[record]
            left,right=v.a.haar_approximation(frame[::2]),v.a.haar_approximation(frame[1::2])
            mu1,mu2=float(np.mean(left**2)),float(np.mean(right**2))
            target=(mu1+mu2)/2
            before=frame[::2] if int(time)%2==0 else frame[1::2]
            coefficients=left if int(time)%2==0 else right
            mu=mu1 if int(time)%2==0 else mu2
            coefficient_index=(int(time)%length//2)//16
            predicted_delta=coefficients[coefficient_index]*(target/mu-1)/4
            np.testing.assert_allclose(predicted_delta,delta[cell,time],rtol=1e-10,atol=1e-12)
            folder=v.OUT/"failure_probes"/dataset/f"bio_margin0_r{repeat:03d}"
            saved=v.g.base.load_candidate(folder,s["q"])
            np.testing.assert_array_equal(saved,np.rint(floating/s["scale"]).astype(np.int16))
            dates=s["dates"][s["ev"]] if daily else s["dates"]
            rows.append(dict(
                dataset=dataset,repeat=repeat,cell=int(cell),date=str(dates[time]),
                selected_reference_frame=selected<128,original_sst_C=float(x[cell,time]),
                original_frame_mean_C=float(frame.mean()),original_mu1=mu1,original_mu2=mu2,
                zero_margin_target_energy=target,left_scaling=target/mu1,right_scaling=target/mu2,
                max_abs_floating_change_C=float(abs(delta[cell,time])),
                traced_floating_change_C=float(predicted_delta),
                saved_change_C=float((int(saved[cell,time])-int(s["q"][cell,time]))*s["scale"]),
                implication="Celsius-energy near-zero denominator is an adaptation-specific risk, not established original-EEG behavior",
            ))
    v.write_csv(v.OUT/"bio_zero_margin_energy_trace.csv",rows)
    v.dump(v.OUT/"bio_zero_margin_energy_trace.json",dict(status="PASS",cases=18,arithmetic_and_native_replay=True,
        analysis_timing="Post-result trace of each maximum edit, no configuration selection or parameter modification"))
    print("Energy trace verified",len(rows),flush=True)


def run():
    v.config()
    rows = []
    for dataset in v.DATASETS:
        s = v.state(dataset)
        for p in sorted((v.OUT/"runs"/dataset).glob("bio*/*/metrics.json")):
            row = v.read(p)
            k = v.key(s,"embedding",row["repeat"])
            payload = np.unpackbits(np.frombuffer(v.key(s,"message",row["repeat"])[:2],np.uint8))
            q = v.g.base.load_candidate(p.parent,s["q"])
            records,ids,pilots = v.adapter.layout(q*s["scale"],k)
            selected = records[ids]
            left,right = v.a.haar_approximation(selected[:,::2]),v.a.haar_approximation(selected[:,1::2])
            gap = np.mean(left**2,axis=1)-np.mean(right**2,axis=1)
            raw = (gap>0).astype(np.uint8)
            mask = v.a.rng(k,"bio/whitening").integers(0,2,512,dtype=np.uint8)
            target = np.r_[pilots,payload[np.arange(512)%16]^mask]
            direct,undecided = v.a.majority(raw[128:]^mask)
            features = v.a.bio_features(selected)
            norm = max(float(np.sqrt(np.mean(features[:128]**2))),1e-9)
            features /= norm
            positive = v.read(p.parent/"detection.json")["positive"]
            try:
                model = v.a.svdd_fit(features[:128],pilots)
            except RuntimeError as error:
                assert positive["status"] == "decoder_failed" and str(error) == positive["error"]
                rows.append(dict(
                    dataset=dataset,budget=row["budget"],repeat=row["repeat"],detected=False,
                    decoder_status="decoder_failed",solver_error=str(error),
                    SVDD_BER=None,SVDD_pilot_accuracy=None,
                    saved_energy_order_errors=int(np.count_nonzero(raw!=target)),
                    saved_energy_ties=int(np.count_nonzero(gap==0)),
                    direct_energy_diagnostic_BER=float(np.mean(direct!=payload)),
                    direct_energy_diagnostic_undecidable_bits=undecided,
                    SVDD_KKT_residual_max=None,
                    source_result=str(p.relative_to(v.g.ROOT)),
                    diagnostic_identity="Recorded numerical nonconvergence replayed; not evidence of irrecoverable message"))
                continue
            distances = v.a.svdd_distance(model,features)
            predicted = distances <= model["radius"]
            decoded,_ = v.a.majority(predicted[128:]^mask)
            assert decoded.tolist() == positive["decoded_bits"]
            # Audit signed-SVDD first-order stationarity without changing the fit.
            y = np.where(pilots==1,1.,-1.)
            alpha = model["weights"]*y
            caps = np.where(y==1,1/(.1*np.sum(y==1)),1/(.1*np.sum(y==-1)))
            kernel = np.exp(-model["gamma"]*cdist(features[:128],features[:128],"sqeuclidean"))
            grad = 2*(kernel*y[:,None]*y[None,:])@alpha-y
            free = (alpha>1e-7)&(alpha<caps-1e-7)
            multiplier = float(np.median(-grad[free]/y[free]))
            stationarity = grad+multiplier*y
            violation = np.where(alpha<=1e-7,np.maximum(-stationarity,0),
                         np.where(alpha>=caps-1e-7,np.maximum(stationarity,0),abs(stationarity)))
            feature_energy = np.sum(features[:128]**2,axis=1)
            rows.append(dict(
                dataset=dataset,budget=row["budget"],repeat=row["repeat"],detected=row["detected"],
                decoder_status="computed",
                SVDD_BER=positive["BER"],SVDD_pilot_accuracy=positive["pilot_fit_accuracy"],
                saved_energy_order_errors=int(np.count_nonzero(raw!=target)),saved_energy_ties=int(np.count_nonzero(gap==0)),
                direct_energy_diagnostic_BER=float(np.mean(direct!=payload)),
                direct_energy_diagnostic_undecidable_bits=undecided,
                SVDD_owner_bit_errors=int(np.count_nonzero(predicted[128:]!=target[128:])),
                negative_mean_reference_frames=int(np.count_nonzero(selected[:128].mean(axis=1)<0)),
                reference_feature_norm_median=float(np.median(np.linalg.norm(features[:128],axis=1))),
                reference_feature_energy_top1_fraction=float(feature_energy.max()/feature_energy.sum()),
                SVDD_KKT_residual_max=float(violation.max()),SVDD_radius=model["radius"],
                SVDD_free_radius_spread=float(np.ptp(distances[:128][free])),
                source_result=str(p.relative_to(v.g.ROOT)),
                diagnostic_identity="Post-result explanatory analysis; diagnostic energy rule is not promoted as the baseline detector",
            ))
        print("Biomedical decoder audit",dataset,flush=True)
    assert len(rows)==27
    v.write_csv(v.OUT/"bio_decoder_diagnostic.csv",rows)
    v.dump(v.OUT/"bio_decoder_diagnostic.json",dict(
        status="PASS",analysis_timing="Post-result, prompted by weekly SVDD failures",
        detector_outputs_replayed=27,implemented_detector_unchanged=True,
        direct_energy_diagnostic_success=sum(r["direct_energy_diagnostic_BER"]==0 for r in rows),
        SVDD_success=sum(r["detected"] for r in rows),
        numerical_nonconvergence=sum(r["decoder_status"]=="decoder_failed" for r in rows),
        max_KKT_residual=max(r["SVDD_KKT_residual_max"] for r in rows if r["SVDD_KKT_residual_max"] is not None),
        notes="KKT residual is numerical stationarity diagnostic, not certified global/low-FPR performance. Energy-order extraction used only to locate failure."))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--energy-trace",action="store_true")
    args=parser.parse_args()
    if args.energy_trace:
        energy_trace()
    else:
        run()
