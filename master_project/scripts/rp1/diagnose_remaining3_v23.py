#!/usr/bin/env python3
"""Declared failure interventions and common-position fixed-task diagnostics."""
import argparse
import numpy as np
import remaining3_full_tasks_v23 as v

g, old, a, OUT = v.g, v.old, v.a, v.OUT


def failure_probes(branch):
    v.config()
    bio, mic, science = [], [], []
    datasets = ["daily_2020","daily_2024","daily_2025"] if branch == "daily" else v.DATASETS
    for dataset in datasets:
        s = g.load_state(dataset) if branch == "daily" else v.state(dataset)
        root = old.OUT if branch == "daily" else OUT
        keys = old.key if branch == "daily" else v.key
        bio_embed = a.bio_embed if branch == "daily" else v.adapter.bio_embed
        bio_decode = a.bio_decode if branch == "daily" else v.adapter.bio_decode
        x = s["q"]*s["scale"]
        threshold = v.read(root/"calibration.json")["threshold"]
        # One intervention per year/repeat, paired with all three unchanged strengths.
        for repeat in range(3):
            k = keys(s,"embedding",repeat)
            bits = np.unpackbits(np.frombuffer(keys(s,"message",repeat)[:2],np.uint8))
            floating0, _, diag = bio_embed(x,k,bits,0.)
            q0 = np.rint(floating0/s["scale"])
            assert np.isfinite(q0).all() and q0.min()>-32768 and q0.max()<32767
            q0 = q0.astype(np.int16)
            directory = OUT/"failure_probes"/dataset/f"bio_margin0_r{repeat:03d}"
            directory.mkdir(parents=True,exist_ok=True)
            z0 = g.base.save_candidate(directory,s["q"],q0)
            np.testing.assert_array_equal(z0,q0)
            cc = v.b.constraints(s,z0)
            try:
                decoding = bio_decode(z0*s["scale"],k)
                extracted = decoding.pop("bits")
                positive = dict(status="computed",accepted=bool(np.array_equal(extracted,bits)),
                                BER=float(np.mean(extracted != bits)),decoded_bits=extracted.tolist(),**decoding)
            except Exception as error:
                positive = dict(status="decoder_failed",accepted=False,error=str(error))
            v.dump(directory/"diagnostic.json",dict(
                intervention="zero energy margin, same data/key/frames/message/reference bits",
                interpretation="mechanism diagnostic only; no complete negative controls or extra baseline",
                pre_native_RMS_C=float(np.sqrt(np.mean((floating0-x)**2))),
                pre_native_max_C=float(abs(floating0-x).max()),positive=positive,embedding=diag,**cc))
            for index,budget in enumerate(g.BUDGETS):
                original_folder = root/"runs"/dataset/("bio_"+budget["id"])/f"r{repeat:03d}"
                recorded = v.read(original_folder/"metrics.json")
                candidate = g.base.load_candidate(original_folder,s["q"])
                floating, _, _ = bio_embed(x,k,bits,[.0025,.0125,.025][index])
                np.testing.assert_array_equal(np.rint(floating/s["scale"]).astype(np.int16),candidate)
                bio.append(dict(
                    dataset=dataset,repeat=repeat,budget=budget["id"],
                    source_RMS_C=recorded["input_RMS_C"],source_max_C=recorded["input_max_C"],
                    zero_margin_RMS_C=cc["input_RMS_C"],zero_margin_max_C=cc["input_max_C"],
                    zero_margin_budget_met=cc["input_RMS_C"]<=budget["rms_C"]+1e-12 and cc["input_max_C"]<=budget["max_C"]+1e-12,
                    zero_margin_input_met=cc["input_constraints_met"],zero_margin_detected=positive["accepted"],
                    source_pre_native_RMS_C=float(np.sqrt(np.mean((floating-x)**2))),
                    source_pre_native_max_C=float(abs(floating-x).max()),
                    RMS_between_floating_margin_and_zero_C=float(np.sqrt(np.mean((floating-floating0)**2))),
                    source_result=str((original_folder/"metrics.json").relative_to(g.ROOT)),
                    diagnostic_result=str((directory/"diagnostic.json").relative_to(g.ROOT)),
                ))
        for p in sorted((root/"runs"/dataset).glob("*/*/metrics.json")):
            r = v.read(p)
            if r["status"] != "computed":
                continue
            m = r["method_key"]
            z = g.base.load_candidate(p.parent,s["q"])
            assert g.base.arrhash(z) == v.read(p.parent/"metadata.json")["packed_sha256"]
            if m.startswith("mic"):
                k = keys(s,"embedding",r["repeat"])
                terms = v.adapter.correlation_terms(x,z*s["scale"],k)
                assert terms["identity_error"] < 1e-10
                expected = v.read(p.parent/"detection.json")["positive"]["score"]
                assert terms["score"] == expected
                variant = {"mic":"inverse_sensitivity","mic_uniform":"uniform_control","mic_sensitive":"sensitive_control"}[m]
                weights = a.mic_weights(old.model(),variant)
                amplitude = [.001,.01,.05][int(r["budget"][-1])-1]
                ticks = np.rint(amplitude*weights/s["scale"]).astype(int)
                before, after = a.frames(s["q"],8), a.frames(z,8)
                pn = a.mic_carrier(before.shape,k)
                np.testing.assert_array_equal(after.astype(int)-before.astype(int),pn*ticks)
                mic.append(dict(dataset=dataset,method=m,budget=r["budget"],repeat=r["repeat"],
                                threshold=threshold,score_margin=terms["score"]-threshold,
                                detected=r["detected"],channel_weight_min=float(weights.min()),
                                channel_weight_max=float(weights.max()),quantized_channel_ticks=ticks.tolist(),
                                all_channels_same_ticks=bool(np.all(ticks==ticks[0])),
                                input_RMS_C=r["input_RMS_C"],**terms))
            if branch == "daily" and m in v.METHODS:
                edited = np.zeros(s["full"].shape,bool)
                edited[s["ev"]] = (z != s["q"]).T
                prefix = np.concatenate([np.zeros((1,edited.shape[1]),int),np.cumsum(edited,axis=0)])
                changes = np.load(p.parent/"scientific_changes.npz")
                row = dict(dataset=dataset,method=m,budget=r["budget"],repeat=r["repeat"])
                for label in ("MHW","DHW4","DHW8"):
                    ti,ci = changes[label+"_time"],changes[label+"_cell"]
                    direct = int(np.count_nonzero(edited[ti,ci]))
                    row[label+"_changes"] = len(ti)
                    row[label+"_at_edited_input"] = direct
                    row[label+"_at_unchanged_input"] = len(ti)-direct
                    if label.startswith("DHW"):
                        history = prefix[ti+1,ci]-prefix[np.maximum(ti-83,0),ci]
                        row[label+"_without_edited_84day_history"] = int(np.count_nonzero(history==0))
                        assert not row[label+"_without_edited_84day_history"]
                science.append(row)
        print("Failure probes",dataset,flush=True)
    v.write_csv(OUT/("bio_failure_"+branch+".csv"),bio)
    v.write_csv(OUT/("mic_failure_"+branch+".csv"),mic)
    if science:
        v.write_csv(OUT/"scientific_change_propagation.csv",science)
    v.dump(OUT/("failure_probe_verification_"+branch+".json"),
           dict(status="PASS",bio_paired_rows=len(bio),bio_zero_margin_interventions=9,
                bio_original_native_replays=len(bio),mic_exact_score_decompositions=len(mic),
                mic_channel_quantization_checks=len(mic),scientific_propagation_rows=len(science)))


def common_pod():
    v.config()
    rep = dict(np.load(g.core.POD/"representation.npz"))
    model = dict(np.load(g.core.POD/"reconstruction_model.npz"))
    masks = dict(np.load(g.core.POD/"missing_masks.npz"))
    rank = int(model["rank"])
    u, weights = rep["U_area_weighted"][:,:rank], rep["weights"]
    basis = (u/np.sqrt(weights)[:,None]).T
    support_root = g.ROOT/"results/rp1_temporal_pod_diagnostics_v19"
    catalog, supports = v.read(support_root/"pod_supports.json"), dict(np.load(support_root/"pod_supports.npz"))
    rows, checks = [], []
    for dataset in v.DATASETS:
        s = g.load_state(dataset)
        truth = s["q"].T*s["scale"]
        clim = rep["climatology_C"][s["iso_weeks"]-1]
        trials = [v.read(p) for p in sorted((OUT/"runs"/dataset).glob("*/*/metrics.json"))]
        assert len(trials)==27 and all(r["status"]=="computed" for r in trials)
        for maskname in ("random_20pct_seed11","random_20pct_seed23","block_nino34"):
            hidden = masks[maskname]
            obs = np.flatnonzero(~hidden)
            uo = u[obs]
            gram = uo.T@uo
            matrix = gram+float(model["relative_penalty"])*np.trace(gram)/rank*np.eye(rank)
            def infer(values):
                coef = np.linalg.solve(matrix,((values-clim[:,obs])*np.sqrt(weights[obs])@uo).T).T
                return coef@basis+clim,coef
            original,_ = infer(truth[:,obs])
            for trial in trials:
                path = OUT/"reconstruction"/dataset/("pod_"+maskname)/f"{trial['point']}_r{trial['repeat']:03d}"
                saved = v.read(path.with_suffix(".json"))
                assert v.sha(path.with_suffix(".npz")) == saved["coefficients_sha256"]
                coef = np.load(path.with_suffix(".npz"))["coefficients"]
                z = g.base.load_candidate(OUT/"runs"/dataset/trial["point"]/f"r{trial['repeat']:03d}",s["q"])
                prediction,fresh = infer(z.T[:,obs]*s["scale"])
                np.testing.assert_allclose(coef,fresh,rtol=0,atol=2e-12)
                legacy,_ = g.base.metrics(prediction,original,truth,hidden,weights,s["ref"]["coordinates"])
                for name,value in legacy.items():
                    np.testing.assert_allclose(value,saved["metrics"][name],rtol=1e-9,atol=2e-12)
                checks.append(dict(dataset=dataset,point=trial["point"],repeat=trial["repeat"],model=maskname))
                for e in catalog:
                    if maskname not in e["models"]:
                        continue
                    ix,w = supports[e["support"]+"_indices"],supports[e["support"]+"_weights"]
                    delta,err = prediction[:,ix]-original[:,ix],original[:,ix]-truth[:,ix]
                    dm,bm,cm = delta**2@w,err**2@w,(err+delta)**2@w
                    cross = 2*(err*delta@w)
                    np.testing.assert_allclose(cm-bm,dm+cross,rtol=1e-7,atol=2e-12)
                    rows.append(dict(
                        dataset=dataset,point=trial["point"],method=trial["method"],repeat=trial["repeat"],
                        model=maskname,support=e["support"],role=e["role"],cells=len(ix),
                        detected=trial["detected"],budget_gate=trial["budget_gate"],
                        output_RMS_C=float(np.sqrt(dm.mean())),output_max_C=float(abs(delta).max()),
                        original_RMSE_C=float(np.sqrt(bm.mean())),candidate_RMSE_C=float(np.sqrt(cm.mean())),
                        task_RMSE_change_C=float(np.sqrt(cm.mean())-np.sqrt(bm.mean())),
                        output_MSE_C2=float(dm.mean()),error_alignment_cross_C2=float(cross.mean()),
                        task_MSE_change_C2=float(cm.mean()-bm.mean())))
            print("Shared POD",dataset,maskname,flush=True)
    assert len(rows)==1215 and len(checks)==243
    v.write_csv(OUT/"pod/scores.csv",rows)
    v.write_csv(OUT/"pod/coefficient_replay.csv",checks)
    v.dump(OUT/"pod/verification.json",dict(status="PASS",products=81,coefficient_checks=243,common_support_scores=1215,
                                          original_metrics_verified=True,error_decomposition_verified=True))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["daily","weekly","pod"])
    args = parser.parse_args()
    if args.stage == "pod": common_pod()
    else: failure_probes(args.stage)
