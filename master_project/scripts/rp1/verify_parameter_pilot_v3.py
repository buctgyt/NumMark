#!/usr/bin/env python3
"""Verify completeness, saved candidate identity, and native distortion bounds."""
from pathlib import Path
import csv,json,hashlib,math
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/rp1_strength_study_v3'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
rows=list(csv.DictReader((OUT/'pilot_results_combined.csv').open()));assert len(rows)==64
checks=[]
for row in rows:
 base=OUT/('srp_long_host_v1' if row['method']=='SRP-WM' else 'pilot_v1');folder=base/'points'/row['point_id']
 r=json.loads((folder/'result.json').read_text());t=json.loads((folder/'downstream.json').read_text())
 assert r['status']=='COMPLETE' and r['roundtrip_exact']
 assert sha(folder/'candidate.nc')==r['candidate_sha256']
 if r.get('full_host_sha256'):assert sha(folder/'candidate_676.nc')==r['full_host_sha256']
 assert t['status']=='COMPLETE' and [s['seed'] for s in t['seed_rows']]==list(range(10))
 assert all(math.isfinite(float(row[k])) for k in ['rms_C','max_abs_C','task_error','task_delta','output_difference_rms_C'])
 for seed in t['seed_rows']:
  assert math.isfinite(seed['task_mean_relative_error']) and seed['output_difference_rms_C']>=0
 m=row['method'];p=r['parameters'];d=r['distortion'];bound=None
 if m=='SS':assert abs(d['rms_C']-p['strength'])<1e-12;bound=p['strength']
 if m=='QIM':bound=p['strength']
 if m=='TemporalDWT-QIM':bound=p['delta']/2
 if m=='HGW-OISST-adapted':assert r['restoration_exact'];bound=.01
 if bound is not None:assert d['max_abs_C']<=bound+1e-12
 checks.append(dict(point_id=row['point_id'],candidate_hash_match=True,ten_seed_results_finite=True,native_distortion_bound_C=bound))
old=json.loads((OUT/'pilot_v1/historical_preservation_check.json').read_text());assert old['status']=='PASS'
a=json.loads((OUT/'pilot_v1/downstream_original.json').read_text());b=json.loads((OUT/'srp_long_host_v1/downstream_original.json').read_text());assert a==b and a['identity_exact_all_seeds']
summary=dict(status='PASS',registered_points=64,normal_readback_valid_candidates=64,candidate_model_evaluations=640,
    short_host_incompatible_srp_points_retained=8,exact_claim_positive_points=sum(r['exact_claim']=='True' for r in rows),
    historical_margin_005_descriptive_positive_points=sum(r['historical_margin_005_descriptive_only']=='True' for r in rows),
    historical_files_unchanged=old['preserved_file_count'],shared_original_exact=True,checks=checks)
(OUT/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='checks'},indent=2))
