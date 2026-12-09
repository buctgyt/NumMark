#!/usr/bin/env python3
"""Independent saved-file and literal author-detector check, without embedding."""
from pathlib import Path
import numpy as np
import run_tabularmark_v3 as t
m=t.m;b=t.b


def main():
    reg=m.read(t.REG);records=m.read(t.OUT/'saved_candidates.json')
    assert b.sha(t.REG)==(t.OUT/'registry.sha256').read_text().strip()
    assert b.sha(Path(t.tm.__file__))==reg['method_source_sha256']
    assert b.sha(Path(t.__file__))==reg['runner_sha256']
    key=b.manifest_key(b.read_hex_root(m.ROOT/'keys/watermark_v1.key'),'embed_001')
    checks=[]
    for start,stop in reg['hosts']:
        d=m.old.load_data(start,stop);b.START,b.STOP=start,stop;ctx=f'TabularMark:host:{start}:{stop}'
        for r in [r for r in records if r['host']==[start,stop]]:
            path=m.ROOT/r['file'];assert b.sha(path)==r['sha256']
            y=b.read_nc(path,d);delta=y-d['x'];assert np.count_nonzero(delta)==r['n_w']
            assert abs(delta).max()<=r['p_C']
            indices,seeds=t.tm.schedule(y.size,r['n_w'],key,ctx)
            green=0
            for idx,s in zip(indices,seeds):
                rng=np.random.RandomState(s);edges=np.linspace(-r['p_C'],r['p_C'],501)
                segments=[(edges[i],edges[i+1]) for i in range(500)];rng.shuffle(segments)
                value=delta.reshape(-1)[idx]
                green+=any(low<=value<high for low,high in segments[:250])
            assert green==r['positive']['green_count']==r['n_w']
            checks.append(dict(file=r['file'],sha256_ok=True,modified_count_ok=True,literal_author_detector_green=green))
    data=m.read(t.OUT/'scientific_summary.json')
    assert len(data['rows'])==77
    assert all(r['event']['label_disagreement_count']==0 for r in data['rows'])
    assert all(r['regional'].get('warm_neutral_cold_state_disagreement',0)==0 for r in data['rows'])
    assert all(r['event_intervals']['exactly_preserved_complete_events']==r['event_intervals']['complete_original_events'] for r in data['rows'])
    assert all(r['seasonal']['complete_season_count']==27 for r in data['rows'])
    old=m.read(t.OUT/'prior_hashes.json');assert all(b.sha(m.ROOT/p)==v for p,v in old.items())
    b.dump(t.OUT/'independent_verification.json',dict(status='PASS',saved_file_checks=checks,
        science_summary_consistency=True,prior_summary_hashes_unchanged=True,
        boundaries='author detector uses low<=difference<high; all saved candidate positives agree; adapter also includes +p endpoint, not encountered here'))
    print('PASS: 77 saved candidates, literal author detection, science consistency and prior hashes')


if __name__=='__main__':main()
