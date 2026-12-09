#!/usr/bin/env python3
"""Tests for geographical wraparound and event completeness/split/merge handling."""
import numpy as np
from datetime import date,timedelta
import expand_regions_events_v3 as m

def main():
    checks=[]
    assert m.lonmask(np.array([0,10,11,180,329,330,359]),[330,10]).tolist()==[True,True,False,False,False,True,True]
    checks.append('TSA longitude wrap includes both sides of Greenwich and excludes Pacific')
    dates=[date(2014,1,5)+timedelta(days=7*i) for i in range(9)]
    runs=m.segments([1,1,0,1,1,0,0,1,1],dates)
    assert [r['complete'] for r in runs]==[False,True,False] and runs[1]['duration_weeks']==2
    checks.append('boundary-truncated runs excluded from complete-event counts')
    original=[0,1,1,1,1,0,1,0,0];runs=m.segments(original,dates)
    exact=m.event_comparison(dict(original_event_labels=original,candidate_event_labels=original),runs,dates)
    assert exact['complete_original_events']==exact['exactly_preserved_complete_events']==2
    split=m.event_comparison(dict(original_event_labels=original,candidate_event_labels=[0,1,0,1,1,0,1,0,0]),runs,dates)
    assert len(split['events'][0]['candidate_overlaps'])==2 and not split['events'][0]['exact_interval']
    merge=m.event_comparison(dict(original_event_labels=original,candidate_event_labels=[0,1,1,1,1,1,1,0,0]),runs,dates)
    assert merge['exactly_preserved_complete_events']==0 and merge['non_event_false_positive_weeks']==1
    checks.append('unchanged, split and merged event intervals distinguished')
    reference=m.read(m.OUT/'Original_reference.json');d=m.old.load_data(m.START,m.STOP)
    for r in m.REGIONS:
        sel,w=m.weights(d,r);assert abs(w.sum()-1)<1e-12
        assert np.max(abs(w@d['x'][sel]-np.array(reference['regions'][r['id']]['series'])[m.START:m.STOP]))<1e-12
    checks.append('all seven masked ocean means match independent full-grid reference')
    assert reference['regions']['nino34']['series']==m.read(m.PRIOR/'scientific_reference.json')['series']
    checks.append('old Nino3.4 Original reference preserved exactly')
    m.b.dump(m.OUT/'integration_tests.json',dict(status='PASS',checks=checks));print('PASS',len(checks),flush=True)

if __name__=='__main__':main()
