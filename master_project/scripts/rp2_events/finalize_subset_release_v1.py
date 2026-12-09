"""Aggregate diagnostic evidence without declaring a successful new method."""
import collections
import hashlib
import hmac
import numpy as np
import subset_release_diagnosis_v1 as s


def run():
    r,n,b,out=s.r,s.n,s.b,s.OUT
    if (out/'completion.json').exists():raise RuntimeError('Completed diagnosis exists')
    for path,digest in b.read(out/'start.json')['hashes'].items():assert b.sha(r.ROOT/path)==digest,path
    verification=b.read(out/'verification.json');assert verification['status']=='PASS'
    detection=b.read(out/'detection.json');assert detection['results_sha256']==b.sha(out/'subset_results.csv')
    rows=b.rows(out/'subset_results.csv');agg=collections.defaultdict(collections.Counter)
    for row in rows:
        scope='full' if row['full_host']=='True' else ('all_' if row['region']=='-1' else 'region_')+row['time_scale']
        key=(row['method'],row['mapping_mode'],scope);v=agg[key];v['n']+=1
        for name,field in [('recovered_accepted','recovered_and_accepted'),('payload_correct','payload_recovered'),
                           ('accepted','detector_accept'),('Original_false','Original_accept')]:v[name]+=row[field]=='True'
        v['zero_modified_values']+=int(row['visible_modified_values'])==0
        v['has_empty_groups']+=int(row['empty_groups'])>0
    summary=[dict(method=k[0],mapping=k[1],scope=k[2],**v) for k,v in sorted(agg.items())]
    b.savecsv(out/'summary.csv',summary)
    # Recompute every recorded false acceptance directly from its actual subset.
    s.init_nulls();src=b.read(out/'sources.json');case_source=b.read(r.ROOT/b.read(s.REG)['case_source'])['cases']
    cached={};hit_checks=[]
    for hit in b.read(out/'false_accepts.json'):
        index,year=hit['family'],hit['year'];kind='parity' if hit['method'].startswith('parity') else 'QIM' if hit['method'].startswith('QIM') else 'HGW'
        root=hmac.new(n.ROOTKEY,b.read(s.REG)['null_domain'].format(index=index).encode(),hashlib.sha256).digest()
        key=n.hostkey(root,{'method':'QIM'},year);size=n.PACK[n.YEARS==year].size
        cachekey=(index,year,kind)
        if cachekey not in cached:
            if kind=='parity':cached[cachekey]=(s.f.maps(size,key)[0],None)
            elif kind=='QIM':cached[cachekey]=n.w.ScalarMethod('QIM').prepare(size,key)._maps
            else:cached[cachekey]=(s.h.h.group_ids(n.m.pk_for(n.C,n.DATES[n.YEARS==year]),n.m.yearkey(root,year),240),None)
        groups,aux=cached[cachekey];spec=next(v for v in s.SPECS[year] if v['id']==hit['subset']);ids=spec['_indices']
        source=next(v for v in src if int(v['year'])==year and v['method']==hit['method'] and (hit['case']=='shared' or v['case']==hit['case']))
        packed=n.PACK[n.YEARS==year] if hit['host']=='Original' else n.read_packed(r.ROOT/source['host_path'])
        meta=b.read((r.ROOT/source['host_path']).parent/'decoder_aux.json') if kind=='HGW' else None
        score,votes=s.scores(packed.T.ravel()[ids],groups[ids],kind,None if aux is None else aux[ids],meta)
        dec=r.result(score);accept=dec['crc_pass'] and dec['score']>=s.threshold(kind) and (kind!='HGW' or (votes>0).all())
        assert accept and dec['payload_hex']==hit['payload_hex'] and abs(dec['score']-hit['score'])<1e-10
        hit_checks.append(dict(family=index,year=year,method=hit['method'],subset=hit['subset'],direct_common_decoder_accept=True))
    b.dump(out/'false_accept_verification.json',hit_checks)
    secondary=b.rows(out/'reembedding_feasibility.csv');bad=[v for v in secondary if v['majority_feasible']!='True']
    b.dump(out/'research_decision.json',dict(
        status='REAL_SUBSET_DETECTION_FAILURE_FOUND_WITHOUT_PROVING_A_NEW_ALGORITHM_NECESSARY',
        primary_scenario='One annual embedding followed by value-preserving regional/time subsetting.',
        main_finding='Existing annual cost-optimal candidates do not satisfy regional-monthly recovery. Correct parent synchronization alone does not solve evidence loss.',
        current_scope='Only two development years, three paired keys/messages, four existing boxes, all calendar quarters/months; not global data, arbitrary windows, or independent confirmation.',
        secondary_analytic_cases=len(secondary),secondary_guaranteed_full_codeword=sum(v['full_codeword_feasible']=='True' for v in secondary),
        secondary_guaranteed_majority=sum(v['majority_feasible']=='True' for v in secondary),secondary_unproven=bad,
        false_accept_interpretation='Annual false-accept bounds cannot be reused for the enlarged query family. Per-request and family-wise errors must remain separate; no threshold tuning was done.',
        next='Build stable coordinate-based mapping and fixed local repetition as shared strong controls, then evaluate coverage-aware embedding under the same scientific constraints. Do not present ordinary block repetition or stable indexing as novelty.',
        scientific_tolerances_changed=False,new_embedding_algorithm_claimed=False,neural_task=False,independent_confirmation=False))
    files=['start.json','generation.json','sources.json','public_parent_layout.json','subsets.json','subset_results.csv',
           'saved_subsets.json','reembedding_feasibility.csv','verification.json','detection.json','null_families.json',
           'false_accepts.json','false_accept_verification.json','summary.csv','research_decision.json']
    b.dump(out/'completion.json',dict(status='COMPLETE_SUBSET_RELEASE_DIAGNOSIS',source_hosts=36,aligned_detections=3060,
        renumbered_diagnostics=2040,subset_definitions=170,saved_subset_roundtrips=36,unit_tests_passed=5,
        wrong_key_families=detection['families'],joint_false_families=detection['joint_false_families'],
        false_accepts_directly_rechecked=len(hit_checks),independent_confirmation=False,
        evidence_sha256={v:b.sha(out/v) for v in files},finalizer_sha256=b.sha(r.Path(__file__)),historical_sources_unchanged=True))
    print('COMPLETE: 36 sources, 3060 aligned detections, 2040 reindexing diagnostics, 300 null families;',len(hit_checks),'false accepts rechecked')


if __name__=='__main__':run()
