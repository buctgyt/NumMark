"""Retain failed independent confirmation; separate exploratory crop outcomes."""
from collections import defaultdict
import block_confirmation_v1 as k


def run():
    b,r,out=k.b,k.r,k.OUT
    if (out/'completion.json').exists():raise RuntimeError('Already completed')
    assert b.read(out/'verification.json')['status']=='PASS'
    assert b.read(out/'single_edit_witnesses.json')['status']=='PASS'
    det=b.read(out/'detection.json');assert det['status']=='COMPLETE'
    assert det['nulls_sha256']==b.sha(out/'null_families.json')
    nulls=b.read(out/'null_families.json')
    for name,value in det['counts'].items():
        actual=sum(any(z['flags'].values()) if name=='joint' else z['flags'][name] for z in nulls)
        assert actual==value and det['upper95'][name]==b.cp_upper(actual,len(nulls))
    for path,digest in b.read(out/'start.json')['hashes'].items():assert b.sha(r.ROOT/path)==digest,path
    for file in ['extraction.json','generation.json']:
        for path,digest in b.read(out/file)['hashes'].items():assert b.sha(out/path)==digest,path
    hosts=b.rows(out/'hosts.csv');primary=b.rows(out/'primary.csv');boundary=b.rows(out/'boundary.csv');summary=[]
    for year in k.b.read(k.REG)['years']:
        hh=[z for z in hosts if int(z['year'])==year]
        pp=[z for z in primary if int(z['year'])==year and z['host']=='marked']
        month=[z for z in pp if z['time_scale']=='month' and z['region']!='-1']
        summary.append(dict(year=year,hosts=len(hh),monthly_queries=len(month),monthly_recovered_and_accepted=sum(z['recovered_and_accepted']=='True' for z in month),
            all_queries=len(pp),all_queries_recovered_and_accepted=sum(z['recovered_and_accepted']=='True' for z in pp),
            science_preserved_hosts=sum(z['all_target_states_preserved']=='True' and all(int(z[c])==0 for c in z if c.startswith('event_')) for z in hh),
            physical_pass_hosts=sum(z['input_conditions_pass']=='True' for z in hh),
            changed_min=min(int(z['changed']) for z in hh),changed_max=max(int(z['changed']) for z in hh),
            RMS_min_C=min(float(z['RMS_C']) for z in hh),RMS_max_C=max(float(z['RMS_C']) for z in hh)))
    b.savecsv(out/'summary.csv',summary)
    gg=defaultdict(list)
    for z in boundary:
        if z['host']=='marked':gg[(z['family'],z['width'],z['policy'],z['days'] if z['family']!='spatial' else 'calendar_month')].append(z)
    br=[]
    for (family,width,policy,days),rr in gg.items():
        br.append(dict(family=family,width_degrees=width,policy=policy,days=days,queries=len(rr),
            recoveries=sum(z['recovered_and_accepted']=='True' for z in rr),
            payload_correct=sum(z['payload_recovered']=='True' for z in rr),
            has_complete_block=sum(int(z['complete_blocks'])>0 for z in rr),
            unsupported_without_complete_block=sum(int(z['complete_blocks'])==0 for z in rr) if policy=='complete_blocks_only' else 0))
    b.savecsv(out/'boundary_summary.csv',br)
    failed=[z for z in primary if z['host']=='marked' and z['recovered_and_accepted']!='True'];b.savecsv(out/'failed_primary.csv',failed)
    original_primary=sum(z['detector_accept']=='True' for z in primary if z['host']=='Original')
    original_boundary=sum(z['detector_accept']=='True' for z in boundary if z['host']=='Original')
    b.dump(out/'research_decision.json',dict(
        frozen_algorithm_confirmation_passed=not failed and all(z['science_preserved_hosts']==3 and z['physical_pass_hosts']==3 for z in summary) and det['upper95']['primary']<=.01 and original_primary==0,
        failed_primary_queries=len(failed),correct_key_Original_primary_accepts=original_primary,
        correct_key_Original_boundary_accepts=original_boundary,
        primary_summary=summary,detection=det,
        confirmed_gap='Frozen local masks exclude almost all choices in a hot Caribbean month; exact failure under these independent masks, not proof of joint science infeasibility.',
        crop_gap='Parity over partial groups is not preserved. Complete-block selection helps only requests containing an entire original block. Minimum arbitrary-crop scope remains undecided.',
        next_research='First compare less conservative directional budgets, sequential window checks/retry and conventional local coding on these failure cases; joint solver advantage remains unproved.',
        complex_algorithm_implemented=False))
    for z in hosts:assert b.sha(r.ROOT/z['host_path'])==z['host_sha256']
    b.dump(out/'completion.json',dict(status='COMPLETE_FROZEN_CONFIRMATION_AND_BOUNDARY_STUDY',
        scientific_independent_years=[2024,2025],confirmation_passed=False if failed else True,
        boundary_is_exploratory=True,frozen_parameters_unchanged=True,
        finalizer_sha256=b.sha(r.Path(__file__)),
        hashes={str(p.relative_to(out)):b.sha(p) for p in out.rglob('*') if p.is_file() and p.suffix in ['.json','.csv','.nc','.npy']}))
    print('Complete; confirmation failed queries',len(failed),'science',sum(z['science_preserved_hosts'] for z in summary),'/6',flush=True)


if __name__=='__main__':run()
