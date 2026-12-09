"""Scientific pairing, saved artifacts, failures and old-protocol compatibility."""
import csv
import io
import json
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from watermark.system.web.research_service import Service
from watermark.system.web import research
from watermark.system.web.service import InputError, read_json, write_json
from watermark.system.web.csv_data import file_hash, read_column
from test_watermark_generic_web import upload, settings
from test_watermark_extensions_web import regression_csv, regression_config
from test_watermark_batch_web import run_batch


@pytest.fixture
def service(tmp_path):
    s = Service(tmp_path / 'research')
    yield s
    s.close()


def body(info, regression=True):
    return {'configuration': regression_config(info) if regression else settings(info, True),
            'qim_strengths': [1, 4], 'include_lsb': True,
            'research': {'repeats': 3, 'seed': 2026, 'noise': [2], 'rounding': [4]}}


@pytest.mark.parametrize('regression', [False, True])
def test_fixed_model_targets_paired_attacks_and_actual_extraction(service, regression):
    b = run_batch(service, body(upload(service, regression_csv() if regression else None), regression))
    assert b['status'] == 'completed', b['error']
    assert b['protocol'] == research.PROTOCOL and b['total'] == 9
    assert sum(r['trained_in_this_run'] for r in b['variants']) == 1
    assert len({r['key_id'] for r in b['variants']}) == 9
    assert len({r['model_sha256'] for r in b['variants']}) == 1
    assert len({r['test_rows_sha256'] for r in b['variants']}) == 1
    assert all(r['conditions'][0]['detection']['payload_ber'] == 0 for r in b['variants'])
    assert any(c['detection']['payload_ber'] > 0 for r in b['variants'] for c in r['conditions'][1:])
    info, data = service._ready(b['configuration']['dataset_id'])
    before = file_hash(service._dataset_dir(info['id']) / 'numeric.bin')
    col = info['columns'].index(b['configuration']['column'])
    for r in b['variants']:
        run_path = service._run_dir(r['run_id'])
        original = np.array(data[:, col])
        marked = read_column(run_path/'watermarked.csv', b['configuration']['column'],info['rows'],info['columns'])
        report = service.report(r['run_id'])
        key = (service.root/'keys'/f"{r['run_id']}.bin").read_bytes()
        selected = np.load(run_path/'carrier_rows.npy')
        for c in r['conditions'][1:]:
            path = service._batch_dir(b['id'])/'evaluations'/str(r['index'])/c['condition_id']
            saved = read_json(path/'report.json')
            assert saved['model_sha256'] == r['model_sha256']
            assert saved['test_rows_sha256'] == r['test_rows_sha256']
            assert saved['targets_sha256'] == research.targets_hash(run_path/'predictions.csv')
            with np.load(path/'columns.npz') as z:
                a,w = z['original'],z['watermarked']
            seed = research.noise_seed(b['research']['seed'],r['repeat_index'])
            # Same saved seed reproduces both input branches exactly.
            assert np.array_equal(a, research.perturb(original,c['condition'],seed,True,[None,None])[0])
            assert np.array_equal(w, research.perturb(marked,c['condition'],seed,True,[None,None])[0])
            if c['condition']['kind']=='noise':
                assert np.array_equal(a-original,w-marked)
            assert c['detection']['payload_ber'] == service._extract_generic(w[selected],key,report['configuration'])['payload_ber']
            assert c['artifacts']['columns.npz'] == file_hash(path/'columns.npz')
            predictions=list(csv.DictReader((path/'predictions.csv').open()))
            if regression:
                for side in ('original','watermarked'):
                    error=np.array([float(p[side+'_prediction'])-float(p['target']) for p in predictions])
                    assert c['task'][side]['rmse'] == pytest.approx(np.sqrt(np.mean(error**2)))
                    assert c['task'][side]['mae'] == pytest.approx(np.mean(abs(error)))
            else:
                for side in ('original','watermarked'):
                    assert c['task'][side]['accuracy'] == pytest.approx(np.mean([p[side+'_prediction']==p['target'] for p in predictions]))
            for m in [m['id'] for m in b['metric_schema']]:
                if c['task']['original'][m] is None: continue
                assert c['task']['delta'][m] == pytest.approx(c['task']['watermarked'][m]-c['task']['original'][m])
                assert c['task']['attack_delta'][m] == pytest.approx(c['task']['original'][m]-b['baseline']['metrics'][m])
                assert c['task']['total_delta'][m] == pytest.approx(c['task']['delta'][m]+c['task']['attack_delta'][m])
        # Every parameter sees the same perturbed clean control within a repeat.
        for c in r['conditions'][1:]:
            same=[x for row in b['variants'] if row['repeat_index']==r['repeat_index'] for x in row['conditions'] if x['condition_id']==c['condition_id']]
            assert all(x['control_binding']==c['control_binding'] for x in same)
    assert before == file_hash(service._dataset_dir(info['id'])/'numeric.bin')
    for g in b['aggregate']:
        values=[c['detection']['payload_ber'] for r in b['variants'] if r['parameter_index']==g['parameter_index'] for c in r['conditions'] if c['condition_id']==g['condition']['id']]
        assert g['statistics']['payload_ber']['mean']==pytest.approx(np.mean(values))
        assert g['statistics']['payload_ber']['sd']==pytest.approx(np.std(values,ddof=1))
        assert g['statistics']['payload_ber']['n']==3


@pytest.mark.parametrize('change', [
    {'repeats':0},{'repeats':True},{'seed':-1},{'seed':2.5},{'noise':[float('nan')]},
    {'noise':[1,1]},{'noise':[True]},{'rounding':[0.5]},{'rounding':'2'},
    {'repeats':20,'noise':[1,2,3,4],'rounding':[1,2,3,4]}, {'extra':1}
])
def test_invalid_research_is_atomic(service,change):
    request=body(upload(service,regression_csv()));request['research'].update(change)
    with pytest.raises(InputError):service.submit_batch(request)
    assert not service.runs() and not service.batches()


def test_seed_pairing_integer_rounding_and_clipping():
    x=np.arange(-10,11,dtype=float);cond={'kind':'noise','value':5}
    seed=research.noise_seed(2026,1)
    a,meta=research.perturb(x,cond,seed,True,[-10,10])
    assert np.equal(a,np.rint(a)).all() and np.all(abs(a)<=10)
    assert meta['clipped_rows']>0
    assert not np.array_equal(a,research.perturb(x,cond,research.noise_seed(2026,2),True,[-10,10])[0])
    rounded,_=research.perturb(np.array([-3.,-1.,1.,3.]),{'kind':'rounding','value':2},seed,True,[None,None])
    assert np.array_equal(rounded,[-4,0,0,4])  # ties to even, explicit protocol
    assert research.statistics([None,2],3)=={'n':1,'expected':3,'mean':2.,'sd':None,'min':2.,'max':2.}


def test_float_qim_and_unused_feature_control(service):
    info=upload(service,regression_csv())
    request=body(info);request.update(qim_strengths=[0.5],include_lsb=False)
    request['configuration'].update(preserve_integer=False)
    request['configuration']['task']['features']=['z']
    request['research'].update(repeats=2,noise=[0.25],rounding=[0.5])
    b=run_batch(service,request)
    assert b['status']=='completed', b['error']
    assert not b['watermark_feature_used']
    assert all(c['task']['delta']['rmse']==0 for r in b['variants'] for c in r['conditions'])


def test_failure_missingness_exports_and_restart(service,monkeypatch):
    request=body(upload(service,regression_csv()));request['research']['repeats']=2
    real=service._perturbed
    def fail(b,r,report,c):
        if r['repeat_index']==1 and c['kind']=='noise':raise OSError('injected failure')
        return real(b,r,report,c)
    monkeypatch.setattr(service,'_perturbed',fail)
    b=run_batch(service,request)
    assert b['status']=='partial'
    for g in b['aggregate']:
        if g['condition']['kind']=='noise':
            assert g['failed']==1 and g['completed']==1
            assert g['statistics']['payload_ber']['n']==1 and g['statistics']['payload_ber']['sd'] is None
    rows=list(csv.DictReader(io.StringIO(service.batch_export(b['id'],'trials.csv').decode('utf-8-sig'))))
    bad=[r for r in rows if r['status']=='failed']
    assert len(bad)==3 and all(r['payload_ber']==r['original_rmse']=='' for r in bad)
    assert len(list(csv.DictReader(io.StringIO(service.batch_export(b['id'],'comparison.csv').decode('utf-8-sig')))))==9
    # Interrupted perturbations retain the completed clean observation.
    snapshot=read_json(service._batch_dir(b['id'])/'batch.json')
    snapshot['status']='running';snapshot['variants'][0]['status']='running'
    snapshot['variants'][0]['conditions'][1]={'condition_id':'noise-1','status':'running'}
    write_json(service._batch_dir(b['id'])/'batch.json',snapshot)
    restarted=Service(service.root)
    try:
        restored=restarted.batch(b['id'])
        assert restored['status']=='interrupted'
        assert restored['variants'][0]['conditions'][0]==b['variants'][0]['conditions'][0]
        assert restored['variants'][0]['conditions'][1]['status']=='interrupted'
    finally:restarted.close()


def test_old_batch_unchanged_and_download_allowlist(service):
    request=body(upload(service,regression_csv()));del request['research']
    old=run_batch(service,request)
    assert old['protocol']=='shared-clean-model-holdout-single-trial-v1'
    assert 'research' not in old and old['status']=='completed'
    assert b'watermarked_rmse' in service.batch_export(old['id'],'comparison.csv')
    request['research']={'repeats':1,'seed':0,'noise':[],'rounding':[2]}
    b=run_batch(service,request);r=b['variants'][0]
    p=service.research_artifact(b['id'],'1','rounding-1','predictions.csv')
    assert p.is_file()
    with pytest.raises(InputError):service.research_artifact(b['id'],'1','../../keys','columns.npz')
    with pytest.raises(InputError):service.research_artifact(b['id'],'1','rounding-1','model.npz')
    p.write_text('tampered')
    with pytest.raises(InputError,match='改变'):service.research_artifact(b['id'],'1','rounding-1','predictions.csv')
    assert all(g['statistics']['payload_ber']['sd'] is None for g in b['aggregate'])


def test_undefined_r2_and_csv_formula_are_preserved(service):
    info=upload(service,('x,target\n'+'\n'.join(f'{i},3' for i in range(1200))).encode())
    request=body(info);request.update(qim_strengths=[1],include_lsb=False)
    request['configuration'].update(id_column=None,message='=中文')
    request['configuration']['task']['features']=['x']
    request['research'].update(repeats=1)
    b=run_batch(service,request)
    assert b['status']=='completed'
    assert all(g['statistics']['delta_r2']['n']==0 and g['statistics']['delta_r2']['mean'] is None for g in b['aggregate'])
    rows=list(csv.DictReader(io.StringIO(service.batch_export(b['id'],'trials.csv').decode('utf-8-sig'))))
    assert rows[0]['extracted_text'].startswith("'=") and rows[0]['watermarked_r2']==''
