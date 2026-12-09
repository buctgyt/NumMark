"""Batch orchestration invariants and real regression example provenance."""
import csv
import io
import json
import sys
import threading
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from watermark.system.web.batch_service import Service
from watermark.system.web.service import InputError, write_json, read_json
from watermark.system.web.server import create_server
from watermark.system.web.examples import load_example
from test_watermark_generic_web import upload, settings, execute
from test_watermark_extensions_web import regression_csv, regression_config


@pytest.fixture
def service(tmp_path):
    s = Service(tmp_path / 'batch-workspace')
    yield s
    s.close()


def request(info, regression=False):
    return {'configuration': regression_config(info) if regression else settings(info, True),
            'qim_strengths': [1, 2, 4], 'include_lsb': True}


def run_batch(s, body):
    b = s.submit_batch(body)
    s.batch_futures[b['id']].result(timeout=90)
    return s.batch(b['id'])


@pytest.mark.parametrize('regression', [False, True])
def test_batch_binds_actual_predictions_targets_split_and_model(service, regression):
    info = upload(service, regression_csv() if regression else None)
    b = run_batch(service, request(info, regression))
    assert b['status'] == 'completed', b
    assert len(b['variants']) == 4
    assert [r['trained_in_this_run'] for r in b['variants']] == [True, False, False, False]
    assert len({r['model_sha256'] for r in b['variants']}) == 1
    assert len({r['test_rows_sha256'] for r in b['variants']}) == 1
    assert len({r['scoring_rows_targets_clean_predictions_sha256'] for r in b['variants']}) == 1
    assert len({r['key_id'] for r in b['variants']}) == 4
    originals = []
    for row in b['variants']:
        r = service.report(row['run_id'])
        assert row['paired_verified'] and row['detection']['payload_ber'] == 0
        assert row['task']['original'] == b['baseline']['metrics']
        assert row['task']['watermarked'] == r['task']['watermarked']
        assert row['distortion'] == r['distortion']
        originals.append(service.download(row['run_id'], 'original.csv'))
    assert all(raw == originals[0] for raw in originals)  # Never watermark a previous marked file.
    exported = list(csv.DictReader(io.StringIO(service.batch_export(b['id'], 'comparison.csv').decode('utf-8-sig'))))
    assert len(exported) == 4
    assert float(exported[1]['payload_ber']) == 0
    assert float(exported[1]['distortion_rmse']) == b['variants'][1]['distortion']['rmse']
    assert json.loads(service.batch_export(b['id'], 'comparison.json'))['id'] == b['id']


@pytest.mark.parametrize('change', [
    {'qim_strengths': [1, 1]}, {'qim_strengths': [1, 0]}, {'qim_strengths': [1, float('nan')]},
    {'qim_strengths': [1, True]}, {'qim_strengths': list(range(1, 21))}, {'include_lsb': 'yes'},
])
def test_preflight_rejects_entire_batch_before_creating_runs(service, change):
    body = request(upload(service)); body.update(change)
    with pytest.raises(InputError): service.submit_batch(body)
    assert not service.runs() and not service.batches()


def test_capacity_at_every_strength_and_lsb_contract(service):
    body = request(upload(service, regression_csv()), True)
    body['configuration']['bounds'] = [-600, 599]
    body['qim_strengths'] = [1, 550]
    with pytest.raises(InputError, match='容量不足'): service.submit_batch(body)
    assert not service.runs()
    body['configuration']['bounds'] = [None, None]
    body['configuration']['preserve_integer'] = False
    body['qim_strengths'] = [0.1, 0.2]
    with pytest.raises(InputError, match='LSB'): service.submit_batch(body)
    body['include_lsb'] = False
    assert run_batch(service, body)['status'] == 'completed'


def test_existing_evaluation_model_is_used_without_training(service):
    info = upload(service, regression_csv())
    original = execute(service, regression_config(info))
    body = request(info, True)
    body['configuration']['evaluation_run_id'] = original['id']
    b = run_batch(service, body)
    assert b['status'] == 'completed'
    assert all(not r['trained_in_this_run'] for r in b['variants'])
    assert b['baseline']['binding']['model_sha256'] == original['model']['model_sha256']
    (service._run_dir(original['id'])/'test_rows.npy').write_bytes(b'tampered')
    with pytest.raises(InputError, match='参照模型'): service.submit_batch(body)


def test_partial_failure_keeps_successful_rows_and_skips_no_metrics(service, monkeypatch):
    body = request(upload(service, regression_csv()), True)
    original = service._execute_generic
    def fail_second(run_id, config, key):
        if config['strength'] == 2:
            service._update(run_id, status='failed', error='injected disk failure', stage='failed')
        else:
            original(run_id, config, key)
    monkeypatch.setattr(service, '_execute_generic', fail_second)
    b = run_batch(service, body)
    assert b['status'] == 'partial'
    assert [r['status'] for r in b['variants']] == ['completed', 'failed', 'completed', 'completed']
    bad = b['variants'][1]
    assert bad['error'] == 'injected disk failure' and 'task' not in bad
    rows = list(csv.DictReader(io.StringIO(service.batch_export(b['id'], 'comparison.csv').decode('utf-8-sig'))))
    assert rows[1]['payload_ber'] == rows[1]['distortion_rmse'] == rows[1]['watermarked_mae'] == ''


def test_first_failure_does_not_silently_train_new_reference(service, monkeypatch):
    body = request(upload(service), False)
    monkeypatch.setattr(service, '_execute_generic', lambda rid, c, k: service._update(rid, status='failed', error='cannot train'))
    b = run_batch(service, body)
    assert b['status'] == 'failed' and b['baseline'] is None
    assert [r['status'] for r in b['variants']] == ['failed', 'skipped', 'skipped', 'skipped']
    assert len(service.runs()) == 1


def test_restart_preserves_completed_results_and_resolves_unfinished_rows(tmp_path):
    s = Service(tmp_path/'restart')
    body = request(upload(s), False)
    b = run_batch(s, body)
    s.close()
    path = s._batch_dir(b['id'])/'batch.json'
    snapshot = read_json(path)
    snapshot['status'] = 'running'
    snapshot['variants'][-1] = {**snapshot['variants'][-1], 'status': 'queued', 'run_id': None}
    write_json(path, snapshot)
    restarted = Service(s.root)
    try:
        got = restarted.batch(b['id'])
        assert got['status'] == 'interrupted'
        assert got['variants'][0] == b['variants'][0]
        assert got['variants'][-1]['status'] == 'interrupted'
        assert len(restarted.runs()) == 4
    finally: restarted.close()


def test_null_metrics_are_exported_empty_and_formula_text_is_inert(service):
    info = upload(service, ('x,target\n'+'\n'.join(f'{i},3' for i in range(1200))).encode())
    c = regression_config(info); c['id_column']=None; c['task']['features']=['x']; c['message']='=中文水印'
    b = run_batch(service, {'configuration':c, 'qim_strengths':[1], 'include_lsb':False})
    assert b['status'] == 'completed'
    row = next(csv.DictReader(io.StringIO(service.batch_export(b['id'],'comparison.csv').decode('utf-8-sig'))))
    assert row['watermarked_r2'] == row['delta_r2'] == ''
    assert row['extracted_text'].startswith("'=")


def test_real_bike_example_preserves_targets_without_leakage_and_runs(service):
    path, manifest = load_example('bike-regression')
    original = Path(__file__).resolve().parents[1]/manifest['provenance']['source_path']
    with original.open() as f: source = list(csv.DictReader(f))
    with path.open() as f: derived = list(csv.DictReader(f))
    assert len(derived) == len(source) == 17379
    assert all(r['cnt'] == s['cnt'] for r,s in zip(derived,source))
    assert all(abs(float(r['humidity_pct'])/100-float(s['hum'])) < 1e-12 for r,s in zip(derived,source))
    assert not {'casual','registered','hum'} & derived[0].keys()
    pending = service.import_example('bike-regression')
    service.imports[pending['dataset']['id']].result(timeout=60)
    info = service.dataset(pending['dataset']['id'])
    c = dict(pending['preset']); grid = c.pop('batch'); c['dataset_id'] = info['id']
    b = run_batch(service, {'configuration':c, **grid})
    assert b['status'] == 'completed', b['error']
    assert len(b['variants']) == 5
    assert b['provenance']['source_sha256'] == manifest['provenance']['source_sha256']
    assert b['provenance']['prepared_sha256'] == manifest['sha256']
    assert b['baseline']['metrics']['r2'] > 0  # Real target has a usable clean model.
    for row in b['variants']:
        assert row['detection']['payload_ber'] == 0 and row['task']['watermark_feature_used']
        predictions = np.genfromtxt(service._run_dir(row['run_id'])/'predictions.csv', delimiter=',', names=True)
        error = predictions['watermarked_prediction']-predictions['target']
        assert row['task']['watermarked']['rmse'] == pytest.approx(np.sqrt(np.mean(error**2)))


def test_http_batch_routes_stream_results_and_guard_forwarded_origin(service):
    info = upload(service)
    server = create_server(service,0)
    thread = threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    def call(method, path, body=None, origin='http://127.0.0.1:18765'):
        client = HTTPConnection('127.0.0.1',server.server_port)
        raw = json.dumps(body).encode() if body is not None else None
        client.request(method,path,raw,headers={'Host':'127.0.0.1:18765','Origin':origin,'Content-Type':'application/json'})
        response = client.getresponse(); result = (response.status,response.read());client.close();return result
    try:
        status, raw = call('POST','/api/batches/preview',request(info)); assert status == 200
        assert json.loads(raw)['total'] == 4 and not service.runs()
        status, raw = call('POST','/api/batches',request(info)); assert status == 202
        b = json.loads(raw);service.batch_futures[b['id']].result(timeout=60)
        assert call('GET','/api/batches')[0] == 200
        assert json.loads(call('GET',f"/api/batches/{b['id']}")[1])['status'] == 'completed'
        assert call('GET',f"/api/batches/{b['id']}/files/comparison.csv")[0] == 200
        assert call('GET',f"/api/batches/{b['id']}/files/secrets.bin")[0] == 400
        assert call('GET','/api/batches',origin='http://example.com')[0] == 403
        assert call('GET','/api/batches/not-an-id')[0] == 400
        assert call('POST','/api/examples/missing/import',{})[0] == 400
    finally:
        server.shutdown();server.server_close();thread.join()
