"""Acceptance of header recovery, adapter contracts and paired regression."""
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from watermark.system.web import extensions, qim_text
from watermark.system.web.lsb_text import IntegerLSB
from watermark.system.web.regression_task import group_split
from watermark.system.web.service import InputError
from test_watermark_generic_web import service, upload, execute, settings


def regression_csv(n=1200):
    rows = ['row_id,x,z,target']
    for i in range(n):
        x, z = i - 600, (i * 7) % 31
        rows.append(f'r{i},{x},{z},{2*x - 0.7*z + 4 + np.sin(i)/10}')
    return ('\n'.join(rows) + '\n').encode()


def regression_config(info, method='QIM'):
    return {'dataset_id': info['id'], 'column': 'x', 'strength': 2 if method == 'QIM' else 1,
            'method': method, 'preserve_integer': True, 'label_column': 'target', 'id_column': 'row_id',
            'message': '回归对照中文🙂', 'task': {'id': 'numeric_ridge_regression', 'label': 'target',
            'features': ['x', 'z'], 'seed': 42, 'test_fraction': 0.2}}


def test_header_error_can_be_reparsed_without_reupload_or_mutating_source(service):
    bad = upload(service, regression_csv(), {'header': 'no'})
    assert bad['warnings'][0]['code'] == 'possible_header'
    assert all(f['kind'] == 'text' for f in bad['fields'])
    pending = service.reimport(bad['id'], {'header': 'yes'})
    service.imports[pending['id']].result()
    good = service.dataset(pending['id'])
    assert good['rows'] == 1200 and not good['warnings']
    assert good['fields'][1]['kind'] == 'integer'
    assert good['source_sha256'] == bad['source_sha256']
    assert service.dataset(bad['id'])['rows'] == 1201
    assert execute(service, regression_config(good))['detection']['watermarked']['payload_ber'] == 0


@pytest.mark.parametrize('repeat', [1, 3])
def test_lsb_blind_extraction_damage_negative_integers_and_wrong_key(repeat):
    codec = IntegerLSB()
    original = np.arange(-1500, 1500, dtype=float)
    payload, key = '真实中文🙂消息'.encode(), b'a' * 32
    meta = qim_text.framing(len(payload), repeat)
    marked = codec.embed(original, payload, key, 1, repeat)
    assert np.max(np.abs(marked - original)) <= 1
    extracted = codec.extract(marked, key, 1, meta)  # No reference is passed.
    assert extracted['extracted_text'] == payload.decode()
    assert qim_text.evaluate_extraction(extracted, payload, repeat)['payload_ber'] == 0
    damaged = (marked.astype(np.int64) ^ 1).astype(float)
    assert qim_text.evaluate_extraction(codec.extract(damaged, key, 1, meta), payload, repeat)['payload_ber'] == 1
    assert qim_text.evaluate_extraction(codec.extract(marked, b'b'*32, 1, meta), payload, repeat)['payload_ber'] > 0


@pytest.mark.parametrize('method', ['QIM', 'LSB'])
def test_methods_run_regression_with_real_metrics_and_replay(service, method):
    report = execute(service, regression_config(upload(service, regression_csv()), method))
    assert report['configuration']['method'] == method
    assert report['detection']['watermarked']['payload_ber'] == 0
    assert report['task']['kind'] == 'regression'
    assert report['distortion']['protected_columns_unchanged']
    assert report['task']['evaluation_rows'] == 240
    path = service._run_dir(report['id'])
    predictions = np.genfromtxt(path / 'predictions.csv', delimiter=',', names=True)
    for side in ('original', 'watermarked'):
        error = predictions[side + '_prediction'] - predictions['target']
        assert report['task'][side]['mae'] == pytest.approx(np.abs(error).mean())
        assert report['task'][side]['rmse'] == pytest.approx(np.sqrt(np.mean(error**2)))
    assert report['task']['score_mae'] > 0
    assert report['task']['delta']['mae'] > 0
    train, test = np.load(path/'train_rows.npy'), np.load(path/'test_rows.npy')
    assert not set(train) & set(test) and len(train)+len(test) == 1200
    with np.load(path/'model.npz') as model:
        assert model['mean'][0] == pytest.approx(np.mean(train - 600))
    text = (path/'metrics.csv').read_text()
    assert 'mae' in text and 'accuracy' not in text
    assert 'rmse' in (path/'report.html').read_text()
    assert service.detect_upload(report['id'], service.download(report['id'], 'watermarked.csv'))['detection']['payload_ber'] == 0
    repeated = execute(service, {'source_run_id': report['id']})
    assert repeated['task'] == report['task']
    assert repeated['artifact_sha256'] == report['artifact_sha256']


@pytest.mark.parametrize('kind', ['classification', 'regression'])
def test_cross_method_comparison_reuses_exact_model_and_rows(service, kind):
    config = settings(upload(service), True) if kind == 'classification' else regression_config(upload(service, regression_csv()))
    first = execute(service, config)
    second = execute(service, {**config, 'method': 'LSB', 'strength': 1, 'evaluation_run_id': first['id']})
    assert second['model']['trained_in_this_run'] is False
    assert second['model']['model_sha256'] == first['model']['model_sha256']
    assert second['configuration']['model_artifacts'] == first['configuration']['model_artifacts']
    assert second['task']['original'] == first['task']['original']
    assert second['comparison']['run_id'] == first['id']
    assert second['detection']['watermarked']['payload_ber'] == 0
    assert second['distortion']['max_abs'] <= 1
    repeated = execute(service, {'source_run_id': second['id']})
    assert repeated['task'] == second['task']
    wrong = {**config, 'evaluation_run_id': first['id'], 'task': {**config['task'], 'seed': 7}}
    with pytest.raises(InputError, match='相同数据'):
        service.submit(wrong)
    model = service._run_dir(first['id'])/'model.npz'
    model.write_bytes(model.read_bytes() + b'corrupt')
    with pytest.raises(InputError, match='参照模型'):
        service.submit({**config, 'evaluation_run_id': first['id']})


@pytest.mark.parametrize('change', [{'strength': 2}, {'preserve_integer': False}, {'column': 'target', 'label_column': None, 'task': {'id': 'none'}}])
def test_lsb_rejects_invalid_carrier_and_parameters(service, change):
    config = regression_config(upload(service, regression_csv()), 'LSB')
    with pytest.raises(InputError):
        service.submit({**config, **change})


def test_regression_constant_targets_have_undefined_r2(service):
    raw = 'x,target\n' + '\n'.join(f'{i},3' for i in range(1200))
    info = upload(service, raw.encode())
    config = regression_config(info)
    config['id_column'] = None
    config['task']['features'] = ['x']
    result = execute(service, config)
    assert result['task']['original']['r2'] is None
    assert result['task']['delta']['r2'] is None
    assert result['task']['original']['mae'] < 1e-10


def test_regression_duplicate_groups_do_not_leak_even_with_different_targets():
    data = np.repeat(np.arange(100).reshape(-1, 1), 2, axis=0)
    train, test, groups = group_split(data, [0], 42, 0.2)
    assert groups == 100 and not set(data[train, 0]) & set(data[test, 0])


def test_registered_method_can_execute_without_runner_changes(service, monkeypatch):
    class Extra(extensions.LSBAdapter):
        def catalog(self):
            return {**super().catalog(), 'id': 'test_adapter', 'name': 'Extension contract check'}
    monkeypatch.setitem(extensions.METHODS, 'test_adapter', Extra())
    assert any(m['id'] == 'test_adapter' for m in service.catalog()['methods'])
    config = regression_config(upload(service, regression_csv()), 'LSB')
    config['method'] = 'test_adapter'
    assert execute(service, config)['detection']['watermarked']['payload_ber'] == 0
