"""Additive repeated trials and paired perturbation evaluations over saved runs."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from pathlib import Path
import numpy as np

from . import csv_data, extensions, research
from .batch_service import Service as BatchService, binding, paired_predictions_hash, TERMINAL
from .service import InputError, ROOT, read_json, write_json


def compact(detection):
    return {k: v for k, v in detection.items() if k not in ('coded_bits', 'decoded_frame_bits')}


class Service(BatchService):
    def __init__(self, directory, limits=None):
        super().__init__(directory, limits)
        self.research_engine = {str(Path(p).relative_to(ROOT)): csv_data.file_hash(p)
                                for p in (__file__, research.__file__)}
        # Parent marks unfinished trials on restart. Mark their conditions too;
        # completed clean/perturbed observations remain usable and unchanged.
        for path in self.batch_root.glob('*/batch.json'):
            batch = read_json(path)
            if batch.get('research') and batch['status'] == 'interrupted':
                for row in batch['variants']:
                    for condition in row.get('conditions', []):
                        if condition['status'] not in TERMINAL:
                            condition.update(status='interrupted', error='服务重启中断本次评价')
                batch['aggregate'] = research.aggregate(batch)
                self._save_batch(batch)

    def catalog(self):
        result = super().catalog()
        result['research_experiments'] = {'max_repeats': 20, 'max_trials': research.MAX_TRIALS,
            'max_evaluations': research.MAX_EVALUATIONS, 'protocol': research.PROTOCOL}
        return result

    def inspect_batch(self, body):
        if not isinstance(body, dict) or 'research' not in body:
            return super().inspect_batch(body)
        checked = super().inspect_batch({k: v for k, v in body.items() if k != 'research'})
        spec = research.validate(body['research'], checked['configuration']['preserve_integer'], checked['total'])
        parameters = [{**p, 'parameter_index': i + 1} for i, p in enumerate(checked['variants'])]
        # Bound accumulated artifacts, not only JSON input. Conservative estimate:
        # two full CSVs per trial, plus column arrays, predictions and indices.
        info = self.dataset(checked['configuration']['dataset_id'])
        source_size = (self._dataset_dir(info['id']) / 'input.csv').stat().st_size
        estimated = spec['trial_count'] * (3 * source_size + info['rows'] * (120 + 160 * (len(spec['conditions']) - 1)))
        if estimated > 8 * 1024**3:
            raise InputError('本批产物估算超过 8 GiB，请减少参数、重复次数或扰动档位')
        import shutil
        if estimated + 256 * 1024**2 > shutil.disk_usage(self.root).free:
            raise InputError('剩余磁盘空间不足以保存本批产物，请减少实验规模')
        return {**checked, 'research': spec, 'protocol': research.PROTOCOL, 'parameters': parameters,
                'key_policy': spec['key_policy'], 'research_engine': self.research_engine,
                'estimated_artifact_bytes': estimated,
                'variants': [{**p, 'repeat_index': r} for r in range(1, spec['repeats'] + 1) for p in parameters],
                'total': spec['trial_count'], 'aggregate': []}

    def batch(self, batch_id):
        batch = super().batch(batch_id)
        # Single run may already be finished while its perturbations are running.
        for row in batch['variants']:
            if row.get('conditions') and row['status'] == 'running':
                row['stage'] = 'perturbing'
        return batch

    def _execute_batch(self, batch_id):
        batch = self.batch(batch_id)
        if not batch.get('research'):
            return super()._execute_batch(batch_id)
        started = time.perf_counter()
        try:
            batch['status'] = 'running'
            if batch['reference_run_id']:
                batch['baseline'] = self._baseline(self.report(batch['reference_run_id']))
            for row in batch['variants']:
                row['conditions'] = [{'condition_id': c['id'], 'status': 'queued'} for c in batch['research']['conditions']]
            self._save_batch(batch)
            for row in batch['variants']:
                try:
                    config = {**batch['configuration'], 'method': row['method'], 'strength': row['strength']}
                    if batch['reference_run_id']: config['evaluation_run_id'] = batch['reference_run_id']
                    run = self.submit(config)
                    row.update(status='running', run_id=run['id'])
                    self._save_batch(batch)
                    self.futures[run['id']].result()
                    state = self.state(run['id'])
                    if state['status'] != 'completed': raise InputError(state.get('error') or '单次实验未完成')
                    report = self.report(run['id'])
                    current = binding(report, self._run_dir(run['id']))
                    if not batch['baseline']:
                        batch['baseline'] = self._baseline(report)
                        batch['reference_run_id'] = run['id']
                    if current != batch['baseline']['binding']:
                        raise InputError('模型、测试行、目标或原始预测不一致，禁止纳入比较')
                    row.update(paired_verified=True, detection=compact(report['detection']['watermarked']),
                        distortion=report['distortion'], task=report['task'], timings=report['timings'],
                        trained_in_this_run=report['model']['trained_in_this_run'], key_id=report['configuration']['key_id'],
                        model_sha256=report['model']['model_sha256'], artifact_sha256=report['artifact_sha256'],
                        test_rows_sha256=report['configuration']['model_artifacts']['test_rows.npy'],
                        scoring_rows_targets_clean_predictions_sha256=current['scoring_rows_targets_clean_predictions_sha256'])
                    row['conditions'][0] = self._clean_condition(report)
                    self._save_progress(batch)
                    for c, condition in zip(row['conditions'][1:], batch['research']['conditions'][1:]):
                        c['status'] = 'running'
                        self._save_progress(batch)
                        try:
                            result = self._perturbed(batch, row, report, condition)
                            # Common random numbers must produce identical control
                            # inputs and predictions for every parameter in a repeat.
                            for previous in batch['variants']:
                                if previous is row or previous['repeat_index'] != row['repeat_index']: continue
                                control = next((x for x in previous.get('conditions', [])
                                    if x['condition_id'] == condition['id'] and x['status'] == 'completed'), None)
                                if control and control['control_binding'] != result['control_binding']:
                                    raise InputError('同次重复的原始扰动对照不一致，禁止纳入比较')
                            c.update(result)
                        except Exception as e:
                            c.update(status='failed', error=str(e)[:600])
                        self._save_progress(batch)
                    row['status'] = 'completed'
                except Exception as e:
                    row.update(status='failed', error=str(e)[:600])
                    for c in row['conditions']:
                        if c['status'] not in TERMINAL: c.update(status='skipped', error='单次实验未完成')
                    if not batch['baseline']:
                        for pending in batch['variants']:
                            if pending['status'] == 'queued':
                                pending.update(status='skipped', error='首组未建立参照模型')
                                for c in pending['conditions']: c.update(status='skipped', error='首组未建立参照模型')
                        break
                finally:
                    self._save_progress(batch)
            all_conditions = [c for row in batch['variants'] for c in row['conditions']]
            completed = sum(c['status'] == 'completed' for c in all_conditions)
            batch['status'] = 'completed' if completed == len(all_conditions) else 'partial' if completed else 'failed'
            batch['error'] = None if batch['status'] == 'completed' else '部分评价未完成；失败项不计为零，请查看逐次明细'
        except Exception as e:
            batch.update(status='failed', error=str(e)[:600])
            for row in batch['variants']:
                if row['status'] not in TERMINAL: row.update(status='interrupted', error='批次停止执行')
                for c in row.get('conditions', []):
                    if c['status'] not in TERMINAL: c.update(status='interrupted', error='批次停止执行')
        finally:
            batch['wall_seconds'] = time.perf_counter() - started
            self._save_progress(batch)

    def _save_progress(self, batch):
        batch['aggregate'] = research.aggregate(batch)
        self._save_batch(batch)

    def _clean_condition(self, report):
        task = report['task']
        metrics = [m['id'] for m in task['metric_schema']]
        return {'condition_id': 'clean', 'status': 'completed', 'detection': compact(report['detection']['watermarked']),
                'controls': {k: compact(report['detection'][k]) for k in ('original', 'wrong_key')},
                'incremental_rmse': report['distortion']['rmse'], 'total_rmse': report['distortion']['rmse'],
                'task': {**task, 'attack_delta': research.difference(task['original'], task['original'], metrics),
                         'total_delta': task['delta']}, 'model_sha256': report['model']['model_sha256'],
                'test_rows_sha256': report['configuration']['model_artifacts']['test_rows.npy']}

    def _perturbed(self, batch, row, report, condition):
        started = time.perf_counter()
        config = report['configuration']
        self._check_engine(config)
        info, data = self._ready(config['dataset_id'], verify=True)
        run_path = self._run_dir(report['id'])
        if csv_data.file_hash(run_path / 'watermarked.csv') != report['artifact_sha256']:
            raise InputError('含水印文件已改变')
        if csv_data.file_hash(run_path / 'carrier_rows.npy') != config['carrier_rows_sha256']:
            raise InputError('载体行记录已改变')
        for name, sha in config['model_artifacts'].items():
            if csv_data.file_hash(run_path / name) != sha: raise InputError('模型或测试划分已改变')
        key = (self.root / 'keys' / (report['id'] + '.bin')).read_bytes()
        if hashlib.sha256(key).hexdigest()[:16] != config['key_id']: raise InputError('水印凭据已改变')
        column = info['columns'].index(config['column'])
        original = np.array(data[:, column])
        marked = csv_data.read_column(run_path / 'watermarked.csv', config['column'], info['rows'], info['columns'])
        seed = research.noise_seed(batch['research']['seed'], row['repeat_index'])
        a, a_meta = research.perturb(original, condition, seed, config['preserve_integer'], config['bounds'])
        w, w_meta = research.perturb(marked, condition, seed, config['preserve_integer'], config['bounds'])
        output = self._batch_dir(batch['id']) / 'evaluations' / str(row['index']) / condition['id']
        output.mkdir(parents=True, exist_ok=True)
        # Compact replacement columns instead of duplicating the entire CSV per
        # attack. Untouched fields and row alignment come from the bound dataset.
        np.savez_compressed(output / 'columns.npz', original=a, watermarked=w)
        with np.load(output / 'columns.npz', allow_pickle=False) as z:
            a, w = z['original'], z['watermarked']
        selected = np.load(run_path / 'carrier_rows.npy', allow_pickle=False)
        detection = compact(self._extract_generic(w[selected], key, config))
        controls = {'original': compact(self._extract_generic(a[selected], key, config)),
                    'wrong_key': compact(self._extract_generic(w[selected], hashlib.sha256(key + b'negative-control').digest(), config))}
        adapter = extensions.task(config['task'])
        model, task, timings = adapter.evaluate(self._dataset_dir(info['id']), info,
            research.ColumnOverlay(data, column, a), w, config['column'], config['task'], output,
            lambda *_: None, run_path)
        if model['trained_in_this_run'] or model['model_sha256'] != report['model']['model_sha256']:
            raise InputError('扰动评价不得重新训练或替换模型')
        for name, sha in config['model_artifacts'].items():
            if csv_data.file_hash(output / name) != sha: raise InputError('扰动评价的模型或划分不一致')
        target_hash = research.targets_hash(output / 'predictions.csv')
        if target_hash != research.targets_hash(run_path / 'predictions.csv'):
            raise InputError('扰动评价的测试行或真实目标不一致')
        metrics = [m['id'] for m in batch['metric_schema']]
        task.update(attack_delta=research.difference(task['original'], report['task']['original'], metrics),
                    total_delta=research.difference(task['watermarked'], report['task']['original'], metrics))
        result = {'condition_id': condition['id'], 'status': 'completed', 'condition': condition,
            'noise_seed': str(seed) if condition['kind'] == 'noise' else None,
            'detection': detection, 'controls': controls, 'task': task,
            'incremental_rmse': research.rmse(w, a), 'total_rmse': research.rmse(w, original),
            'perturbation': {'original': a_meta, 'watermarked': w_meta},
            'model_sha256': model['model_sha256'], 'test_rows_sha256': config['model_artifacts']['test_rows.npy'],
            'control_binding': {'column_sha256': hashlib.sha256(a.tobytes()).hexdigest(),
                                'predictions_sha256': paired_predictions_hash(output / 'predictions.csv')},
            'targets_sha256': target_hash, 'timings': {**timings, 'total_seconds': time.perf_counter() - started},
            'artifacts': {name: csv_data.file_hash(output / name) for name in ('columns.npz', 'predictions.csv')},
            'reconstruction': {'dataset_id': info['id'], 'input_sha256': info['sha256'], 'column': config['column'],
                               'rows': info['rows'], 'row_order': 'unchanged; zero-based array index',
                               'unchanged_columns': [c for c in info['columns'] if c != config['column']]}}
        write_json(output / 'report.json', {**result, 'run_id': report['id'], 'research_engine': batch['research_engine']})
        # The source run owns these immutable copies; their identities were
        # checked above, so only predictions and changed columns need new storage.
        for name in config['model_artifacts']: (output / name).unlink()
        result['artifacts']['report.json'] = csv_data.file_hash(output / 'report.json')
        return result

    def research_artifact(self, batch_id, index, condition_id, filename):
        b = self.batch(batch_id)
        if not b.get('research') or not index.isdigit() or str(int(index)) != index:
            raise InputError('无效的重复实验编号')
        row = next((r for r in b['variants'] if str(r['index']) == index), None)
        condition = next((c for c in (row or {}).get('conditions', []) if c['condition_id'] == condition_id), None)
        if not condition or condition['status'] != 'completed' or condition_id == 'clean':
            raise InputError('该扰动结果尚不可下载')
        if filename not in ('report.json', 'predictions.csv', 'columns.npz'):
            raise InputError('不允许下载该文件')
        path = self._batch_dir(batch_id) / 'evaluations' / index / condition_id / filename
        if filename in condition['artifacts'] and csv_data.file_hash(path) != condition['artifacts'][filename]:
            raise InputError('产物文件已改变')
        return path

    def batch_export(self, batch_id, filename):
        b = self.batch(batch_id)
        if not b.get('research') or filename == 'comparison.json':
            return super().batch_export(batch_id, filename)
        if filename not in ('comparison.csv', 'trials.csv'):
            raise InputError('不允许下载该批量文件')
        rows = []
        if filename == 'comparison.csv':
            for g in b.get('aggregate', []):
                row = {k: g[k] for k in ('method', 'strength', 'completed', 'expected', 'failed', 'ber_zero_count', 'full_message_count')}
                row['condition'] = g['condition']['name']
                for metric, value in g['statistics'].items():
                    row.update({f'{metric}_{k}': v for k, v in value.items()})
                rows.append(row)
        else:
            metrics = [m['id'] for m in b['metric_schema']]
            for trial in b['variants']:
                for c in trial.get('conditions', []):
                    row = {k: trial.get(k) for k in ('index', 'parameter_index', 'repeat_index', 'method', 'strength', 'run_id', 'key_id')}
                    row.update(condition=c['condition_id'], status=c['status'], error=c.get('error'), noise_seed=c.get('noise_seed'))
                    row.update({k: c.get('detection', {}).get(k) for k in ('payload_ber', 'payload_bit_errors', 'extracted_text', 'payload_hex', 'utf8_valid', 'crc_pass')})
                    for k in ('incremental_rmse', 'total_rmse', 'model_sha256', 'test_rows_sha256'): row[k] = c.get(k)
                    for side in ('original', 'watermarked', 'delta', 'attack_delta', 'total_delta'):
                        for metric in metrics: row[f'{side}_{metric}'] = c.get('task', {}).get(side, {}).get(metric)
                    rows.append(row)
        out = io.StringIO(newline='')
        fields = list(dict.fromkeys(k for r in rows for k in r)) or ['status']
        writer = csv.DictWriter(out, fieldnames=fields); writer.writeheader()
        for row in rows:
            writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(('=', '+', '-', '@')) else v for k, v in row.items()})
        return ('\ufeff' + out.getvalue()).encode('utf-8')
