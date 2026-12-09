#!/usr/bin/env python3
"""Read-only replay of saved perturbation inputs, extraction and task predictions.

Requires the original server workspace, including private keys (never exported).
Temporary task outputs are removed automatically; saved experiments are unchanged.
"""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from watermark.system.web import csv_data, extensions, research, qim_text
from watermark.system.web.service import checked_id, read_json
from watermark.system.web.research_service import compact


def verify(storage, batch_id):
    path = storage/'batches'/checked_id(batch_id)
    batch = read_json(path/'batch.json')
    if not batch.get('research'): raise ValueError('This batch does not use the repeated perturbation protocol')
    for name, sha in {**batch['compute_engine'], **batch['research_engine']}.items():
        if csv_data.file_hash(ROOT/name) != sha: raise ValueError(f'Engine changed: {name}')
    checked = []
    for row in batch['variants']:
        if not row.get('run_id'): continue
        run_path = storage/'runs'/checked_id(row['run_id'])
        report = read_json(run_path/'report.json');config=report['configuration']
        dataset_path=storage/'datasets'/checked_id(config['dataset_id'])
        info=report['dataset']
        if csv_data.file_hash(dataset_path/'input.csv')!=info['sha256']:raise ValueError('Dataset changed')
        if csv_data.file_hash(dataset_path/'numeric.bin')!=info['numeric_sha256']:raise ValueError('Numeric data changed')
        if csv_data.file_hash(run_path/'watermarked.csv')!=report['artifact_sha256']:raise ValueError('Marked CSV changed')
        if csv_data.file_hash(run_path/'carrier_rows.npy')!=config['carrier_rows_sha256']:raise ValueError('Carrier rows changed')
        for name,sha in config['model_artifacts'].items():
            if csv_data.file_hash(run_path/name)!=sha:raise ValueError(f'Model artifact changed: {name}')
        key=(storage/'keys'/f"{row['run_id']}.bin").read_bytes()
        if hashlib.sha256(key).hexdigest()[:16]!=config['key_id']:raise ValueError('Watermark key changed')
        data=csv_data.matrix(dataset_path,info);j=info['columns'].index(config['column'])
        original=np.array(data[:,j]);marked=csv_data.read_column(run_path/'watermarked.csv',config['column'],info['rows'],info['columns'])
        selected=np.load(run_path/'carrier_rows.npy',allow_pickle=False)
        codec=extensions.method(config['method']).codec(config)
        for condition in row.get('conditions',[]):
            if condition['status']!='completed' or condition['condition_id']=='clean':continue
            directory=path/'evaluations'/str(row['index'])/condition['condition_id']
            for name,sha in condition['artifacts'].items():
                if csv_data.file_hash(directory/name)!=sha:raise ValueError(f'Evaluation artifact changed: {name}')
            seed=research.noise_seed(batch['research']['seed'],row['repeat_index'])
            a=research.perturb(original,condition['condition'],seed,config['preserve_integer'],config['bounds'])[0]
            w=research.perturb(marked,condition['condition'],seed,config['preserve_integer'],config['bounds'])[0]
            with np.load(directory/'columns.npz',allow_pickle=False) as z:
                if not np.array_equal(a,z['original']) or not np.array_equal(w,z['watermarked']):raise ValueError('Perturbation replay mismatch')
            detected=compact(qim_text.evaluate_extraction(codec.extract(w[selected],key,config['strength'],config['watermark']),config['message'].encode(),config['repetition']))
            if detected!=condition['detection']:raise ValueError('Extraction replay mismatch')
            with tempfile.TemporaryDirectory(prefix='datamark-replay-') as temporary:
                output=Path(temporary)
                model,task,_=extensions.task(config['task']).evaluate(dataset_path,info,research.ColumnOverlay(data,j,a),w,config['column'],config['task'],output,lambda *_:None,run_path)
                for side in ('original','watermarked','delta'):
                    if task[side]!=condition['task'][side]:raise ValueError(f'Task metric replay mismatch: {side}')
                if csv_data.file_hash(output/'predictions.csv')!=condition['artifacts']['predictions.csv']:raise ValueError('Prediction replay mismatch')
            checked.append({'trial':row['index'],'condition':condition['condition_id'],'status':'identical'})
    if research.aggregate(batch)!=batch['aggregate']:raise ValueError('Aggregate mismatch')
    return {'batch_id':batch_id,'evaluations_checked':len(checked),'results':checked,'status':'passed'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch_id')
    parser.add_argument('--storage',type=Path,default=ROOT/'results/system_web_v1')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=verify(args.storage,args.batch_id)
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'batch_id':result['batch_id'],'evaluations_checked':result['evaluations_checked']}))

if __name__=='__main__':main()
