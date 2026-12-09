"""Local evidence catalog and immutable, replayable selection records."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import uuid
from pathlib import Path

from . import selection
from .service import ROOT, InputError, checked_id, now, read_json, write_json

EVIDENCE = ROOT / 'reports/rp1_use_selection_v1'
FILES = {'decision.json', 'evidence.json', 'manifest.json', 'comparison.csv'}


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_cell(value):
    if selection.finite(value): return value
    text = str(value) if value is not None else ''
    return "'" + text if text.lstrip().startswith(('=', '+', '-', '@')) else text


def csv_bytes(decision):
    out = io.StringIO(newline='')
    writer = csv.writer(out)
    writer.writerow(['configuration_id','group','status','metric','check','value','limit','unit','reason','mean','min','max','n','expected','scope'])
    for r in decision['results']:
        for c in r['checks'] or [dict(metric='',status='',reason='未设置用途限制')]:
            m = c.get('evidence') or {}
            writer.writerow([safe_cell(v) for v in [r['candidate']['id'],r['candidate']['group'],r['status'],c['metric'],c['status'],
                c.get('value'),c.get('limit'),c.get('unit'),c['reason'],m.get('mean'),m.get('min'),m.get('max'),m.get('n'),m.get('expected'),m.get('scope')]])
    return ('\ufeff' + out.getvalue()).encode('utf-8')


class SelectionService:
    def __init__(self, service, bundle_directory=EVIDENCE):
        self.service = service
        self.root = service.root / 'selections'
        self.bundle_directory = Path(bundle_directory)
        self._bundle = None
        self.engine = {p.name:file_sha(p) for p in (Path(selection.__file__),Path(__file__))}

    def bundle(self):
        if self._bundle is None:
            verification = read_json(self.bundle_directory / 'verification.json')
            path = self.bundle_directory / 'evidence.json'
            if file_sha(path) != verification['outputs']['evidence.json']:
                raise InputError('研究证据快照校验失败，请重新核查来源')
            bundle = read_json(path)
            if selection.sha(bundle) != verification['evidence_sha256']:
                raise InputError('研究证据内容校验失败')
            self._bundle = bundle
        return self._bundle

    def research_file(self, name):
        if name not in {'cases.json','candidate_changes.csv','threshold_sensitivity.csv','verification.json'}:
            raise InputError('不支持的验证文件')
        path=self.bundle_directory/name
        verification=read_json(self.bundle_directory/'verification.json')
        if name!='verification.json' and file_sha(path)!=verification['outputs'][name]:
            raise InputError('研究验证文件校验失败')
        return path

    def sources(self):
        batches=[]
        for path in sorted((self.service.root / 'batches').glob('*/batch.json')):
            b = read_json(path)
            if b.get('research') and b['status'] in ('completed','failed','interrupted'):
                batches.append(dict(id=b['id'],name=b.get('filename',b['id']),status=b['status'],created_at=b['created_at']))
        return dict(benchmark=selection.catalog(self.bundle()), batches=batches,
                    presets=read_json(self.research_file('cases.json'))['presets'])

    def _batch_evidence(self, batch_id):
        batch_id=checked_id(batch_id)
        path=self.service.root/'batches'/batch_id/'batch.json'
        b=read_json(path)
        if not b.get('research') or b['status'] not in ('completed','failed','interrupted'):
            raise InputError('请选择已经结束的重复实验批次；普通单次批次可先创建重复实验')
        dataset=self.service.dataset(b['configuration']['dataset_id'])
        # The serialized column catalog is authoritative; uploads never become code.
        columns=dataset.get('columns',[])
        fields=[c['name'] if isinstance(c,dict) else c for c in columns]
        if not fields:
            fields=list(dict.fromkeys([b['configuration']['column'],b['configuration']['label_column']]+b['configuration']['task']['features']+b['configuration'].get('protected_columns',[])))
        candidates=[]
        for p in b['parameters']:
            metrics={}
            for a in b.get('aggregate',[]):
                if a['parameter_index']!=p['parameter_index']: continue
                condition=a['condition']; prefix=condition['id']+':'
                stats=a['statistics']
                def add(name,label,unit,stat,factor=1,scope='full'):
                    values=[stat.get('min'),stat.get('max')]
                    transformed=[v*factor for v in values if selection.finite(v)]
                    metrics[prefix+name]=dict(label=condition['name']+' · '+label,unit=unit,
                        mean=stat.get('mean')*factor if selection.finite(stat.get('mean')) else None,
                        min=min(transformed) if len(transformed)==2 else None,max=max(transformed) if len(transformed)==2 else None,
                        n=stat.get('n',0) if a['completed']==a['expected'] and a['failed']==0 else 0,
                        expected=a['expected'],scope=scope,statistic='mean',source='batch.json#aggregate',condition=condition,
                        definition='同一固定模型、评分记录及配对扰动；总变化以干净原始数据为参照')
                add('ber','水印 BER','0–1',stats.get('payload_ber',{}),scope='input')
                add('distortion','水印增量 RMSE','嵌入字段单位',stats.get('incremental_rmse',{}),scope='input')
                for m in b['metric_schema']:
                    key=m['id']; high=m['higher_is_better']; factor=-1 if high else 1
                    unit={'target_units':'目标单位','dimensionless':'无量纲'}.get(m['unit'],m['unit'])
                    if unit=='fraction': factor*=100; unit='百分点'
                    for kind,label in [('delta','配对任务损失'),('total_delta','总任务损失')]:
                        add(kind+':'+key,label+' '+m.get('name',key),unit,stats.get(kind+'_'+key,{}),factor)
            trials=[v for v in b['variants'] if v['parameter_index']==p['parameter_index']]
            complete=len(trials)==b['research']['repeats'] and all(v['status']=='completed' for v in trials)
            # Single-column embedding guarantees other columns are untouched. Incomplete trials cannot certify the carrier.
            candidates.append(dict(id=batch_id+'/'+str(p['parameter_index']),dataset=b['configuration']['dataset_id'],dataset_name=b['filename'],
                method=p['method'],group=batch_id,input_sha256=b['input_sha256'],input_rows=b['dataset_rows'],
                message_bits=len(b['configuration']['message'].encode('utf-8'))*8,original_required=False,
                parameter_summary=f"{p['method']} · strength={p['strength']}",parameters=p,
                known_fields=fields,modified_fields=[b['configuration']['column']] if any(v.get('distortion',{}).get('modified_rows',0)>0 for v in trials) else [],
                fields_complete=complete,scope_counts={'full':[v.get('task',{}).get('evaluation_rows') for v in trials]},
                dependency=None,metrics=metrics,evidence=dict(batch_id=batch_id,batch_sha256=file_sha(path),
                    run_ids=[v.get('run_id') for v in trials],model_sha256=(b.get('baseline') or {}).get('binding',{}).get('model_sha256'))))
        return dict(protocol=selection.PROTOCOL,source=dict(kind='batch',id=batch_id,name=b['filename']),candidates=candidates,
            source_files={str(path.relative_to(self.service.root)) : file_sha(path)},notes=[
                '本批次使用已保存的同一固定模型与评分记录；相同重复中的扰动配对。任务损失统一为正值表示变差。',
                '配对任务损失：含水印且扰动的数据与同扰动原始数据比较。总任务损失：与干净原始数据比较。',
                '本批次未测量原生算法成本及局部用途指标；不可与 RP1 研究配置直接合并排名。'])

    def evidence(self, source):
        if not isinstance(source,dict): raise InputError('证据来源格式无效')
        if source=={'kind':'benchmark'}: return self.bundle()
        if set(source)=={'kind','id'} and source['kind']=='selection':
            identity=checked_id(source['id']); self.get(identity)
            saved=read_json(self.root/identity/'evidence.json')
            return {**saved,'source':dict(kind='selection',id=identity,name='保存的选择快照 '+identity,original_source=saved['source'])}
        if set(source)=={'kind','id'} and source['kind']=='batch': return self._batch_evidence(source['id'])
        raise InputError('证据来源无效')

    def inspect(self, source):
        return selection.catalog(self.evidence(source))

    def preview(self, payload):
        if not isinstance(payload,dict) or set(payload)!={'source','request'}:
            raise InputError('请提交证据来源与完整用途要求')
        full=self.evidence(payload['source'])
        request=selection.validate(payload['request'],full)
        evidence={**full,'candidates':[c for c in full['candidates'] if c['dataset']==request['dataset']]}
        return selection.evaluate(evidence,request),evidence

    def save(self, payload):
        decision,evidence=self.preview(payload)
        identity=uuid.uuid4().hex
        directory=self.root/identity
        directory.mkdir(parents=True)
        write_json(directory/'evidence.json',evidence)
        write_json(directory/'decision.json',decision)
        (directory/'comparison.csv').write_bytes(csv_bytes(decision))
        manifest=dict(id=identity,created_at=now(),protocol=selection.PROTOCOL,
            source=decision['source'],dataset=decision['request']['dataset'],counts=decision['counts'],
            files={name:file_sha(directory/name) for name in ('decision.json','evidence.json','comparison.csv')},
            engine=self.engine)
        write_json(directory/'manifest.json',manifest)
        return dict(id=identity,created_at=manifest['created_at'],decision=decision)

    def history(self):
        return sorted([read_json(p) for p in self.root.glob('*/manifest.json')],key=lambda r:r['created_at'],reverse=True)

    def get(self, identity):
        directory=self.root/checked_id(identity)
        manifest=read_json(directory/'manifest.json')
        # Always detect changed saved evidence before rendering a historical decision.
        if any(file_sha(directory/k)!=v for k,v in manifest['files'].items()):
            raise InputError('保存记录校验失败，不能作为选择依据')
        return dict(id=identity,created_at=manifest['created_at'],decision=read_json(directory/'decision.json'))

    def replay(self, identity):
        saved=self.get(identity)
        directory=self.root/checked_id(identity)
        manifest=read_json(directory/'manifest.json')
        engine=self.engine
        result=selection.evaluate(read_json(directory/'evidence.json'),saved['decision']['request'])
        equal=selection.canonical(result)==selection.canonical(saved['decision'])
        return dict(id=identity,status='verified' if equal and engine==manifest['engine'] else 'changed',
                    same_decision=equal,same_engine=engine==manifest['engine'],
                    scope='保存快照上的确定性筛选复算；不重新训练、预测或证明跨数据集推广')

    def export(self, identity, filename):
        if filename not in FILES: raise InputError('不支持的筛选导出文件')
        self.get(identity)
        return self.root/checked_id(identity)/filename
