#!/usr/bin/env python3
"""Prepare the two declared real cases from already downloaded official UCI ZIPs.

No fitting, outcome measurement or parameter search occurs in preparation.
"""
from pathlib import Path
import csv
from decimal import Decimal
import io
import json
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.system.web.service import write_json, now
from watermark.system.web.csv_data import file_hash


def prepare():
    raw=ROOT/'data/raw/purpose_independent_v1';out=ROOT/'data/derived/purpose_independent_v1'
    for name in ('spambase','abalone'):
        dest=out/name;dest.mkdir(parents=True,exist_ok=True)
        if (dest/'manifest.json').exists():
            raise SystemExit(f'{name} 已准备；不会覆盖已固定的案例配置')
        source=json.loads((raw/(name+'-source.json')).read_text())
        if file_hash(raw/(name+'.zip'))!=source['sha256']:raise ValueError('源 ZIP 哈希改变')
        with zipfile.ZipFile(raw/(name+'.zip')) as z:
            rows=list(csv.reader(io.StringIO(z.read(name+'.data').decode('ascii'))))
            if name=='spambase':
                names=[line.split(':')[0].strip() for line in z.read('spambase.names').decode().splitlines() if ':' in line and line.rstrip().endswith('continuous.') and not line.startswith('|')]
                assert len(names)==57 and len(rows)==4601
                headers=['row_id',*names,'spam'];derived=[[str(i),*r] for i,r in enumerate(rows)]
                carrier='capital_run_length_total';label='spam';features=names;task='numeric_ridge_holdout'
                transform='保留全部 4601 行与 57 个原始数值特征；增加仅用于标识的 row_id；目标 spam。'
            else:
                assert len(rows)==4177
                features=['length_ticks','diameter','height','whole_weight','shucked_weight','viscera_weight','shell_weight','sex_F','sex_I','sex_M']
                headers=['row_id',*features,'rings'];derived=[]
                for i,r in enumerate(rows):
                    ticks=Decimal(r[1])*1000
                    assert ticks==int(ticks) and Decimal(int(ticks))/1000==Decimal(r[1]) and r[0] in ('F','I','M')
                    derived.append([str(i),str(int(ticks)),*r[2:8],*[str(int(r[0]==s)) for s in ('F','I','M')],r[8]])
                carrier='length_ticks';label='rings';task='numeric_ridge_regression'
                transform='保留全部 4177 行；Length × 1000 精确转换为整数 length_ticks（1 tick = 0.001 原始数据单位，可逆）；Sex 固定 F/I/M 独热编码；移除原始 Length，目标为 Rings。未拟合数据变换。'
        assert all(len(r)==len(headers) and all(v.strip() for v in r) for r in derived)
        with (dest/'data.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(headers);w.writerows(derived)
        request={'configuration':{'dataset_id':'','column':carrier,'message':'用途验证','repetition':3,
          'task':{'id':task,'label':label,'features':features,'seed':20261104,'test_fraction':.2},
          'label_column':label,'id_column':'row_id','protected_columns':[label,'row_id'],'preserve_integer':True,'bounds':[0,None]},
          'parameters':[{'method':'QIM','strength':q} for q in (1,4,16)]+[{'method':'LSB','strength':1}],
          'research':{'repeats':3,'seed':20261104,'noise':[2],'rounding':[4]},
          'purpose':{'title':('邮件分类' if name=='spambase' else '鲍鱼环数回归')+' · 独立验收示例',
          'rationale':'在首次执行前固定的探索性示例要求，用于展示选择流程；不代表行业或业务标准。所有候选与失败均保留，验收不调参。',
          'task_metric':'macro_f1' if name=='spambase' else 'rmse','task_limit':1 if name=='spambase' else .1,
          'ber_limit':.1,'distortion_limit':4,'summary_mode':'mean'}}
        manifest={'id':name,'name':'Spambase · 真实分类' if name=='spambase' else 'Abalone · 真实回归','rows':len(rows),
          'source_page':source.get('page',source.get('source_page')),'source':source,'license':'CC BY 4.0',
          'transform':transform,'sha256':file_hash(dest/'data.csv'),'prepared_at':now(),'preset':request}
        write_json(dest/'manifest.json',manifest)
        print(name,len(rows),manifest['sha256'],flush=True)

if __name__=='__main__':prepare()
