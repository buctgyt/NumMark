"""Small, real-data round trips for the DSIT numerical watermark adapters."""
import argparse
import csv
from html import escape
import hashlib
import importlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/'scripts/rp1'), str(ROOT/'src'), str(ROOT)]
from benchmark_contract_v1 import native_information_bits, require_admission, score_information_bits

R = ROOT/'reports'
INVENTORY = R/'rp1_six_dataset_robustness_protocol_20261122_v1'
DATASETS = {'HTRU2':'htru2', 'Dry Bean':'dry_bean', 'Electricity':'electricity_hourly_v3',
            'Tourism':'tourism_monthly_v3', '周海温':'oisst_v2_weekly_global_1990_2016',
            '日海温':'oisst_v21_daily_NE_Pacific'}
DATASET_NAMES = {'周海温':'Weekly_SST', '日海温':'Daily_SST'}
ZERO = {'PhiMark', 'CuiXu2020', 'Zhao2024-RSD'}
A = .01
KEY = hashlib.sha256(b'K1-utility-20261114/key').digest()
MSG = hashlib.sha256(b'K1-utility-20261114/message').digest()[:8]
mod = importlib.import_module

def read(p):
    return json.loads(Path(p).read_text())

def inventory():
    pairs = {}
    for f in ['carrier_inventory.csv','excluded_clean_conditions.csv']:
        with (INVENTORY/f).open(encoding='utf-8-sig') as stream:
            for r in csv.DictReader(stream):
                ds,m = r['数据集'],r['算法']
                if ds=='日海温' and r['区域']!='NE_Pacific': continue
                if ds not in ('Tourism','日海温') and r['用途阶段']!='S1': continue
                key = ds,m
                if key in pairs: continue
                pairs[key] = r
    return pairs

def folder(r):
    p = ROOT/(r.get('产物目录') or r['保护记录'])
    if p.name=='scpw_conditions.csv':
        return p.parent/'dry_bean'/r['实现版本']/'a0.01/S1'
    if p.name=='S1_summary.json':
        return p.parent/'S1/electricity'/r['算法']
    return p if p.is_dir() else p.parent

@lru_cache(None)
def sample(ds, tab_rows=512):
    d = DATASETS[ds]
    if ds in ('Dry Bean','HTRU2'):
        p = R/'rp1_k1_baselines_20261114'/d/'data'
        with np.load(p/'test.npz') as z, np.load(p/'train.npz') as tr:
            return dict(x=z['x'][:tab_rows].copy(), ids=z['row_id'][:tab_rows].copy(), sd=tr['x'].std(0),
                        features=read(ROOT/f'configs/rp1/k1_{d}_task_v1.json')['data']['features'],
                        source=str((p/'test.npz').relative_to(ROOT)))
    if ds=='Electricity':
        p=R/'rp1_k2_watermark_s1_20261115_v2_gpu'
        with np.load(p/'inputs.npz') as z: x,sd,mask=z['history'],z['training_sd'],z['mask']
        meta=read(p/'public_metadata.json'); names=meta['customer_names']; off=meta['start_index']; source=p/'inputs.npz'
    elif ds=='Tourism':
        p=R/'rp1_tourism_training_20261116_v1'; source=p/'train.npy'; x=np.load(source)
        with np.load(p/'public_metadata.npz') as z: sd,mask=z['sd'],z['mask']
        names=[r['series_name'] for r in read(p/'series.json')];off=0
    elif ds=='周海温':
        p=R/'rp1_k3_reconstruction_20261115_v1/baseline'; source=p/'observations.npy';x=np.load(source).T
        with np.load(p/'receiver_metadata.npz') as z: sd,names,off=z['sd'],z['sensor_grid'],int(z['week_indices'][0])
        mask=np.ones_like(x,bool)
    else:
        source=R/'rp1_k4_mhw_20261115_v1/inputs/NE_Pacific/arrays.npz'
        with np.load(source) as z: x,sd,names,off=z['original'].T,z['sd'],z['grid'],int(z['t'][0])
        mask=np.ones_like(x,bool)
    # Same public rule for every adapter. Keep 96 contiguous eligible observations per entity.
    rows=[]; starts=[]
    for i in range(len(x)):
        starts_i=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask[i],96).all(1))
        if len(starts_i) and sd[i]>0:
            rows.append(i);starts.append(int(starts_i[0]))
        if len(rows)==16:break
    if len(rows)!=16:raise ValueError('insufficient contiguous source observations')
    return dict(x=np.stack([x[i,s:s+96] for i,s in zip(rows,starts)]),sd=sd[rows],
                ids=[str(names[i]) for i in rows],offsets=[off+s for s in starts],source=str(source.relative_to(ROOT)))

def tabular(r,v,impl,adapter,payload):
    ds,m=r['数据集'],r['算法'];d=DATASETS[ds];p=folder(r)
    rec=read(p/'result.json'); ids=np.asarray([d+'/'+str(i) for i in v['ids']])
    default=[1,7,10,11,12,13,14,15] if ds=='Dry Bean' else [0,2,3,4,6,7]
    cols=rec.get('mutable_columns',[v['features'][i] for i in default])
    ix=[v['features'].index(c) for c in cols];x=v['x'][:,ix].copy(); sd=v['sd'][ix]
    q=np.asarray(rec.get('quantum',A*sd/10.5));side={};complete=True
    if m=='QIM':
        args=(ids,cols,KEY); ctx=d+'/S1';y=adapter.qim_embed(x,*args,payload,q,ctx)
        decode=lambda z:dict(bits=adapter.qim_extract(z,*args,q,ctx))
    elif m=='Li-T':
        y,_,_=adapter.li_embed(x,ids,KEY,payload,q)
        decode=lambda z:dict(bits=adapter.li_extract(z,ids,KEY,q))
    elif m in ('ATBaM','Li2005'):
        y,_,_=adapter.embed(impl,x,ids,KEY,payload,q)
        decode=lambda z:adapter.extract(impl,z,ids,KEY,q)
    elif m in ('Zhang2011','Gort2017','Huang2009','DCT2010'):
        y,_,side,_=adapter.embed(impl,x,ids,KEY,payload,q,sd)
        decode=lambda z:adapter.extract(impl,z,ids,KEY,q,sd,side)
    elif m=='Farfoura':
        y,side,_=adapter.embed(x,ids,cols,KEY,payload,q)
        decode=lambda z:adapter.extract(z,ids,cols,KEY,q,side)
    elif m=='SCPW':
        frozen=read(p/'extraction_side.json');cfg=adapter.native.Config(**frozen['config'])
        ref=v['x'][:,v['features'].index(rec['reference_column'])]
        changed,side,diag=adapter.embed(np.round(x[:,0],cfg.decimal_places),ref,v['ids'].astype(np.int64),
                  np.unpackbits(np.frombuffer(payload,np.uint8)),cfg,bytes.fromhex(frozen['key_hex']))
        y=changed[:,None];complete=bool(diag['complete'])
        decode=lambda z:adapter.extract(z[:,0],v['ids'].astype(np.int64),side)
    elif m=='PhiMark':
        y,side,_=adapter.register(x,cols,KEY,payload,read(p/'parameter_search.json')['parameters'])
        decode=lambda z:adapter.extract(z,cols,KEY,side)
    else:
        fit=read(R/'rp1_k1_remaining_20261115_v7/medical_training_fit'/d/'a0.01.json') if m=='Medical-CP' else None
        y,_,side,_=adapter.embed(impl,x,ids,KEY,payload,q,sd,A,fit)
        decode=lambda z:adapter.extract(impl,z,ids,KEY,q,sd,A,side)
    return x,y,lambda z:native_information_bits(impl,decode(z),len(payload)*8),complete,cols

def panel(r,v,impl,entry,adapter,payload):
    ds,m=r['数据集'],r['算法']; x=v['x'].copy();sd=v['sd']; mask=np.ones_like(x,bool)
    if m=='PhiMark':
        p=folder(r); params=read(p/'parameter_search.json')['parameters']; creds=read(p/'private_credentials.json')
        keys=(creds['key1'],creds['key2'])
        side,_=adapter.register(x.reshape(-1,1),['value'],*keys,np.unpackbits(np.frombuffer(payload,np.uint8)),params)
        def decode(z):return adapter.extract(z.reshape(-1,1),['value'],*keys,side)['bits']
        return x,x.copy(),decode,True,[]
    if m in ('QIM','Li-T','ATBaM','Li2005','Zhang2011','Gort2017','Huang2009','DCT2010'):
        cfg=read(ROOT/entry['config']);spec=next(t for t in cfg['methods'] if t['id']==impl)
        ids=[f'{n}/t{s+j}' for n,s in zip(v['ids'],v['offsets']) for j in range(x.shape[1])]
        args=(spec,(x/sd[:,None]).reshape(-1,1),ids,A)
        extra=('NE_Pacific',) if ds=='日海温' else ()
        marked,_,side,_=adapter.encode(*args,*extra,KEY,payload)
        y=marked.reshape(x.shape)*sd[:,None]
        def decode(z):return adapter.decode(spec,(z/sd[:,None]).reshape(-1,1),ids,A,*extra,KEY,side)
    else:
        # A sample has its own entity/time coordinates, size and calibration.
        if m in ('WATERMILL','Dataset-DWT','NSHGW'):
            params=mod('task_supplement_adapter_v1').params(x,sd,mask,A)
        else:
            params=mod('mhw_nine_adapter_v1').params(m,A,v['offsets']) if ds in ('日海温','周海温') else adapter.parameters(m,A,v['offsets'])
        k=hashlib.sha256(KEY+b'/dsit-demo/'+ds.encode()).digest()
        y,_,side,_=adapter.encode(m,x,sd,mask,k,payload,params)
        def decode(z):
            result=adapter.extract(m,z,sd,mask,k,params,side)
            return native_information_bits(impl,result,len(payload)*8) if isinstance(result,dict) else result
    return x,y,decode,True,[]

def dump_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--dataset',choices=[DATASET_NAMES.get(k,k) for k in DATASETS])
    ap.add_argument('--method');args=ap.parse_args()
    pairs=inventory(); methods=sorted({m for _,m in pairs}); datasets=[next(k for k in DATASETS if DATASET_NAMES.get(k,k)==args.dataset)] if args.dataset else list(DATASETS)
    if args.method and args.method not in methods:ap.error('可选方案 '+', '.join(methods))
    if args.method:methods=[args.method]
    out=Path(os.environ['NUMMARK_DEMO_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
    details=[];matrix=[];failures=[]
    for m in methods:
        line={'水印方案':m,'类型':'零水印' if m in ZERO else '修改型'}
        for ds in datasets:
            if (ds,m) not in pairs:
                line[ds]='无对应适配';continue
            r=pairs[ds,m];impl=r['实现版本'];stage='S2' if ds=='Tourism' else 'S3' if ds=='日海温' else 'S1'
            entry=require_admission(impl,DATASETS[ds],stage)
            adapter=mod(Path(entry['source']).stem if m!='PhiMark' or ds in ('Dry Bean','HTRU2') else 'watermark.benchmark.phimark_source_v1')
            v=sample(ds,2048 if m=='Shehab' and ds in ('Dry Bean','HTRU2') else 512);payload=MSG[:int(r.get('信息位数') or r['原始信息位数'])//8]
            dest=out/'carriers'/DATASET_NAMES.get(ds,ds)/m;dest.mkdir(parents=True)
            try:
                x,y,decode,complete,cols=(tabular(r,v,impl,adapter,payload) if ds in ('Dry Bean','HTRU2') else panel(r,v,impl,entry,adapter,payload))
                if x.shape!=y.shape or not np.isfinite(y).all():raise ValueError('invalid output shape or values')
                np.save(dest/'original.npy',x,allow_pickle=False)
                np.save(dest/'carrier.npy',y,allow_pickle=False)
                z=np.load(dest/'carrier.npy',allow_pickle=False)
                score=score_information_bits(decode(z),payload);changed=int(np.count_nonzero(x!=z))
                if m in ZERO and changed:raise ValueError('zero watermark altered data')
                e,L=score['errors'],score['information_bits'];line[ds]=f'{e}/{L}'+('（嵌入未完整）' if not complete else '')
                details.append(dict(数据集=ds,方案=m,实现=impl,类型=line['类型'],原始输入=v['source'],源码=entry['source'],
                    形状='×'.join(map(str,x.shape)),修改单元数=changed,参与单元数=x.size,原生嵌入完整=complete,
                    误码数=e,信息位数=L,擦除位数=score['erasures_counted_as_errors'],BER=score['ber'],
                    原消息=payload.hex(),提取位=''.join('?' if b==-1 else str(b) for b in score['extracted_bits']),载体=str((dest/'carrier.npy').relative_to(out))))
                meta=dict(source=v['source'],ids=list(map(str,v['ids'])),time_offsets=v.get('offsets'),fields=cols,implementation=impl,
                          source_config_record=str(folder(r).relative_to(ROOT)),carrier_sha256=hashlib.sha256((dest/'carrier.npy').read_bytes()).hexdigest())
                (dest/'provenance.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
            except Exception as exc:
                line[ds]='执行异常';failures.append(f'{ds} {m}: {exc!r}')
        matrix.append(line);print(m,'  ','  '.join(f'{ds} {line[ds]}' for ds in datasets),flush=True)
    dump_csv(out/'coverage_matrix.csv',matrix)
    if details:dump_csv(out/'condition_results.csv',details)
    headers=['水印方案','类型',*datasets]
    table=['<tr>'+''.join('<th>'+escape(k)+'</th>' for k in headers)+'</tr>']
    for row in matrix:
        cells=[]
        for k in headers:
            val=row[k]
            cls=('na' if val=='无对应适配' else 'ok' if val.startswith('0/') and '未完整' not in val else 'issue') if k in datasets else ''
            cells.append(f'<td class="{cls}">{escape(val)}</td>')
        table.append('<tr>'+''.join(cells)+'</tr>')
    (out/'demo_results.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>六组数据水印演示</title>'
        '<style>body{font:16px system-ui;margin:3vw;color:#142940}table{border-collapse:collapse}td,th{padding:7px 12px;text-align:left;border-bottom:1px solid #ddd}th{background:#eaf1f7}.ok{color:#146045}.issue{color:#913600}.na{color:#687480}p{max-width:65em}</style>'
        '<h1>六组真实数据上的无攻击水印演示</h1><p>每格显示误码数 / 信息位数。0/64 表示全部恢复；无对应适配表示未运行。零水印通过注册生成辅助信息，载体保持原值。</p>'
        '<p>本页展示固定小样本的现场结果。图 2、图 3、表 III 使用论文原实验的完整条件。</p>'
        '<p><a href="condition_results.csv">逐项结果与提取位</a> · <a href="coverage_matrix.csv">矩阵 CSV</a> · <a href="carriers/">原始及水印样本</a></p><table>'+''.join(table)+'</table></html>',encoding='utf-8')
    if failures:raise RuntimeError('\n'.join(failures))
    print(f'完成 {len(details)} 个实际演示组合。表内分数为误码数/原始消息位数。')
if __name__=='__main__':main()
