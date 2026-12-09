"""Join verified main-attack observations to existing total utility; no ranking."""
from pathlib import Path
import sys,json,csv,collections,statistics,time,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import common_attacks_v1 as c
from scripts.rp1 import common_attacks_inventory_v1 as inv
OUT=inv.OUT

def csvrows(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def save(name,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT/name,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
def metric(values,fn):return fn(values) if values else ''

def extra_science():
    result={}
    def values(obj,prefix=''):
        if isinstance(obj,dict):
            if 'mean' in obj and obj['mean'] is not None:
                yield prefix,'mean',obj['mean'],obj.get('unit','')
                if obj.get('mean_deviation') is not None:yield prefix,'mean_deviation',obj['mean_deviation'],obj.get('unit','')
            else:
                for k,v in obj.items():yield from values(v,prefix+'/'+k if prefix else k)
        elif isinstance(obj,(int,float)) and not isinstance(obj,bool):yield prefix,'value',obj,''
    for p in (ROOT/'results/rp1_protection_extension_v1').glob('*/complete.json'):
        r=c.msg.A.read(p);rr=[u for u in r['utilities'] if u.get('science_total')]
        if not rr:continue
        grouped=collections.defaultdict(list)
        for u in rr:
            for name,field,value,unit in values(u['science_total']):grouped[name,field,unit].append(value)
        summary='; '.join(f'{name}.{field}={statistics.mean(v):.8g} {unit}'.strip() for (name,field,unit),v in sorted(grouped.items()))
        result[r['config_id']]=dict(summary=summary,source=c.msg.rel(p),sha256=c.msg.A.sha(p),records=rr)
    return result

def main(workbook=False):
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=c.msg.A.read(c.CFG);ph=c.msg.A.sha(c.CFG)
    master={r['config_id']:r for r in csvrows(ROOT/'reports/rp1_protection_utility_master_v2/results_master.csv')}
    statuses=[];groups=collections.defaultdict(list);complete=collections.Counter();expected=collections.Counter();files={c.msg.rel(c.CFG):ph}
    for p in [ROOT/'reports/rp1_protection_utility_master_v2/results_master.csv',ROOT/'reports/rp1_protection_utility_master_v2/attacks_by_configuration.csv',OUT/'补测前逐配置清单.csv',Path(__file__),
              c.CFG.parent/'presence_cache_addendum.json',c.CFG.parent/'sdhsw_cache_addendum.json',c.OUT/'presence-cache-verification.json',c.OUT/'sdhsw-cache-verification.json']:
        if p.exists():files[c.msg.rel(p)]=c.msg.A.sha(p)
    for j in protocol['jobs']:
        expected[j['config_id']]+=1;p=c.path(j)/'complete.json';reused='reuse' in j
        records=[];status='缺失';observations=0;done=False
        if reused:
            assert c.msg.sha(j['reuse'])==protocol['sources'][j['reuse']]
            status='已有：复用Forest';done=True
        elif p.exists():
            rr=c.msg.A.read(p);assert rr['protocol_sha256']==ph
            records=rr['records'];status='已有：本轮补测';done=True;files[c.msg.rel(p)]=c.msg.A.sha(p)
        else:
            for q in c.path(j).glob('r*.json'):
                rr=c.msg.A.read(q);assert rr['protocol_sha256']==ph
                observations+=len(rr['observations'])
            if observations:status='缺失：部分完成'
        if done:complete[j['config_id']]+=1
        for rr in records:
            observations+=len(rr['observations'])
            unsupported=[a for a in c.ATTACKS if c.blocked(j,a)]
            assert len(rr['observations'])==(5-len(unsupported))*5*30,(j['config_id'],len(rr['observations']))
            identity=j.get('input_sha256') or rr.get('input_sha256') or master[j['config_id']]['input_sha256']
            idhash=j.get('ids_sha256','')
            shape=j.get('shape') or rr.get('shape') or master[j['config_id']]['input_shape']
            for a in rr['observations']:
                groupkey=(j['config_id'],identity,idhash,json.dumps(shape) if not isinstance(shape,str) else shape,a['attack'],a['level'])
                groups[groupkey].append((j,rr,a,c.msg.rel(p)))
        statuses.append(dict(任务ID=c.jobid(j),配置ID=j['config_id'],数据集=j['dataset'],方法=j['method'],功能=j['kind'],凭据=j.get('repeat','各3份'),状态=status,已计算攻击次数=observations,
            不支持攻击='、'.join(inv.ATTACKS[a] for a in c.ATTACKS if c.blocked(j,a)),来源=j.get('reuse',c.msg.rel(p))))
    rows=[]
    for key,items in sorted(groups.items()):
        cid,ih,idh,shape,attack,level=key;cost=master[cid];j=items[0][0];kind=j['kind'];aa=[a for _,_,a,_ in items]
        creds={(r['repeat'],r['source']) for _,r,_,_ in items}
        baseline={r['source']:r['clean'] for _,r,_,_ in items}
        row=dict(数据集=j['dataset'],名称=cost['dataset_name'],配置ID=cid,方法=j['method'],功能=kind,任务=j.get('purpose','message_recovery' if kind=='message' else 'presence_detection'),
            参数=cost['parameter_summary'],输入哈希=ih,ID哈希=idh,输入形状=shape,消息位数=cost['message_bits'],原始数据依赖=cost['original_required'],
            攻击单位='注册数值记录' if kind=='zero' else '完整原始样本',攻击=inv.ATTACKS[attack],攻击代码=attack,强度百分比=level,凭据数=len(creds),每份攻击种子数=30,观测数=len(aa),
            BER均值='',BER最小='',BER最大='',BER有效次数='',解码异常次数='',无攻击检出数='',无攻击凭据数=len(baseline),检出率='',篡改检出率='',正例有效次数='',核验异常次数='',
            错误密钥误报率='',错误密钥误报次数='',错误密钥有效次数='',错误密钥异常次数='',无效攻击次数='',
            输入总NRMSE=0 if kind=='zero' else cost['total_NRMSE_input'],模型指标=cost['ML_metric'],模型变化均值=cost['ML_change_mean'],模型状态=cost['ML_status'],科学总影响=cost['science_summary'],
            结果范围='原有凭据、固定输入和阈值下的条件性观察；非独立数据集重复',来源=';'.join(sorted({p for *_,p in items})))
        if kind=='message':
            values=[a['ber'] for a in aa if a['status']=='evaluated']
            row.update(BER均值=metric(values,statistics.mean),BER最小=metric(values,min),BER最大=metric(values,max),BER有效次数=len(values),解码异常次数=len(aa)-len(values))
            crc_count=sum(a.get('crc') is not None for a in aa)
            row['CRC核验次数']=crc_count if crc_count else ''
            row['CRC失败次数']=sum(a.get('crc') is False for a in aa) if crc_count else ''
        else:
            effective=[a for a in aa if kind!='zero' or a['effective_records']>0]
            positives=[a['positive'] for a in effective if a['positive']['status']=='evaluated'];nulls=[a['wrong_key'] for a in effective if a['wrong_key']['status']=='evaluated']
            accepts=sum(a['accepted'] is True for a in positives);rejects=sum(a['accepted'] is False for a in positives);false=sum(a['accepted'] is True for a in nulls)
            row.update(无攻击检出数=sum(v['accepted'] is True for v in baseline.values()),正例有效次数=len(positives),核验异常次数=len(effective)-len(positives),
                错误密钥误报率=false/len(nulls) if nulls else '',错误密钥误报次数=false,错误密钥有效次数=len(nulls),错误密钥异常次数=len(effective)-len(nulls),无效攻击次数=len(aa)-len(effective))
            if j.get('purpose')=='fragile_integrity':row['篡改检出率']=rejects/len(positives) if positives else ''
            else:row['检出率']=accepts/len(positives) if positives else ''
        rows.append(row)
    # Keep all previously integrated Forest configurations, not just the four
    # message methods selected for the recent extension panel.
    forest_rows=csvrows(ROOT/'reports/rp1_protection_utility_master_v2/attacks_by_configuration.csv')
    keys={(r['配置ID'],r['攻击代码'],r['强度百分比']) for r in rows}
    for a in forest_rows:
        if a['attack'] not in c.ATTACKS:continue
        k=(a['config_id'],a['attack'],int(float(a['level_percent'])))
        if k in keys:continue
        cost=master[a['config_id']]
        row=dict(数据集=cost['dataset'],名称=cost['dataset_name'],配置ID=cost['config_id'],方法=cost['method'],功能='message',任务='message_recovery',参数=cost['parameter_summary'],
            输入哈希=cost['input_sha256'],ID哈希='',输入形状=cost['input_shape'],消息位数=cost['message_bits'],原始数据依赖=cost['original_required'],攻击单位='完整原始样本',攻击=inv.ATTACKS[a['attack']],攻击代码=a['attack'],强度百分比=k[2],凭据数=3,每份攻击种子数=30,观测数=int(a['observations']),
            BER均值=a['BER_mean'],BER最小=a['BER_min'],BER最大=a['BER_max'],BER有效次数=a['BER_defined_observations'],解码异常次数=a['decoder_failures'],无攻击检出数='',无攻击凭据数=3,检出率='',篡改检出率='',正例有效次数='',核验异常次数='',错误密钥误报率='',错误密钥误报次数='',错误密钥有效次数='',错误密钥异常次数='',无效攻击次数='',
            输入总NRMSE=cost['total_NRMSE_input'],模型指标=cost['ML_metric'],模型变化均值=cost['ML_change_mean'],模型状态=cost['ML_status'],科学总影响=cost['science_summary'],结果范围='复用已审计Forest主实验；原攻击随机协议保留',来源=a['source'])
        rows.append(row)
    supplemental=extra_science()
    for row in rows:
        row.setdefault('CRC核验次数','');row.setdefault('CRC失败次数','')
        cid=row['配置ID']
        row['配置完成状态']=('已完成' if complete[cid]==expected[cid] else f'部分完成：{complete[cid]}/{expected[cid]}，暂不据此选择配置') if expected[cid] else '复用既有Forest结果'
        row['来源核验接受率']=row['检出率'] if row['任务']=='source_verification' else ''
        if row['任务']=='source_verification':row['检出率']=''
        row['无攻击接受数']=row.pop('无攻击检出数')
        extra=supplemental.get(row['配置ID'])
        row['后续补齐的科学总影响']=extra['summary'] if extra else ''
        row['补充科学结果来源']=extra['source'] if extra else ''
        if extra:files[extra['source']]=extra['sha256']
    c.write(OUT/'补充科学指标逐份原文.json',{k:v['records'] for k,v in supplemental.items()})
    save('共同攻击与用途结果.csv',rows);save('逐任务状态.csv',statuses)
    before=csvrows(OUT/'补测前逐配置清单.csv');after=[]
    current_observations=collections.Counter()
    for row in rows:current_observations[row['配置ID'],row['攻击代码']]+=int(row['观测数'])
    for r in before:
        s=r['补测前状态'];cid=r['配置ID']
        if s=='缺失' and expected[cid] and complete[cid]==expected[cid]:s='已有'
        after.append(dict(r,当前状态=s,当前已有强度百分比='10,30,50,70,90' if s=='已有' else r['已有强度百分比'],
            当前完整任务观测数=current_observations[cid,r['攻击代码']],
            当前说明='本轮全部既有凭据和预定种子已完成；结果与用途指标见共同攻击表。' if s=='已有' and r['补测前状态']=='缺失' else r['说明'],
            本轮任务完成=f'{complete[cid]}/{expected[cid]}' if expected[cid] else '本轮范围外'))
    save('当前逐配置清单.csv',after)
    summary=[]
    for did in sorted({r['数据集'] for r in after}):
        for code,label in inv.ATTACKS.items():
            g=[r for r in after if r['数据集']==did and r['攻击代码']==code];cnt=collections.Counter(r['当前状态'] for r in g)
            panel=[r for r in g if r['本轮范围']=='是'];pc=collections.Counter(r['当前状态'] for r in panel)
            summary.append(dict(数据集=did,名称=g[0]['名称'],攻击=label,已有=cnt['已有'],缺失=cnt['缺失'],不支持=cnt['不支持'],本轮配置已有=pc['已有'],本轮配置缺失=pc['缺失'],本轮配置不支持=pc['不支持']))
    save('当前数据集汇总.csv',summary)
    allcomplete=all(s['状态'].startswith('已有') for s in statuses)
    state=dict(status='complete' if allcomplete else 'running',updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        jobs=len(statuses),completed=sum(s['状态'].startswith('已有') for s in statuses),reused=sum('复用' in s['状态'] for s in statuses),
        newly_completed_observations=sum(s['已计算攻击次数'] for s in statuses if s['状态']=='已有：本轮补测'),
        partial_checkpoint_observations=sum(s['已计算攻击次数'] for s in statuses if not s['状态'].startswith('已有')),conditions=len(rows),
        protocol_sha256=ph,by_kind={k:dict(planned=sum(s['功能']==k for s in statuses),complete=sum(s['功能']==k and s['状态'].startswith('已有') for s in statuses)) for k in ('message','presence','zero')})
    c.write(OUT/'status.json',state);c.write(OUT/'source_manifest.json',files)
    if workbook:
        from scripts.rp1 import analyze_results_systematically_v1 as excel
        excel.OUT=OUT;excel.make_workbook([('当前数据集汇总',summary),('当前逐配置清单',after),('共同攻击与用途',rows),('逐任务状态',statuses),('补测前逐配置清单',before),('历史协议说明',csvrows(OUT/'历史协议说明.csv'))])
        (OUT/'三张系统分析表.xlsx').replace(OUT/'五类共同攻击清单与结果.xlsx')
    print(json.dumps(state,ensure_ascii=False),flush=True)
    return state

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workbook',action='store_true');args=p.parse_args();main(args.workbook)
