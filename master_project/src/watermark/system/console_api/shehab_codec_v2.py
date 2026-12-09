"""Versioned, bounded native-unit adapter. Legacy codec/core remain unchanged."""
import csv
import io
from decimal import Decimal
import numpy as np
from . import shehab_codec as legacy
from .codec import parse_csv, decimal_value, MAX_OUTPUT_BYTES
from .storage import InputError, sha

PROTOCOL='shehab-csv-bounded-v2'


def settings(store, task_id, original, field, data_sha256):
    """Derive scale only from the original fixed model's registered training rows."""
    from .utility_storage import UtilityStore
    us=UtilityStore(store);task=us.run(task_id)
    if task['kind']!='task' or task['status']!='completed' or task['condition']['dataset']['sha256']!=data_sha256 or field not in task['condition']['features']:
        raise InputError('尺度参考须为同一数据上已完成且读取该字段的固定模型任务')
    raw=us.artifact(task_id,'model.json')
    import json
    model=json.loads(raw);h,rows,ix=parse_csv(original)
    values=np.array([float(decimal_value(rows[ix[i]][h.index(field)])) for i in model['training_rows']])
    sd=float(values.std(ddof=0))
    if not np.isfinite(sd) or sd<=0 or not np.isfinite(8/sd):raise InputError('训练字段标准差必须为有限正数')
    return dict(profile='training-sd-v2',alpha_f=8/sd,training_sd=sd,sd_ddof=0,
                task_id=task_id,task_sha256=task['record_sha256'],model_sha256=sha(raw),training_rows=len(values))


def encode(raw,*,field,strength,message,key,id_field,value_min=None,value_max=None,solver_settings=None):
    h,rows,ix=parse_csv(raw)
    if len(ix)>20000 or len(message)>256 or set(message)!={'0','1'}:raise InputError('Shehab 行数、消息长度或比特类别不满足接口条件')
    m=legacy.core();pk=legacy.primary_keys(rows,ix,h.index(id_field));col=h.index(field)
    values=[decimal_value(rows[i][col]) for i in ix];x=np.array([float(v) for v in values])
    budget=Decimal(str(strength));bounds=[]
    for a in values:
        lo=a-budget if value_min is None else max(a-budget,Decimal(str(value_min)))
        hi=a+budget if value_max is None else min(a+budget,Decimal(str(value_max)))
        if not lo<=a<=hi:raise InputError('原始值不在允许范围内；不自动修正')
        bounds.append((lo,hi))
    lower=np.array([float(lo-a) for a,(lo,hi) in zip(values,bounds)])
    upper=np.array([float(hi-a) for a,(lo,hi) in zip(values,bounds)])
    setting=solver_settings or dict(profile='native-v2',alpha_f=8.)
    profile={**legacy.PROFILE,'alpha_f':setting['alpha_f']};groups=max(128,len(message))
    y,side,log=m.embed(pk,x,np.array([int(b) for b in message]),key.encode(),lower,upper,profile,m=groups,c=.75,minimum=10)
    adjustments=[];serialized=[]
    for pos,(i,a,b,(lo,hi)) in enumerate(zip(ix,values,y,bounds)):
        if not np.isfinite(b):raise InputError('求解器产生非有限数值')
        v=Decimal(str(float(b)));bounded=max(lo,min(hi,v))
        if bounded!=v:
            # Only float roundoff at an already constrained boundary; not a repair of infeasible results.
            tolerance=Decimal(str(16*np.finfo(float).eps*max(1.,abs(float(a)),abs(float(b)))))
            if abs(bounded-v)>tolerance:raise InputError('求解结果越过精确可行域；保留失败，不进行数值裁剪修复')
            adjustments.append(dict(row_index=pos,before=str(v),after=str(bounded),abs_change=str(abs(v-bounded))))
        if bounded!=a:rows[i][col]=format(bounded,'f')
        serialized.append(float(bounded))
    z=np.array(serialized);g=m.partitions(pk,key.encode(),groups)
    for p in log['partitions']:
        p.pop('bit',None)
        ids=np.flatnonzero(g==p['partition']);ids=ids[np.lexsort((pk[ids,2],pk[ids,1],pk[ids,0]))]
        if not len(ids):continue
        p.update(original_tail=m.tail(x[ids],.75),pre_serialization_tail=m.tail(y[ids],.75),post_serialization_tail=m.tail(z[ids],.75),
                 original_smooth=m.smooth(x[ids],.75,profile['alpha_f']),pre_serialization_smooth=m.smooth(y[ids],.75,profile['alpha_f']),
                 post_serialization_smooth=m.smooth(z[ids],.75,profile['alpha_f']))
    stream=io.StringIO(newline='');w=csv.writer(stream,lineterminator='\n');w.writerow(h);w.writerows(rows)
    output=stream.getvalue().encode();output=(b'\xef\xbb\xbf'+output) if raw.startswith(b'\xef\xbb\xbf') else output
    if len(output)>MAX_OUTPUT_BYTES:raise InputError('水印文件超过接口上限')
    context=dict(protocol=PROTOCOL,method='Shehab',field=field,id_field=id_field,headers=h,row_count=len(ix),message_length=len(message),
        strength=str(strength),sidecar=side,solver=profile,solver_settings=setting,core_sha256=sha(legacy.CORE.read_bytes()),
        value_min=value_min,value_max=value_max,partition_count=groups,serialization_clips=len(adjustments),
        solver_terminations={t:sum(p['termination']==t for p in log['partitions']) for t in {p['termination'] for p in log['partitions']}},
        adaptation='bounded native units; versioned solver alpha; no numerical scaling; only audited float-roundoff boundary serialization',
        extraction_dependencies=['watermarked CSV with stable IDs','key','fitted threshold and partition settings'],
        coding='raw bits; original partition votes; no additional CRC or ECC')
    return output,context,dict(**log,serialization_adjustments=adjustments,threshold_refitted_after_serialization=False)


def extract(raw,context,key):
    if context['protocol']!=PROTOCOL:raise InputError('提取协议不匹配')
    return legacy.extract(raw,context,key)
