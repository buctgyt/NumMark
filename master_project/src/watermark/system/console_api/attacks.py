"""CSV record attacks; public-data-only sampler, independent of watermark keys.

Attack semantics/grid follow common-record-attacks-v1. The sampler is explicitly
new for arbitrary CSV, not the historical numpy/index-array sampler.
"""
import csv
import io
from .codec import parse_csv, MAX_OUTPUT_BYTES
from .storage import InputError, sha

PROTOCOL='csv-record-attacks-v1'
SEED=20261112
LEVELS=[10,30,50,70,90]
MIX={10:(3,3,4),30:(10,10,10),50:(16,16,18),70:(20,20,30),90:(30,30,30)}
NAMES={'delete':'删除','update':'更新','replace':'替换','zero':'置零','multifaceted':'混合'}
DEFINITIONS={
 'delete':'删除选中记录并压紧剩余行；不补零、不恢复原位置。',
 'update':'用独立供体记录覆盖选中行的全部已登记可修改数值属性；保留标识及其他字段。',
 'replace':'以独立供体整条记录替换选中行，包括标识及受保护字段；这是攻击，不是水印嵌入。',
 'zero':'将选中行的全部已登记可修改数值属性置零；其他字段不变。',
 'multifaceted':'在不相交记录集上删除、更新和替换；比例沿用项目共同攻击定义。',
}


def mapping(count, data_sha256, attack, level, donor_count=0, donor_sha256=None):
    if attack not in NAMES or level not in LEVELS:raise InputError('攻击类型或强度未登记')
    # Nested selected positions for each input, shared across methods/parameters.
    prefix=f'{PROTOCOL}/{SEED}/{data_sha256}/'
    order=sorted(range(count),key=lambda i:(sha(f'{prefix}row/{i}'.encode()),i))
    groups={k:[] for k in ('deleted','updated','replaced','zeroed')}
    if attack=='multifaceted':
        nd,nu,nr=MIX[level];width=3*count//10
        groups.update(deleted=order[:count*nd//100],updated=order[width:width+count*nu//100],
                      replaced=order[2*width:2*width+count*nr//100])
    else:groups[{'delete':'deleted','update':'updated','replace':'replaced','zero':'zeroed'}[attack]]=order[:count*level//100]
    need=sorted(groups['updated']+groups['replaced']);donors={}
    if need:
        if not donor_count:raise InputError('更新或替换缺少独立供体数据')
        dp=f'{prefix}donor/{donor_sha256}/'
        if donor_count>=count:
            pool=sorted(range(donor_count),key=lambda i:(sha(f'{dp}{i}'.encode()),i))
            donors={str(i):pool[i] for i in need}
        else:donors={str(i):int(sha(f'{dp}{i}'.encode()),16)%donor_count for i in need}
    affected=set(sum(groups.values(),[]));deleted=set(groups['deleted'])
    return dict(**groups,donors=donors,original_rows=count,affected_rows=len(affected),
                actual_fraction=len(affected)/count,remaining_rows=count-len(deleted),
                seed=SEED,sampler='SHA-256 public input hash + row index; fixed seed; donor hash assignment',
                donor_sampling='without replacement if donor rows >= input rows; otherwise with replacement',
                position_index='zero-based data records, excluding header and empty physical lines')


def transform(raw, fields, selection, donor_raw=None):
    headers,physical,indices=parse_csv(raw)
    columns=[headers.index(f) for f in fields]
    dh,donor,di=parse_csv(donor_raw) if donor_raw is not None else (None,[],[])
    if donor_raw is not None and dh!=headers:raise InputError('供体表头或列顺序不一致')
    for pos in selection['updated']:
        row=donor[di[selection['donors'][str(pos)]]]
        for j in columns:physical[indices[pos]][j]=row[j]
    for pos in selection['replaced']:physical[indices[pos]]=donor[di[selection['donors'][str(pos)]]].copy()
    for pos in selection['zeroed']:
        for j in columns:physical[indices[pos]][j]='0'
    deleted={indices[i] for i in selection['deleted']}
    stream=io.StringIO(newline='');writer=csv.writer(stream,lineterminator='\n')
    writer.writerow(headers);writer.writerows(row for i,row in enumerate(physical) if i not in deleted)
    output=stream.getvalue().encode('utf-8')
    if raw.startswith(b'\xef\xbb\xbf'):output=b'\xef\xbb\xbf'+output
    if len(output)>MAX_OUTPUT_BYTES:raise InputError('攻击后 CSV 超过 12 MiB 上限',413)
    return output
