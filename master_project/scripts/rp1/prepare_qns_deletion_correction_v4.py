"""Prepare and freeze correction metadata; synthetic tests only.

No run/worker operation exists here. Real-data extraction requires the user's
explicit exception to the already-executed-condition rule.
"""
import contextlib
import hashlib
import html
import io
import json
from pathlib import Path
import sys
import unittest
import numpy as np
from qns_deletion_receivers_v4 import METHODS, identity_manifest, locate

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_qns_deletion_correction_20261115_v4'
OLD=ROOT/'reports/rp1_robustness_20261115_v1'
BASE=ROOT/'reports/rp1_htru2_robustness_20261115_v2'
REVIEW=ROOT/'reports/rp1_htru2_robustness_review_20261115_v3'
CONFIG=ROOT/'configs/rp1/qns_deletion_correction_v4.json'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p):return str(Path(p).relative_to(ROOT))
def load(p):return json.loads(Path(p).read_text())
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'preparation_manifest.json').exists():
        raise RuntimeError('Already prepared; use --validate, not another preparation run')
    protected={}
    for root in [OLD,BASE]:
        protected.update(load(root/'run_manifest.json')['files'])
    protected.update(load(REVIEW/'source_manifest.json')['files'])
    protected.update(load(REVIEW/'delivery_manifest.json')['files'])
    for p,h in protected.items():
        if sha(ROOT/p)!=h:raise RuntimeError('Changed frozen file: '+p)
    # Only synthetic data is passed to the new extract function by this suite.
    import test_qns_deletion_receivers_v4 as tests
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(tests))
    dump(OUT/'synthetic_tests.json',dict(passed=result.wasSuccessful(),tests=result.testsRun,log=stream.getvalue(),new_real_data_extractions=0))
    if not result.wasSuccessful():raise RuntimeError('Synthetic tests failed')
    sources=[r for r in load(BASE/'sources.json') if r['method'] in METHODS]
    plans=[p for p in load(OLD/'datasets/htru2/attacks.json') if p['kind']=='delete_random' and p['level'] in [.1,.3,.5,.7,.9]]
    key=hashlib.sha256(b'K1-utility-20261114/key').digest()
    conditions=[];identity_info=[];mapping_checks=[]
    for row in sources:
        src=ROOT/row['source'];record=load(src/'result.json')
        idfile=src/'watermarked/row_ids.npy';ids=np.load(idfile,allow_pickle=False)
        public=np.array(['htru2/'+str(i) for i in ids])
        columns=record['mutable_columns']
        ident=identity_manifest(row['method'],public,columns,'htru2/S1')
        dest=OUT/'receivers'/row['method'];dest.mkdir(parents=True,exist_ok=True)
        dump(dest/'identity.json',ident)
        side=src/'extraction_side.json'
        params=dict(method=row['method'],quantum=record['quantum'],alpha=record['alpha'],identity=rel(dest/'identity.json'),
                    side_reference=rel(side) if side.exists() else None,
                    secret_key_rule='existing K1 root key; no new key or seed',information_bits=64)
        dump(dest/'parameters.json',params)
        identity_info.append(dict(method=row['method'],identity_bytes=(dest/'identity.json').stat().st_size,
                                  identity=rel(dest/'identity.json'),content='original public IDs, ordered fields, original context and method/revision; no original values or message'))
        full=locate(row['method'],public,columns,key,ident)
        reference={(int(i),int(j)):int(g) for i,j,g in zip(full['original_rows'],full['columns'],full['groups'])}
        for plan in plans:
            # Metadata lookup only. Do not load attacked.npy or call extract.
            received=public[plan['rows']]
            loc=locate(row['method'],received,columns,key,ident)
            differences=sum(reference[(int(i),int(j))]!=int(g) for i,j,g in zip(loc['original_rows'],loc['columns'],loc['groups']))
            assert differences==0
            mapping_checks.append(dict(method=row['method'],deleted_fraction=plan['level'],remaining_cells=len(loc['groups']),misassigned_cells=differences))
            original=OLD/'conditions'/row['id']/plan['id'];resultfile=original/'result.json';previous=load(resultfile)
            assert previous['status']=='completed'
            attacked=original/'attacked.npy'
            assert sha(attacked)==previous['attacked_sha256']
            conditions.append(dict(method=row['method'],deleted_fraction=plan['level'],remaining_records=len(received),
                original_source=row['source'],original_result=rel(resultfile),original_result_sha256=sha(resultfile),
                saved_attacked_array=rel(attacked),saved_attacked_sha256=sha(attacked),
                retained_original_rows=plan['rows'],original_ids=rel(idfile),original_ids_sha256=sha(idfile),
                receiver_parameters=rel(dest/'parameters.json'),status='awaiting_explicit_real_data_reextraction_authorization',
                previous_ber=previous['recovery']['ber'],corrected_ber=None))
            protected[rel(resultfile)]=sha(resultfile);protected[rel(attacked)]=sha(attacked)
        protected[rel(idfile)]=sha(idfile);protected[rel(src/'result.json')]=sha(src/'result.json')
        if side.exists():protected[rel(side)]=sha(side)
    assert len(conditions)==10 and len(mapping_checks)==10
    dump(OUT/'mapping_checks.json',mapping_checks)
    dump(OUT/'conditions_prepared.json',conditions)
    config=dict(version='4.0-preparation',methods=list(METHODS),scope='HTRU2 S1; existing alpha=0.01 carriers; deletion only',
                deleted_fractions=[.1,.3,.5,.7,.9],operation='receiver correction and synthetic validation',
                receiver='scripts/rp1/qns_deletion_receivers_v4.py',preparer=rel(Path(__file__)),
                conditions=rel(OUT/'conditions_prepared.json'),identity_information=identity_info,
                actual_data_execution_authorized=False,automatic_retry=False,
                authorization_reason='The ten identical experimental conditions already completed; AGENTS.md requires one execution per condition and forbids reruns under a new version.',
                proposed_exception='Only re-extract the ten saved attacked arrays once with the corrected receiver; preserve previous results; no embedding, attack generation, new seeds, training or predictions.',
                scoring='native final 64 information bits; missing/tied bits count as errors; original denominator64',
                implementation_scope='repair deletion localization of registered numerical profiles; no claim of original-paper reproduction',
                report=rel(OUT/'QIM_NSHGW_删除定位修正.html'))
    dump(CONFIG,config)
    verification=dict(status='PASS',synthetic_tests=result.testsRun,original_id_mapping_conditions=10,
                      misassigned_survivor_cells=0,protected_files=len(protected),new_real_data_extractions=0,
                      new_embedding=0,new_attacks=0,new_training=0,real_data_ber_status='not evaluated after correction')
    for p,h in protected.items():
        assert sha(ROOT/p)==h,p
    dump(OUT/'verification.json',verification)
    e=lambda x:html.escape(str(x))
    body='<h1>QIM、NSHGW删除定位已修正</h1><p class="lead">代码和合成验证已完成。两种方法都按原始记录ID保持消息位置；HTRU2五档删除的10组位置检查全部为零错位。尚未重新提取真实水印，修正后的BER待确认执行。</p>'
    body+='<table><tr><th>方法</th><th>原问题</th><th>本次修正</th></tr><tr><td>QIM</td><td>删除后对剩余单元重新均分64组。</td><td>按完整原始ID和字段重建原分组，只汇聚剩余单元的距离分数。</td></tr><tr><td>NSHGW</td><td>删除后按剩余长度重新生成分组置乱。</td><td>按原长度恢复置乱，通过ID找原位置，继续使用原预测器和峰值投票。</td></tr></table>'
    body+='<h2>已验证什么</h2><p>'+str(result.testsRun)+'项合成回归测试通过：完整输入及数值修改与旧原生提取一致；五档删除保持原消息位置；重排不改变结果；少于64个单元仍返回完整64位输出；某位全部载体丢失、全删除、原生平票均按擦除返回并计误码；非法ID和字段错序被拒绝。未新增纠错编码或CRC。</p>'
    body+='<p>HTRU2只检查公开ID到消息位置的映射，10个条件均为0错位。这证明定位修正正确，不等于已证明攻击后BER为0。</p>'
    body+='<h2>辅助信息</h2><p>接收端需要完整原始公开ID列表、字段顺序和原上下文；不保存原始数值或真实消息。该映射须在删除前保存并保持完整。NSHGW继续使用原预测器和峰值辅助文件。</p><ul>'
    body+=''.join('<li>'+e(r['method'])+'：新增ID/schema登记JSON '+str(r['identity_bytes'])+' 字节。</li>' for r in identity_info)+'</ul>'
    body+='<h2>真实数据验证：待确认的10个条件</h2><p>只对原有删除10%、30%、50%、70%、90%的保存数组各重新提取一次；沿用原消息、密钥、参数和独立BER评分。不会重新嵌入、生成攻击或训练模型。旧10项分数继续作为定位错误的诊断记录，新结果单独保存。</p><p>需要明确确认的原因：项目约定“同一实验条件只执行一次”，且这10个条件已经执行过。本次代码修正不自动视为重新提取授权。</p>'
    body+='<p><a href="synthetic_tests.json">合成测试记录</a> · <a href="mapping_checks.json">10项位置检查</a> · <a href="verification.json">核验记录</a> · <a href="conditions_prepared.json">待执行条件</a> · <a href="../rp1_htru2_robustness_review_20261115_v3/HTRU2_鲁棒性审查与汇总.html">已有鲁棒性结果</a></p>'
    style='body{font:16px/1.7 "Microsoft YaHei",sans-serif;max-width:1100px;margin:32px auto;padding:20px;color:#26323c}.lead{background:#eef4f8;padding:18px;font-size:18px}table{border-collapse:collapse;width:100%}td,th{padding:12px;border:1px solid #d4dce4;text-align:left}th{background:#eef4f8}h1,h2{color:#111}a{color:#175e91}'
    (OUT/'QIM_NSHGW_删除定位修正.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>QIM与NSHGW删除定位修正</title><style>'+style+'</style>'+body+'</html>')
    files=[CONFIG,Path(__file__),ROOT/'scripts/rp1/qns_deletion_receivers_v4.py',ROOT/'scripts/rp1/test_qns_deletion_receivers_v4.py']
    files += [p for p in OUT.rglob('*') if p.is_file()]
    dump(OUT/'preparation_manifest.json',dict(protected_files=protected,prepared_files={rel(p):sha(p) for p in files},real_data_execution_authorized=False))
    print(json.dumps(verification,ensure_ascii=False))


def validate():
    manifest=load(OUT/'preparation_manifest.json');count=0
    for section in ['protected_files','prepared_files']:
        for p,h in manifest[section].items():
            if sha(ROOT/p)!=h:raise RuntimeError('Changed file: '+p)
            count+=1
    print(json.dumps(dict(status='PASS',file_hash_checks=count,new_extractions=0)))


if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--validate']:validate()
    else:raise SystemExit('Use --prepare once or --validate; no real-data run operation is provided.')
