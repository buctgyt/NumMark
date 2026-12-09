"""Independent saved-file science/decoder verification and descriptive report."""
import binascii
import json
from pathlib import Path
import time
import numpy as np
import netCDF4
import run_round1 as v


def blind_file(path,key,public,requested):
    """Decoder API contains no Original, expected payload or task information."""
    with netCDF4.Dataset(path) as ds:
        ds['sst'].set_auto_maskandscale(False)
        values=np.asarray(ds['sst'][:]);dates=np.asarray(ds['time'][:]).astype('datetime64[D]')
        ids=np.asarray(ds['indices'][:],np.int64)
    if len(np.unique(dates))!=len(dates) or len(np.unique(ids))!=len(ids):
        raise ValueError('Duplicate coordinates or dates')
    pks=(ids[:,None]+dates.astype(int)[None,:]*720*1440).ravel()
    groups=v.coordinate_groups(pks,key).reshape(len(ids),len(dates)).T
    all_ids=np.array(public['coordinates']['indices']);regions=np.array(public['coordinates']['region_id'])
    answers=[]
    for query in requested:
        extracted=[];observations=[];used=[]
        for block in query['blocks']:
            region=block//12+2;month=block%12+1;year=public['year']
            start=np.datetime64(f'{year}-{month:02d}','M');expected_dates=np.arange(start,start+1,dtype='datetime64[D]')
            expected_ids=all_ids[regions==region]
            if not np.isin(expected_dates,dates).all() or not np.isin(expected_ids,ids).all():continue
            cc=np.flatnonzero(np.isin(ids,expected_ids));dd=np.flatnonzero(np.isin(dates,expected_dates))
            x=values[np.ix_(dd,cc)].ravel();g=groups[np.ix_(dd,cc)].ravel()
            bits=np.zeros(240,np.int8);counts=np.zeros(240,int)
            for j in range(240):
                group=x[g==j];counts[j]=len(group)
                if len(group):bits[j]=np.bitwise_xor.reduce(group.astype(np.int64)&1)
            extracted.append(np.where(counts>0,2*bits-1,0));observations.append(counts>0);used.append(block)
        if not extracted:
            answers.append(dict(query=query['id'],supported=False,accepted=False,reason='no_complete_public_block'))
            continue
        counts=np.sum(observations,axis=0)
        scores=np.divide(np.sum(extracted,axis=0),counts,out=np.zeros(240),where=counts>0)
        triples=(scores>0).reshape(80,3);frame=(triples.sum(axis=1)>=2).astype(np.uint8)
        raw=np.packbits(frame).tobytes()
        crc=binascii.crc_hqx(raw[:8],0xffff)==int.from_bytes(raw[8:10],'big')
        agreement=float(((triples==triples[:,:1]).all(axis=1)&(scores.reshape(80,3)!=0).all(axis=1)).mean())
        eligible=bool((counts>0).all())
        floor=v.b.read(v.OUT/'threshold.json')['floor']
        answers.append(dict(query=query['id'],supported=True,accepted=bool(crc and eligible and agreement>=floor),
            crc=crc,eligible=eligible,agreement=agreement,payload=raw[:8].hex(),used_blocks=used))
    return answers


def verify():
    if (v.OUT/'verification.json').exists():raise RuntimeError('Verification already complete')
    v.initialize();start=time.monotonic();rows=v.b.rows(v.OUT/'hosts.csv')
    positives={(int(r['year']),r['case'],r['method'],r['query']):r for r in v.b.rows(v.OUT/'positive_detection.csv') if r['host']=='marked'}
    verified=[];crops=[];checkpoints=[];sampled=[]
    for row in rows:
        year=int(row['year']);path=v.ROOT/row['host_path'];assert v.b.sha(path)==row['host_sha256']
        back=v.n.read_packed(path);full=v.n.PACK.copy();dd=np.flatnonzero(v.n.YEARS==year)
        full[np.ix_(dd,v.ALL_CELLS)]=back
        unchanged=np.ones(full.shape,bool);unchanged[np.ix_(dd,v.ALL_CELLS)]=False
        assert np.array_equal(full[unchanged],v.n.PACK[unchanged])
        region_scores=[]
        recorded=v.b.read(path.parent/'region_metrics.json')
        for j,region in enumerate(v.CFG['regions']):
            actual=v.direct_metrics(full,year,region);expected=recorded[j]
            assert actual['hard_pass'] and actual['input_pass']
            for name,value in actual.items():
                if isinstance(value,np.ndarray):np.testing.assert_allclose(value,expected[name],atol=1e-12,rtol=1e-10)
                elif isinstance(value,float):np.testing.assert_allclose(value,expected[name],atol=1e-12,rtol=1e-10)
                else:assert value==expected[name],name
            region_scores.append(actual['SUL'])
        np.testing.assert_allclose(np.mean(region_scores),float(row['SUL']),atol=1e-12)
        case=next(c for c in v.CASES if c['id']==row['case']);key=v.key_for(case,year)
        public=v.b.read(v.OUT/f'public_layout_{year}.json')
        answers=blind_file(path,key,public,public['queries'])
        for ans in answers:
            ref=positives[year,row['case'],row['method'],ans['query']]
            assert ans['accepted']==(ref['detector_accept']=='True')
            assert ans['payload']==ref['recovered_payload']
            assert abs(ans['agreement']-float(ref['agreement']))<1e-14
        # Confirm full 240-bit word and minimum edit count, separately from CRC.
        _,pks,blocks,_,_=v.public_layout(year);groups=v.coordinate_groups(pks,key)
        original=v.n.PACK[dd][:,v.ALL_CELLS].T.ravel();obits,counts=v.extract_blocks(original,groups,blocks)
        bits,_=v.extract_blocks(back.T.ravel(),groups,blocks)
        truth=v.n.w.frame(bytes.fromhex(case['payload_hex']))[1]
        lower=int(np.count_nonzero(obits!=truth));full_word=bool(np.array_equal(bits,np.tile(truth,(24,1))))
        actual_edits=int(np.count_nonzero(back.T.ravel()!=original))
        if int(row['unresolved'])==0:
            assert full_word and actual_edits==lower
        for region in v.CFG['regions']:
            cells=np.flatnonzero(v.COORDS['region_id']==region)
            days=np.flatnonzero(v.n.DATES[dd].astype('datetime64[M]').astype(int)%12==0)
            query=next(q for q in public['queries'] if q['id']==f'r{region}_m01')
            variants=[('complete',cells,days)]
            if case['id']==v.CFG['cases'][0]:
                variants += [('partial_time',cells,days[:15]),('partial_space',cells[:len(cells)//2],days)]
            for kind,cc,tt in variants:
                cp=v.OUT/'crops'/str(year)/case['id']/row['method']/f'r{region}_{kind}.nc'
                v.save_host(cp,back[np.ix_(tt,cc)],v.n.DATES[dd][tt],{k:x[cc] for k,x in v.COORDS.items()})
                ans=blind_file(cp,key,public,[query])[0]
                if kind=='complete':
                    original_answer=next(z for z in answers if z['query']==query['id'])
                    assert ans==original_answer
                else:assert not ans['supported'] and not ans['accepted']
                crops.append(dict(year=year,case=case['id'],method=row['method'],region=region,kind=kind,
                                  path=str(cp.relative_to(v.ROOT)),sha256=v.b.sha(cp),**ans))
        verified.append(dict(year=year,case=case['id'],method=row['method'],science=True,
            independent_query_checks=len(answers),full_codeword=full_word,changed=actual_edits,fixed_mapping_lower_bound=lower))
        print('verified saved host',year,row['case'],row['method'],flush=True)
    # Single/pair labels are independently checked via complete science reruns.
    for year in v.CFG['years']:
        for region in v.CFG['regions']:
            st,cc,dd=v.state_for(year,region);data=np.load(v.OUT/'diagnosis'/f'{year}_r{region}.npz')
            for month in range(1,13):
                mask=(v.n.DATES[dd].astype('datetime64[M]').astype(int)%12+1)==month
                ids=np.argwhere(data['feasible']&mask[None,:,None])
                if not len(ids):continue
                # First/last action in a fixed index ordering, never selected by SUL.
                for di,t,c in [ids[0],ids[-1]]:
                    full=v.n.PACK.copy();full[int(dd[t]),int(cc[c])]+=(-1,1)[di]
                    actual=v.direct_metrics(full,year,region)
                    assert actual['hard_pass']
                    np.testing.assert_allclose(actual['components'],data['components'][di,t,c],atol=2e-9,rtol=2e-7)
                    sampled.append(dict(year=year,region=region,month=month,direction=int((-1,1)[di]),date=str(v.n.DATES[dd[t]]),cell=int(cc[c])))
            print('verified singleton samples',year,region,flush=True)
    pair_rows=v.b.rows(v.OUT/'pair_diagnostics.csv');pair_count=0
    for year in v.CFG['years']:
        for region in v.CFG['regions']:
            chosen=[z for z in pair_rows if int(z['year'])==year and int(z['region'])==region and z['joint_feasible']=='True']
            if not chosen:continue
            for row in [chosen[0],chosen[-1]]:
                t=int(np.flatnonzero(v.n.DATES==np.datetime64(row['date']))[0]);c=int(np.flatnonzero(v.n.C['indices']==int(row['global_index']))[0]);d=int(row['first_direction'])
                full=v.n.PACK.copy();full[t,c]+=d;full[t+1,c]-=d
                actual=v.direct_metrics(full,year,region);assert actual['hard_pass']
                np.testing.assert_allclose(actual['SUL'],float(row['pair_SUL']),atol=2e-9,rtol=2e-7);pair_count+=1
    # Recheck wrong-key sparse parity shortcut against full data for all files.
    for year in v.CFG['years']:
        _,pk,blocks,_,_=v.public_layout(year)
        key=v.hmac.new(v.n.ROOTKEY,v.CFG['detector']['null_domain'].format(stage='validation',index=0,year=year).encode(),v.hashlib.sha256).digest()
        groups=v.coordinate_groups(pk,key);original=v.n.PACK[v.n.YEARS==year][:,v.ALL_CELLS].T.ravel();base,counts=v.extract_blocks(original,groups,blocks)
        for row in rows:
            if int(row['year'])!=year:continue
            values=v.n.read_packed(v.ROOT/row['host_path']).T.ravel();changed=np.flatnonzero(values!=original)
            direct,_=v.extract_blocks(values,groups,blocks)
            flips=np.bincount((blocks*240+groups)[changed],minlength=24*240).reshape(24,240).astype(int)&1
            np.testing.assert_array_equal(direct,base^flips)
    v.assert_frozen()
    v.dump(v.OUT/'saved_crop_checks.json',crops)
    v.dump(v.OUT/'verification.json',dict(status='VERIFIED',verified_utc=v.now(),hosts=verified,
        complete_science_reruns=len(verified),independent_decoder_queries=sum(z['independent_query_checks'] for z in verified),
        saved_crops=len(crops),singleton_full_science_checks=len(sampled),pair_full_science_checks=pair_count,
        singleton_sample_locators=sampled,wrong_key_sparse_shortcut_checks=len(rows),
        seconds=time.monotonic()-start,scope='independent arithmetic and decoder checks; shared established scientific definitions, not a second ocean-science library'))


def report():
    v.assert_frozen();verification=v.b.read(v.OUT/'verification.json');det=v.b.read(v.OUT/'detection.json')
    hosts=v.b.rows(v.OUT/'hosts.csv');regions=v.b.rows(v.OUT/'region_metrics.csv');positives=v.b.rows(v.OUT/'positive_detection.csv')
    summaries=[];paired=[]
    for method in v.CFG['methods']:
        hh=[z for z in hosts if z['method']==method];pp=[z for z in positives if z['method']==method and z['host']=='marked']
        summaries.append(dict(method=method,hosts=len(hh),mean_SUL=float(np.mean([float(z['SUL']) for z in hh])),
            min_SUL=min(float(z['SUL']) for z in hh),max_SUL=max(float(z['SUL']) for z in hh),
            min_edits=min(int(z['changed']) for z in hh),max_edits=max(int(z['changed']) for z in hh),
            complete_queries=len(pp),recovered_accepted=sum(z['recovered_and_accepted']=='True' for z in pp),
            hard_pass=sum(z['hard_pass']=='True' for z in hh),unresolved=sum(int(z['unresolved']) for z in hh),
            mean_seconds=float(np.mean([float(z['seconds']) for z in hh])),
            mean_selection_seconds=float(np.mean([float(z['selection_seconds']) for z in hh]))))
    for year in v.CFG['years']:
        for case in v.CFG['cases']:
            selected={z['method']:z for z in hosts if int(z['year'])==year and z['case']==case}
            assert len({z['changed'] for z in selected.values() if z['unresolved']=='0'})<=1
            for method in v.CFG['methods']:
                score=float(selected[method]['SUL']);base=float(selected['margin_rule']['SUL'])
                paired.append(dict(year=year,case=case,method=method,SUL=score,
                    difference_from_margin=score-base,relative_reduction_from_margin=1-score/base if base else None))
    weights=[v.CFG['science']['SUL']['weights']]+v.CFG['science']['SUL']['weight_audit_only'];audits=[]
    for w in weights:
        for year in v.CFG['years']:
            for case in v.CFG['cases']:
                for method in v.CFG['methods']:
                    values=[np.dot(json.loads(z['components']),w) for z in regions if int(z['year'])==year and z['case']==case and z['method']==method]
                    audits.append(dict(weights=json.dumps(w),year=year,case=case,method=method,SUL=float(np.mean(values))))
    v.b.savecsv(v.OUT/'summary.csv',summaries);v.b.savecsv(v.OUT/'paired_comparison.csv',paired);v.b.savecsv(v.OUT/'weight_audit.csv',audits)
    # Standard standalone scientific figures, no generative image tools.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    methods=v.CFG['methods'];x=np.arange(len(methods))
    for year in v.CFG['years']:
        for case in v.CFG['cases']:
            yy=[float(next(z for z in hosts if int(z['year'])==year and z['case']==case and z['method']==m)['SUL']) for m in methods]
            axes[0].plot(x,yy,marker='o',alpha=.8,label=f'{year}/{case}')
    axes[0].set(xticks=x,xticklabels=methods,ylabel='Scientific Utility Loss',title='Same encoder, payload and edit counts')
    axes[0].tick_params(axis='x',rotation=20);axes[0].legend(fontsize=7)
    axes[1].bar(x,[z['mean_seconds'] for z in summaries]);axes[1].set(xticks=x,xticklabels=methods,ylabel='Seconds / annual host',title='Embedding + saving + full science audit')
    axes[1].tick_params(axis='x',rotation=20)
    fig.savefig(v.OUT/'comparison.png',dpi=180);fig.savefig(v.OUT/'comparison.pdf');plt.close(fig)
    diag=v.b.rows(v.OUT/'singleton_summary.csv');base=[z for z in diag if not z.get('stratum')]
    pairs=v.b.rows(v.OUT/'pair_diagnostics.csv')
    singleton_total=sum(int(z['single_feasible']) for z in base)
    pp=[z for z in paired if z['method']=='greedy_sul'];wins=sum(float(z['difference_from_margin'])<0 for z in pp)
    lines=['# RP2 首轮SUL：冻结协议、敏感性诊断与同编码器对照结果', '', '## Material Passport','',
        '- Origin Skill: academic-research-suite / experiment-agent','- Origin Mode: run + reproducibility validation',
        '- Origin Date: 2026-10-13（Asia/Shanghai）','- Verification Status: VERIFIED（下述实际复算范围）',
        '- Version Label: rp2_sul_round1_v1','',
        '本轮已完成冻结定义、真实数据候选诊断、四种同编码器对照、全成品复算和新的条件误报验证。没有训练选点模型，结果不构成学习有效性、全局最优或创新成立的证据。',
        '',f'两个开发年份2014/2020、两个热带研究区域422格点、每年三组配对密钥/消息；四方法共{len(hosts)}份年度成品。全年度嵌入后截取24区域月块及其季度/年度组合，每成品35个正式请求。',
        '', '## 协议与评分','',
        '冻结协议：[定义](/home/gaoyutao/OISSTv2/docs/RP2_SUL_Round1_Protocol_v1.0.md)、[配置](/home/gaoyutao/OISSTv2/configs/rp2_sul/round1_v1.json)、[冻结哈希](/home/gaoyutao/OISSTv2/results/rp2_sul_v1/freeze.json)。',
        '', 'SUL分别衡量区域平均SST、MHW事件平均/峰值强度、DHW连续量变化。三组等权，两区域等权。q与12q仅作量纲尺度，不是科学安全容差。严格事件状态、原整数保存和逐点err是独立硬约束。',
        '', '## 同编码器结果','', '| 方法 | 年度平均SUL | 年度SUL范围 | 每成品修改数 | 提取并接受 | 科学硬约束通过 | 平均成品耗时(s) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for z in summaries:
        lines.append(f"| {z['method']} | {z['mean_SUL']:.8g} | {z['min_SUL']:.8g}—{z['max_SUL']:.8g} | {z['min_edits']}—{z['max_edits']} | {z['recovered_accepted']}/{z['complete_queries']} | {z['hard_pass']}/{z['hosts']} | {z['mean_seconds']:.2f} |")
    lines += ['',f'真实SUL贪心相对方向性余量规则在{wins}/{len(pp)}个年度/消息配对中损失更低；逐配对差值及比例见[配对表](/home/gaoyutao/OISSTv2/results/rp2_sul_v1/paired_comparison.csv)。该计数是开发描述，不是独立样本显著性检验。',
        '', 'random为固定随机顺序，margin_rule最大化方向余量，static_sul使用Original单点真实损失，greedy_sul更新累计修改后的真实损失。成功情况下四方法修改数完全相同，全部240编码位正确；差异不来自减少消息量或削弱重复编码。greedy_sul没有全局最优保证，也不是学习模型。',
        '', '![同编码器比较](/home/gaoyutao/OISSTv2/results/rp2_sul_v1/comparison.png)',
        '', '## 敏感性与组合修改','',
        f'全部物理且逐点科学条件允许的方向均计算单点真实SUL；其中{singleton_total:,}个方向通过Original上的完整窗口检查。按年月、区域及MHW/HotSpot状态分层，详见[单点摘要](/home/gaoyutao/OISSTv2/results/rp2_sul_v1/singleton_summary.csv)，完整数组在[diagnosis](/home/gaoyutao/OISSTv2/results/rp2_sul_v1/diagnosis)。',
        '', f"双点诊断包含{len(pairs)}个预定相邻日期反向修改组合，{sum(z['joint_feasible']=='True' for z in pairs)}个通过共同窗口条件。组合损失与单点损失之和的差见[双点表](/home/gaoyutao/OISSTv2/results/rp2_sul_v1/pair_diagnostics.csv)。RMS聚合本身也非加性，不将此差异独自解释为新物理机制。",
        '', '## 检测及验证','',
        f"共享一致性门槛{det['floor']:.12g}，由30组新校准密钥及正确密钥Original确定，未使用标记正例选择门槛。随后{det['families']}组全新错误密钥族在{det['formal_queries']:,}个正式查询中产生{det['false_families']}个联合误接受族；95%单侧条件上界{100*det['conditional_joint_upper95']:.4f}%。正确密钥Original误接受{det['correct_key_original_accepts']}。不能把查询数作为独立置信区间分母。",
        '',f"验证覆盖{verification['complete_science_reruns']}份成品完整科学重算、{verification['independent_decoder_queries']}项独立XOR/CRC提取、{verification['saved_crops']}个保存裁剪、{verification['singleton_full_science_checks']}个单点与{verification['pair_full_science_checks']}个双点的完整科学复算，以及所有成品的错误密钥稀疏奇偶更新复核。科学定义沿用已有实现；不是另一套海洋科学库的全量交叉验证。",
        '', '部分日期或半区域裁剪按冻结几何规则标记不支持，不重新嵌入，也不计为正常提取成功。这轮仅支持完整区域自然月及其组合，未解决自由裁剪。',
        '', '## 解释边界与下一步','',
        '本轮仅在日尺度两个已有开发年份建立改善空间和搜索成本证据。没有周尺度SUL、固定神经网络任务或重新训练实验，没有新年份确认。候选允许性是事件保持的充分条件；无可行候选不证明最终科学任务无解。分数变小也不代表所有科学用途都更好。',
        '', '三个额外权重组合仅对已有成品复评分，见[权重审计](/home/gaoyutao/OISSTv2/results/rp2_sul_v1/weight_audit.csv)；不得根据它们重新选择定义。保留所有分项，特别是HotSpot和MHW累计强度等未入总分的量。',
        '', '单点诊断和贪心轨迹可作为后续学习的候选数据，但须先重新划分时间块并审计参考/上下文依赖；本轮两个年份都已成为开发证据。下一轮应检验学习模型能否在独立数据上接近真实搜索且降低含标签生成、训练和复核在内的总成本。',
        '', '## 复现','', '```bash',
        '.venv/bin/python scripts/rp2_sul/test_core.py',
        '.venv/bin/python scripts/rp2_sul/run_round1.py freeze',
        '.venv/bin/python scripts/rp2_sul/run_round1.py diagnose',
        '.venv/bin/python scripts/rp2_sul/run_round1.py generate',
        '.venv/bin/python scripts/rp2_sul/run_round1.py detect',
        '.venv/bin/python scripts/rp2_sul/verify_report.py verify',
        '.venv/bin/python scripts/rp2_sul/verify_report.py report','```','',
        '冻结和已完成阶段拒绝覆盖；重跑须复制为新版本及输出路径，保持本轮原始证据。科学对照为确定性CPU计算，没有神经网络CPU替代。源码、原始输入和配置哈希在freeze.json；检测与复算记录另存。']
    (v.ROOT/'docs/RP2_SUL_Round1_Results_v1.0.md').write_text('\n'.join(lines)+'\n')
    v.dump(v.OUT/'completion.json',dict(status='COMPLETE',completed_utc=v.now(),protocol_unchanged=True,
        learned_model_trained=False,independent_confirmation=False,
        hashes={str(p.relative_to(v.ROOT)):v.b.sha(p) for p in [v.OUT/'freeze.json',v.OUT/'diagnosis.json',
             v.OUT/'generation.json',v.OUT/'detection.json',v.OUT/'verification.json',v.OUT/'summary.csv',
             v.OUT/'paired_comparison.csv',v.OUT/'weight_audit.csv',v.ROOT/'docs/RP2_SUL_Round1_Results_v1.0.md']}))
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['verify','report'])
    args=parser.parse_args();globals()[args.stage]()
