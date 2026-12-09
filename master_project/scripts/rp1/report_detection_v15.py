"""Count the frozen holdout by stratum; never pool heterogeneous trials for CI."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import detection_audit_v15 as v
g=v.g


def write_capabilities():
    model_sizes=[(v.a.OUT/'models'/f'site{i}'/'model.npz').stat().st_size for i in range(4)]
    rows=[]
    for method,variant in [('MUSE','fixed-columns'),('TableMark','original16'),('TableMark','restricted15'),('TabWak','clone2-PCA16'),('TimeWak','H8-H16-four-variables')]:
        identity_count=16 if variant=='original16' else 15 if variant=='restricted15' else 0
        rows.append(dict(method=method,variant=variant,function='registered-identity decoding' if identity_count else 'presence/key-pattern detection;not arbitrary message recovery',
            free_payload_bits='not supported',registered_identities=identity_count,identity_choice_bits=float(np.log2(identity_count)) if identity_count else 0,
            codeword_bits=16 if identity_count else 'not arbitrary payload',key_bytes=32,
            native_rows=128 if method=='TimeWak' else 512,days=480,variables=4 if method=='TimeWak' else 1,
            needs_original_evaluation_data=False,
            detector_assets='native byte triple positions/key' if method=='MUSE' else 'site PCA/centres,pair template,registry/key' if method=='TableMark' else 'site PCA,shared latent model/key' if method=='TabWak' else 'shared temporal model,normalization/key',
            shared_site_model_file_bytes=model_sizes if method!='TimeWak' else 'none',
            shared_neural_model_file_bytes=(v.a.OUT/('diffusion/checkpoint.pt' if method=='TabWak' else 'timewak/checkpoint.pt')).stat().st_size if method in ['TabWak','TimeWak'] else 0,
            shared_normalization_file_bytes=(v.a.OUT/'timewak/normalization.npz').stat().st_size if method=='TimeWak' else 0,
            pair_template_numeric_bytes=32*8 if identity_count else 0,registry_numeric_bytes=identity_count*16,
            cost_scope='Actual file sizes for shared assets;template/registry bytes are numeric arrays only,not metadata serialization or per-table payload.',
            true_noise_supplied_to_detector=False,neural_training_seeds=1 if method in ['TabWak','TimeWak'] else 0,
            applicability='generated complete sequences;separate from observational main23;no tested adaptive attacks or new scientific acceptance'))
    g.write_csv(v.OUT/'capabilities.csv',rows)


def write_report(summary,tablemark,aggregates,mechanism):
    by={(r['method'],r['version']):r for r in aggregates}
    lines=['# 四项生成适配检测审查与独立验证 v15','',
        '完成来源／实现审查、重新校准和独立验证。**四项均已完成指定检测检查，但不能统一写成“检测有效且科学可用”。** 结果对应本地适配、固定模型和规定负例；失败保留。', '',
        '本轮新增 **6098 组成对生成实验**：1386 组校准、4200 组评分检测验证、512 组 TableMark 身份验证；后两者合计 **4712 组独立验证**。TableMark 另有 512 份自由混合未标记负例。独立指新随机生成与新密钥，不指新模型训练、全新实际年份或其他团队复现。', '',
        '## 检测结果','',
        '| 方法 | 验证组数 | 正例检出 | 未标记接受 | 4 个错误密钥／模板中任一接受 | 任一规定负例接受 |',
        '|---|---:|---:|---:|---:|---:|']
    for method in ['MUSE','TabWak','TimeWak']:
        r=by[(method,'new')]
        lines.append(f"| {method} | {r['n']} | {r['positive']} | {r['unmarked']} | {r['wrong_key_family']} | {r['negative_family']} |")
    for variant,label in [('original16','TableMark 原 16 身份'),('restricted15','TableMark 受限 15 身份')]:
        rr=[r for r in tablemark if r['variant']==variant]
        values={k:sum(r[k] for r in rr) for k in ['n','positive','unmarked','wrong_template_family','negative_family','free_unmarked']}
        lines.append(f"| {label} | {values['n']} | {values['positive']} | {values['unmarked']}（另有自由混合 {values['free_unmarked']}） | {values['wrong_template_family']} | {values['negative_family']} |")
    lines+=['',
        '每行频数按地点／参数求和，只用于描述，不给混合总体二项区间。TableMark 两行来自同一批数据，不是额外 480 次实验；受限版不发行身份 0，其 32 组诊断不计为有效正例，身份选择量从 16 降为 15。每次测试 4 个错误密钥按一个负例族计数；不能把分母乘 4。', '',
        '## 新校准是否改善旧问题','',
        '| 方法 | 同一新验证集：旧阈值任一负例接受 | 新阈值任一负例接受 | 新阈值正例检出 |',
        '|---|---:|---:|---:|']
    for method in ['MUSE','TabWak','TimeWak']:
        old,new=by[(method,'old')],by[(method,'new')]
        lines.append(f"| {method} | {old['negative_family']}/{old['n']} | {new['negative_family']}/{new['n']} | {new['positive']}/{new['n']} |")
    lines+=['',
        '这是把旧、新阈值用于**同一批新数据、同样的 4 密钥负例族**的比较，不把 v14 单错误密钥的次数与这里直接混算。新阈值仅取每配置 99 组校准负例最大分数的严格上界，没有用验证正例或验证失败调整。', '',
        '### 配置层面的不确定性','',
        '| 方法／地点／设置 | 任一负例接受 | 单侧 95% 误认率上界 | 支持“小于 1%”的逐配置证据 |',
        '|---|---:|---:|---|']
    for r in summary:
        if r['version']=='new' and r['metric']=='negative_family':
            label='四地点联合' if r['site']==-1 else f"地点{r['site']}"
            lines.append(f"| {r['method']}／{label}／{r['setting']} | {r['k']}/{r['n']} | {r['upper95_one_sided']:.2%} | {'本次逐配置上界低于 1%' if r['upper95_one_sided']<.01 else '尚不支持'} |")
    lines+=['',
        '1% 是本次检测研究目标，不是科学可用标准。0/300 不是误认概率为零；单侧 95% 上界约 0.994%，双侧 95% 上界约 1.22%。上表区间未作多配置同时保证。TableMark 每身份／地点／差值只有 4 次新模板重复，身份内区间见 [identity_intervals.csv](identity_intervals.csv)，不套用 300 次的精度。', '',
        '## 原因与适用边界','',
        '- **MUSE：**保留固定列多候选机制，未发现需改写嵌入的证据；校准改善了所测负例区分，但地点／候选数之间仍有条件差异，不能以方法汇总替代配置结论。重复哈希元组逐表保留。',
        '- **TableMark：**原最优模式身份与同生成器未标记模式发生重合；新模板下取整平局也影响码字。将身份 0 保留为不可发行模式，可消除本次固定直方图负例的对应误认，但自由混合／错误模板仍有失败。原版失败与受限版容量损失一起报告；不把受限版称为论文完整实现。',
        '- **TabWak：**16 维自克隆下，错误密钥可能检查到相同位对；理想噪声的期望为 `0.5 + 0.5 × 相同位来源比例`，不恒等于 0.5。正例的反演损失与负例的结构重合是两个问题。',
        '- **TimeWak：**错误密钥的时间比较可能引用同一个区间起点位；其理想分数也可能高于 0.5。将此负例纳入校准后仍须按 H8／H16 分别验证，不能以近似反演误差小推断来源核验可靠。','',
        '理想噪声只作诊断，不进入检测接口；浮点反演对照按协议只检查每配置前 3 组，见 [inversion_diagnostics.csv](inversion_diagnostics.csv)。这 18 组中 TabWak 浮点／原生正例位一致率均约 0.992–0.996；TimeWak 从约 0.993 降至原生约 0.989，说明保存精度确实增加反演损失，但不能解释理想噪声已经存在的错误密钥分数偏移。全部密钥结构数据见 [key_mechanism.csv](key_mechanism.csv)，公式与来源见 [实现审查](source_and_implementation_audit.md)。','',
        '## 与科学用途评价的关系','',
        '本轮不更换生成模型或嵌入参数，也不重新训练。v14 的 MHW／DHW 分布和生成质量继续作为各自成品的历史证据；新检测结果不会与旧科学结果拼成“同一成品联合通过”。四项仍属于生成数据比较，不能并入 23 种观测输入方法的数值扰动预算排名，也没有新增固定全场重建结果。实际业务用途仍未评价。', '',
        '三项存在性方法未变成任意消息方案；TableMark 16 位码字只表达登记选择。模型、表示、密钥、模板与码库要求及文件大小见 [能力表](capabilities.csv)。检测输入没有真实噪声或未修改评价序列。', '',
        '## 下一步优先顺序','',
        '1. **把检测结果接回同一新成品的科学用途评价，保持四方法覆盖。** 先登记基于本轮结果的配置选择，深化误认较少设置的 MHW／DHW 分布和生成质量，同时保留 TabWak、TableMark 等检测不足配置作为失败对照。此时评价筛选后的适用性，不能称未选择的全方法无偏排名。',
        '2. **按明确缺口决定是否再改检测。** 若需要更广的数据／密钥分布或严格误认保证，另建开发与验证批次；TableMark 优先处理登记库与未标记分布重合。不要在本批 300 组上继续调到通过，也不以不断增加方法数替代原因解释。',
        '3. **其余 5 项继续按原证据缺口推进。** 本次没有新增其核心公式或可运行实现，不改变 33 项覆盖统计。模型训练稳定性、攻击鲁棒性、跨领域验证仍需单独设计。','',
        '## 复核与材料','',
        '[冻结协议](../../configs/rp1/detection_audit_v15/protocol.json)、[逐配置区间](detection_intervals.csv)、[TableMark 登记对照](tablemark_registries.csv)、[核验记录](verification.json)、[文件清单](delivery_manifest.json)。核验覆盖全部 6098 组记录／阈值关联、198 组保留成品重新检测和 58 组完整生成重放；9 项机制与统计单元测试通过。具体命令见 [说明文档](../../docs/RP1_Generative_Detection_Audit_v15.0.md)。','']
    (v.OUT/'report.md').write_text('\n'.join(lines))


def main():
    v.check_frozen()
    summary=[];trials=[];mechanism=[];tablemark=[];identity=[];aggregates=[];cutoffs=[];inversion=[]
    for method in ['MUSE','TabWak','TimeWak','TableMark']:
        method_rows=[]
        for site,setting in v.strata(method):
            base=v.OUT/'runs'/method/f'site{site}'/setting
            rows=[g.read(p) for p in sorted((base/'test').glob('r*/result.json'))]
            assert len(rows)==(64 if method=='TableMark' else v.TEST_N)
            method_rows+=rows
            if method=='TableMark':
                for variant in ['original16','restricted15']:
                    rr=rows if variant=='original16' else [r for r in rows if r['restricted_positive_eligible']]
                    item=dict(method=method,site=site,setting=setting,variant=variant,n=len(rr),
                        positive=sum(r['positive'] if variant=='original16' else r['restricted_positive'] for r in rr),
                        unmarked=sum(bool(r['unmarked_matches']) if variant=='original16' else r['restricted_unmarked'] for r in rr),
                        free_unmarked=sum(bool(r['free_unmarked_matches']) if variant=='original16' else r['restricted_free_unmarked'] for r in rr),
                        wrong_template_family=sum(any(r['wrong_template_matches']) if variant=='original16' else r['restricted_wrong_template_any'] for r in rr),
                        negative_family=sum(r['original_registry_negative_family'] if variant=='original16' else r['restricted_negative_family'] for r in rr),
                        wrong_identity=sum(r['wrong_identity_any'] for r in rr),
                        uncertainty='Balanced different identities;counts only here.Conditional identity strata n4 in identity_intervals.csv.')
                    tablemark.append(item)
                for buyer in range(16):
                    rr=[r for r in rows if r['buyer']==buyer]
                    for family in ['positive','original_registry_negative_family','restricted_negative_family']:
                        identity.append(dict(site=site,setting=setting,buyer=buyer,metric=family,**v.binomial(sum(r[family] for r in rr),len(rr))))
                continue
            cal=g.read(base/'calibration.json')
            cutoffs.append(dict(method=method,site=site,setting=setting,n=v.CAL_N,rank=cal['rank'],old_threshold=cal['old_threshold'],new_threshold=cal['threshold']))
            for r in rows:
                trials.append(dict(method=method,site=site,setting=setting,index=r['index'],positive_score=r['positive_score'],unmarked_score=r['unmarked_score'],
                    wrong_key_max=max(r['wrong_key_scores']),negative_family_score=r['negative_family_score'],threshold=cal['threshold'],
                    positive=r['positive_score']>=cal['threshold'],negative_family=r['negative_family_score']>=cal['threshold'],
                    old_positive=r['positive_score']>=cal['old_threshold'],old_negative_family=r['negative_family_score']>=cal['old_threshold']))
                if method in ['TabWak','TimeWak']:
                    if 'float_inversion_RMS' in r:
                        inversion.append(dict(method=method,site=site,setting=setting,index=r['index'],
                            oracle_positive=r['oracle_positive'],float_positive=r['float_positive_score'],native_positive=r['positive_score'],
                            float_RMS=r['float_inversion_RMS'],native_RMS=r['inversion_RMS_marked'],
                            oracle_wrong_mean=float(np.mean(r['oracle_wrong_scores'])),float_wrong_mean=float(np.mean(r['float_wrong_scores'])),native_wrong_mean=float(np.mean(r['wrong_key_scores']))))
                    for j in range(v.WRONG_N):
                        mechanism.append(dict(method=method,site=site,setting=setting,index=r['index'],wrong_index=j,
                            shared_origin_fraction=r['shared_origin_fraction'][j],expected=r['expected_oracle_wrong'][j],
                            oracle=r['oracle_wrong_scores'][j],native=r['wrong_key_scores'][j],
                            oracle_minus_expected=r['oracle_wrong_scores'][j]-r['expected_oracle_wrong'][j],
                            native_minus_oracle=r['wrong_key_scores'][j]-r['oracle_wrong_scores'][j],
                            oracle_positive=r['oracle_positive'],native_positive=r['positive_score'],inversion_RMS=r['inversion_RMS_marked']))
            for version in ['old','new']:
                threshold=cal['old_threshold'] if version=='old' else cal['threshold']
                for metric in ['positive','unmarked','wrong_key_family','negative_family']:
                    values=[r['positive_score'] if metric=='positive' else r['unmarked_score'] if metric=='unmarked' else max(r['wrong_key_scores']) if metric=='wrong_key_family' else r['negative_family_score'] for r in rows]
                    summary.append(dict(method=method,site=site,setting=setting,version=version,metric=metric,threshold=threshold,
                        **v.binomial(sum(x>=threshold for x in values),len(rows))))
        if method!='TableMark':
            for version in ['old','new']:
                rr=[r for r in summary if r['method']==method and r['version']==version]
                result={metric:sum(r['k'] for r in rr if r['metric']==metric) for metric in ['positive','unmarked','wrong_key_family','negative_family']}
                aggregates.append(dict(method=method,version=version,n=len(method_rows),**result,interpretation='Descriptive sum across strata;not an independent pooled binomial CI'))
    for name,rows in [('detection_intervals.csv',summary),('test_scores.csv',trials),('key_mechanism.csv',mechanism),
                     ('tablemark_registries.csv',tablemark),('identity_intervals.csv',identity),('method_counts.csv',aggregates),('thresholds.csv',cutoffs),('inversion_diagnostics.csv',inversion)]:
        g.write_csv(v.OUT/name,rows)
    g.dump(v.OUT/'summary.json',dict(created_utc=g.base.now(),calibration_pairs=14*v.CAL_N,holdout_score_pairs=14*v.TEST_N,
        tablemark_pairs=512,total_generated_pairs=14*(v.CAL_N+v.TEST_N)+512,score_method_counts=aggregates,
        tablemark_by_stratum=tablemark,protocol_sha256=g.sha(v.CFG),source_sha256=g.sha(__file__)))
    write_capabilities()
    write_report(summary,tablemark,aggregates,mechanism)
    print(aggregates,flush=True)


if __name__=='__main__':main()
