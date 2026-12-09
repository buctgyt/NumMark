"""Frozen D24 Shehab parameter extension; reuse endpoints, train no models.

Run: .venv/bin/python scripts/rp1/shehab_parameter_extension_v2.py --workers 3
Only the versioned results/reports directories below are written.
"""
from pathlib import Path
import sys, time, json, argparse, hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.rp1 import recovery_robustness_v1 as R
u, m, A = R.u, R.m, R.A
OUT = ROOT / 'results/rp1_shehab_parameter_extension_v2'
REP = ROOT / 'reports/rp1_shehab_parameter_extension_v2'
NEW = [.3125, .375, .4375]
OLD = ROOT / 'results/rp1_recovery_evaluation_v1'


def context():
    row = next(r for r in m.b.rows() if r['dataset'] == 'D24' and r['method'] == 'Shehab')
    reg, base, c, obj, policy = u.selected(row)
    return row, reg, base, c, obj, policy


def worker(value):
    # All evaluation caches are local to this extension, never old results.
    u.OUT = OUT
    start = time.monotonic()
    row, reg, base, c, obj, policy = context()
    audit = A.read(m.folder(row) / 'audit.json')
    m.set_value(obj, 'Shehab', value)
    dest = OUT / f'p{value:g}'
    records, attacks = [], []
    for repeat in range(3):
        rec = m.evaluate(row, audit, value, repeat, dest / f'r{repeat}')
        if rec['status'] != 'evaluated':
            raise RuntimeError(rec)
        records.append(rec)
        w = u.load(ROOT / rec['saved_product'])['values']
        side = A.read(ROOT / rec['side_file'])
        key, msg = bytes.fromhex(rec['key_hex']), bytes.fromhex(rec['payload_hex'])
        none = m.decode(R.clone_receiver(obj), c, m.restored(c, w), side, key, msg)
        assert none['ber'] == rec['decoded']['ber']
        taskpath = dest / f'r{repeat}' / 'task.json'
        if not taskpath.exists():
            task, _, cached = u.task('D24', c, w)
            u.write(taskpath, dict(task=task, cache_reused=cached))
        attackpath = dest / f'r{repeat}' / 'attacks.json'
        if attackpath.exists():
            obs = A.read(attackpath)
            assert len(obs) == 750
        else:
            obs = []
            for attack in R.ATTACKS:
                for level in R.LEVELS:
                    for seed in range(30):
                        z = R.mapping(c, attack, level, seed)
                        vals = R.transform(c, w, z)
                        cc = dict(c); cc['x'] = c['x'][z['keep']]
                        receiver = R.receiver(obj, c, z, 'Shehab')
                        begin = time.monotonic()
                        dec = m.decode(receiver, cc, m.restored(c, vals), side, key, msg)
                        obs.append(dict(parameter=value, repeat=repeat, attack=attack,
                            level=level, attack_seed=seed, ber=dec['ber'],
                            erased_bits=dec['erased_bits'], message_bits=dec['message_bits'],
                            remaining_rows=len(vals), seconds=time.monotonic()-begin,
                            origin='new', clean_ber=none['ber']))
                print('ATTACK', value, repeat, attack, len(obs), flush=True)
            u.write(attackpath, obs)
        attacks.extend(obs)
    result = dict(parameter=value, records=records, attacks=attacks,
                  elapsed_seconds=time.monotonic()-start)
    u.write(dest / 'summary.json', result)
    return dict(parameter=value, seconds=result['elapsed_seconds'])


def summarize():
    row, reg, base, c, obj, policy = context()
    historic = A.read(OLD / 'robustness/Shehab/record.json')
    utility = A.read(OLD / 'uses/D24/Shehab/record.json')
    assert historic['input_sha256'] == utility['input_sha256'] == A.fingerprint(c['raw'])
    assert historic['indices_sha256'] == A.fingerprint(c['idx'])
    assert historic['message_bits'] == utility['message_bits'] == 64
    assert historic['status'] == utility['status'] == 'complete'
    represented=m.export(c,c['x'],policy)
    assert np.array_equal(represented,c['raw']), 'This panel requires separately reporting nonzero representation distortion'
    control_metrics = utility['checks'][0]['task']['total']['reference_metrics']
    observations, products, fields, provenance = [], [], [], []
    node = m.control(obj, 'Shehab')[-1]
    for value in [.25] + NEW + [.5]:
        if value in NEW:
            recs = A.read(OUT / f'p{value:g}/summary.json')['records']
            observations.extend(A.read(OUT / f'p{value:g}/summary.json')['attacks'])
            origin = 'new'
        else:
            label = 'selected' if value == .25 else 'upper'
            recs = reg['configurations'] if value == .25 else base['checks']
            for obs in historic['observations']:
                if obs['configuration'] == label and obs['attack'] != 'none':
                    observations.append(dict(parameter=value, origin='reused', clean_ber=0,
                        **{k:obs.get(k) for k in ['repeat','attack','level','attack_seed','ber',
                           'erased_bits','message_bits','remaining_rows','seconds']}))
            origin = 'reused'
        m.set_value(obj, 'Shehab', value)
        for repeat, rec in enumerate(recs):
            if value in NEW:
                before=json.loads(json.dumps(rec['parameters_before']))
                after=json.loads(json.dumps(rec['parameters_after']))
                assert len(before)==len(after)==1
                assert after[0]['p']['budget_training_sd_fraction']==value
                after[0]['p']['budget_training_sd_fraction']=before[0]['p']['budget_training_sd_fraction']
                assert before==after, 'An unregistered parameter changed'
            w = u.load(ROOT / rec['saved_product'])['values']
            side = A.read(ROOT / rec['side_file'])
            dec = m.decode(R.clone_receiver(obj), c, m.restored(c,w), side,
                           bytes.fromhex(rec['key_hex']), bytes.fromhex(rec['payload_hex']))
            metrics = m.b.distortion(c['_metric_context'],w,reference=c['raw'])
            delta = w - c['raw']
            assert np.all(delta[:, np.arange(10) != node.column] == 0)
            assert np.max(abs(delta)) <= value*node.sd + .5 + 1e-8
            timing_rec=rec
            timing_path=(ROOT/rec['saved_product']).parent/'record.json'
            if value==.25 and timing_path.exists():timing_rec=A.read(timing_path)
            if value in NEW:
                task = A.read(OUT / f'p{value:g}/r{repeat}/task.json')['task']['metrics']
            else:
                q = utility['checks'][repeat]
                task = q['task' if value == .25 else 'upper_task']['total']['marked_metrics']
            products.append(dict(parameter=value, repeat=repeat, origin=origin,
                clean_ber=dec['ber'], erased_bits=dec['erased_bits'], T_star=side['T_star'],
                mse=float(np.mean(delta**2)), nrmse=metrics['nrmse'],
                watermark_mse=float(np.mean((w-represented)**2)),
                watermark_nrmse=metrics['nrmse'], representation_mse=0.,representation_nrmse=0.,
                modified_fraction=float(np.mean(delta!=0)),
                modified_rows_fraction=float(np.mean(np.any(delta!=0,axis=1))),
                max_abs_change=float(np.max(abs(delta))),
                proposal_bound=value*node.sd, integer_export_rounding_allowance=.5,
                accuracy=task['accuracy'], macro_f1=task['macro_f1'],
                macro_f1_drop_pp=100*(control_metrics['macro_f1']-task['macro_f1']),
                accuracy_drop_pp=100*(control_metrics['accuracy']-task['accuracy']),
                embed_seconds=timing_rec.get('embed_seconds'), extract_seconds=timing_rec.get('extract_seconds'),
                generation_total_seconds=timing_rec.get('total_seconds',timing_rec.get('seconds')),
                timing_scope='historical aggregate only' if value==.5 else 'separate embedding/extraction',
                field_constraints_pass=metrics['field_constraints_pass'],
                saved_product=rec['saved_product'], side_file=rec['side_file']))
            for j, name in enumerate(c['names']):
                fields.append(dict(parameter=value, repeat=repeat, field=str(name),
                    mse=float(np.mean(delta[:,j]**2)),
                    nrmse=float(np.sqrt(np.mean(delta[:,j]**2))/metrics['training_std'][j]),
                    modified_fraction=float(np.mean(delta[:,j]!=0)),
                    max_abs_change=float(np.max(abs(delta[:,j])))))
            provenance.append(dict(parameter=value,repeat=repeat,origin=origin,
                product=rec['saved_product'],product_sha256=A.sha(ROOT/rec['saved_product']),
                side=rec['side_file'],side_sha256=A.sha(ROOT/rec['side_file']),
                key_hex=rec['key_hex'],payload_hex=rec['payload_hex']))
    d, p = pd.DataFrame(observations), pd.DataFrame(products)
    d.to_csv(REP/'attack_details.csv',index=False)
    p.to_csv(REP/'product_metrics.csv',index=False)
    pd.DataFrame(fields).to_csv(REP/'field_metrics.csv',index=False)
    per_seed=d.groupby(['parameter','attack','level','attack_seed'],as_index=False).ber.mean()
    per_seed.to_csv(REP/'attack_seed_means.csv',index=False)
    summary=d.groupby(['parameter','attack','level']).agg(mean_ber=('ber','mean'),
        sd_ber=('ber','std'), min_ber=('ber','min'),max_ber=('ber','max'),
        exact_recovery_rate=('ber',lambda x:float(np.mean(x==0))),n=('ber','size')).reset_index()
    summary.to_csv(REP/'attack_summary.csv',index=False)
    p.groupby('parameter').mean(numeric_only=True).reset_index().to_csv(REP/'parameter_summary.csv',index=False)
    paired=[]
    for ref in [.25,.5]:
        reference=per_seed[per_seed.parameter==ref].drop(columns='parameter').rename(columns={'ber':'reference_ber'})
        for value in NEW:
            joint=per_seed[per_seed.parameter==value].merge(reference,on=['attack','level','attack_seed'])
            joint['difference']=joint.ber-joint.reference_ber
            for (attack,level),g in joint.groupby(['attack','level']):
                paired.append(dict(parameter=value,reference=ref,attack=attack,level=level,
                    mean_ber_difference=g.difference.mean(),sd_seed_difference=g.difference.std(),
                    better_seed_fraction=float(np.mean(g.difference<0)),n_seed_clusters=len(g)))
    pd.DataFrame(paired).to_csv(REP/'paired_parameter_contrasts.csv',index=False)
    # Existing unsuccessful points are only boundaries, not part of the 5-point attack panel.
    search=A.read(m.folder(row)/'search.json')
    boundary=[dict(parameter=t['value'],repeat=q['repeat'],clean_ber=q.get('decoded',{}).get('ber'),
        origin='reused',scope='historical early-stop no-attack only',saved_product=q.get('saved_product'))
        for t in search['trials'] if not t['passed'] for q in t['checks']]
    pd.DataFrame(boundary).to_csv(REP/'historical_failure_boundaries.csv',index=False)
    counts=d.groupby('parameter').size().to_dict()
    assert set(counts)=={.25,.3125,.375,.4375,.5} and all(v==2250 for v in counts.values())
    assert not d.duplicated(['parameter','repeat','attack','level','attack_seed']).any()
    assert len(p)==15 and p.field_constraints_pass.all()
    assert d.ber.between(0,1).all() and (d.message_bits==64).all()
    for repeat in range(3):
        creds={(q['key_hex'],q['payload_hex']) for q in provenance if q['repeat']==repeat}
        assert len(creds)==1
    verification=dict(status='passed',products=15,new_products=9,reused_products=6,
        attack_observations=len(d),new_attack_observations=int((d.origin=='new').sum()),
        reused_attack_observations=int((d.origin=='reused').sum()),all_clean_ber_zero=bool((p.clean_ber==0).all()),
        all_fields_valid=True,credentials_match_across_parameters=True,
        only_registered_parameter_changed=True,
        raw_equals_unchanged_export=True,representation_mse=0.,representation_nrmse=0.,
        new_training_calls=0,new_attack_seeds=0,provenance=provenance,
        input_sha256=A.fingerprint(c['raw']),indices_sha256=A.fingerprint(c['idx']),
        source_hashes={str(x.relative_to(ROOT)):A.sha(x) for x in [
            Path(__file__),ROOT/'scripts/rp1/recovery_robustness_v1.py',
            ROOT/'src/watermark/benchmark/recovery_foundations_v1.py',
            ROOT/'SciWaterBench/shehab_v083/method.py',
            u.cover.cover.DATA/'model.npz',u.cover.cover.DATA/'validation_prediction.npz']})
    u.write(REP/'verification.json',verification)
    u.write(OUT/'verification.json',verification)
    figures_and_note(p,d,summary,protocol=A.read(OUT/'protocol.json'))
    print(p[['parameter','repeat','clean_ber','T_star','nrmse','macro_f1_drop_pp']].to_string(index=False),flush=True)


def figures_and_note(p,d,summary,protocol):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,5,figsize=(16,3.7),sharey=True)
    colors=plt.cm.viridis(np.linspace(.05,.9,5))
    for ax,attack in zip(axes,R.ATTACKS):
        for color,value in zip(colors,[.25]+NEW+[.5]):
            s=summary[(summary.parameter==value)&(summary.attack==attack)]
            ax.plot(s.level,100*s.mean_ber,'o-',color=color,label=f'{value:g}',lw=1.6,ms=3)
        ax.set(title=attack,xlabel='Attack strength (%)',xticks=R.LEVELS)
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean BER (%)')
    axes[-1].legend(title='Budget / training SD',fontsize=8)
    fig.suptitle('D24 Shehab: 3 fixed credentials × 30 paired attack seeds per point')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(REP/f'attack_parameter_curves.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.6))
    for ax,col,label in zip(axes,['nrmse','macro_f1_drop_pp','T_star'],
            ['NRMSE (all numeric values)','Macro-F1 drop (percentage points)','Native threshold T*']):
        for repeat,g in p.groupby('repeat'):
            ax.plot(g.parameter,g[col],'o-',label=f'Credential {repeat+1}',lw=1.4,ms=4)
        ax.set(xlabel='Budget / training SD',ylabel=label,xticks=[.25]+NEW+[.5])
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(REP/f'distortion_utility_threshold.{ext}',dpi=180)
    plt.close(fig)
    pm=p.groupby('parameter').mean(numeric_only=True)
    meanattack=d.groupby(['parameter','attack']).ber.mean().unstack()
    note='''Shehab 五点参数补实验说明

范围与来源
Forest CoverType D24，8192条记录×10数值字段，64bit消息。复用0.25、0.5两个端点及其4500条攻击观测；新增0.3125、0.375、0.4375各3份固定消息/密钥产品，共9次嵌入、6750条攻击观测。每个参数点为5攻击×5强度×30种子×3凭据。未训练模型，未改变攻击映射或增加随机种子。历史0.0625、0.125、0.1875仅复用首份凭据的无攻击失败结果，不进入完整攻击比较。

参数意义
budget_training_sd_fraction是逐值允许扰动相对于该字段训练标准差的比例。只修改Horizontal_Distance_To_Roadways：提议值满足|新值−原值|≤参数×1560.8252448097358，并与字段上下界相交。沿用preserve_integer保存，整数舍入可能额外增加至多0.5原单位。其他9个数值字段不变。固定256个密钥哈希分区、最少分区大小10、最多8192条记录、最多64次sweep、sigmoid alpha=8、c=0.75。没有固定group_size参数，各分区大小由原ID与密钥决定。每次嵌入按原Gaussian Bayes例程生成side.T_star；攻击时冻结该产品的阈值。该参数不是保证BER单调下降的直接检测阈值。

用途与统计口径
冻结原模型，使用87151验证行和原标签；仅替换其中8192条嵌入记录。macro-F1下降为原始分数减水印分数，单位百分点；负值表示本次固定模型评分略升。NRMSE在10字段按各自训练SD标准化后取均方根；MSE是混合物理单位的全字段数值摘要，同时提供逐字段明细。攻击BER包含错误与擦除；图中为3凭据×30种子的描述性均值。不同凭据和同种子并非完全独立，未用90条观测构造独立样本显著性结论。另提供先平均3凭据的30种子配对差值。

参数平均结果
'''
    note+=pm[['clean_ber','mse','nrmse','modified_fraction','max_abs_change','macro_f1','macro_f1_drop_pp','T_star']].to_string()+'\n\n各攻击跨5强度的均值（仅概览，强度等权；正式比较看attack_summary.csv）\n'
    note+=meanattack.to_string()+'\n\n限制：单数据集、固定字段/模型/消息/密钥、区间内五点经验比较；不能证明全参数空间单调性或普适最优。新增运行采用3进程并行，端点耗时来自历史运行，记录用于追溯，不据此比较参数的运行速度。验证与源文件哈希见verification.json，实验协议见results对应目录protocol.json。\n'
    (REP/'experiment_note.txt').write_text(note)
    section='''## Shehab 参数补实验：从两个端点扩展为区间内五点

两个端点不足以描述参数响应。本次保留原0.25和0.5端点，补充0.3125、0.375、0.4375，形成等间隔五点。复用6份端点产品及4500条攻击观测；新增9份产品及6750条攻击观测，合计15份产品、11250条攻击观测。每点均为同一8192条Forest CoverType记录、64bit消息、3份原消息/密钥，及5类攻击×5强度（10/30/50/70/90%）×30个原随机种子。输入哈希、消息/密钥、攻击映射、保存精度和原分类模型均保持一致，未重新训练。全部15份产品保存后无攻击BER=0，字段约束检查全部通过。

参数`budget_training_sd_fraction`无量纲，控制**逐值允许变化上限相对于训练标准差的比例**。本组只修改第6个数值字段`Horizontal_Distance_To_Roadways`（到道路的水平距离，原数据单位米），其训练SD为1560.8252448米。提议值满足|新值−原值|≤参数×训练SD，并与字段上下界相交；冻结的整数导出四舍五入最多再增加0.5米。因此它不是实际修改值，也不是解码阈值。固定256个密钥哈希分区、最小分区大小10、最多8192行、最多64次sweep、sigmoid alpha=8、c=0.75；实际分区大小由ID和密钥决定，没有另设固定group_size。`side.T_star`由每份产品按原Gaussian Bayes例程生成，攻击时冻结，不根据攻击调参。

下面是3份凭据的平均结果。**本组已逐值核验raw=unchanged-export**，表示步骤的MSE和NRMSE均为0；因此以下相对原始数据的总变化，恰好等于扣除表示步骤后的水印增量变化。其他数据集不能据此混用这两个口径。MSE对8192×10数值单元取均方，混合不同字段单位，故同时给出按训练SD标准化的NRMSE及逐字段CSV。修改比例以全部数值单元为分母，约10%意味着几乎每条记录的一个字段被修改；用途评分沿用全部87151条验证记录，仅替换其中8192条嵌入记录。

| 参数 | MSE（总变化=水印增量） | NRMSE | 修改数值单元（%） | 实际最大修改（米） | macro-F1下降（百分点） | accuracy下降（百分点） |
|---:|---:|---:|---:|---:|---:|---:|
'''
    for value,q in pm.iterrows():
        section+=f"| {value:g} | {q['mse']:.3f} | {q['nrmse']:.6f} | {100*q['modified_fraction']:.4f} | {q['max_abs_change']:.0f} | {q['macro_f1_drop_pp']:.6f} | {q['accuracy_drop_pp']:.6f} |\n"
    section+='''
50%攻击强度下的平均BER如下（3凭据×30种子；错误与擦除均计入BER）：

| 参数 | 删除BER（%） | 更新BER（%） | 替换BER（%） | 置零BER（%） | 复合攻击BER（%） |
|---:|---:|---:|---:|---:|---:|
'''
    mid=summary[summary.level==50].pivot(index='parameter',columns='attack',values='mean_ber')
    for value,q in mid.iterrows():
        section+=f'| {value:g} | '+' | '.join(f'{100*q[k]:.4f}' for k in ['delete','update','replace','zero','multifaceted'])+' |\n'
    section+='''
在50%强度下，中间点支持这样的局部规律：更大的允许扰动增加损伤，改善删除、更新、替换和复合攻击恢复，却使置零BER持续上升。但不能推广为“除置零外都单调改善”：

- 90%更新时，参数0.25→0.5的BER由56.5625%升至60.0694%；90%替换同样由56.5278%升至60.4514%。
- 70%替换呈非单调变化：0.25→0.375→0.5时BER为59.4618%→60.5556%→59.8438%。
- 90%复合攻击在0.375→0.4375时BER从61.8056%降到61.4410%，随后0.5升到62.5174%。
- 90%删除在0.375→0.4375时BER由99.5139%微升至99.5313%，属于几乎完全失败背景下的小波动，不应解释成显著机制差异。
- 置零也不是所有强度都反向：30%置零的BER由0.25下58.7153%降至0.5下43.2292%；50%和70%则随参数上升而恶化。各攻击强度不能混为一个平均值后解释。

![五点参数在五类攻击和五种强度下的BER](../reports/rp1_shehab_parameter_extension_v2/attack_parameter_curves.png)

![三份固定凭据的损伤、用途与阈值变化](../reports/rp1_shehab_parameter_extension_v2/distortion_utility_threshold.png)

三份凭据的平均用途损伤随本次五点参数增大而上升，但单份凭据未必单调，例如第3份凭据在0.375→0.4375时macro-F1下降从0.299498降至0.213735个百分点。`T_star`也不是参数的单调函数。新实验单次嵌入平均约9.37/9.91/10.39秒；新点使用3进程并行，端点耗时来自历史运行，只作追溯，不作公平速度排名。0.5历史记录仅有生成总耗时，没有可分离的嵌入/提取耗时，CSV保留缺失。

历史较小参数只作失败边界：0.125在首份凭据的无攻击BER=0.078125，0.1875为0.03125（旧搜索失败即停止余下凭据），不能把它们当作已完成3凭据攻击测试的参数点。结论仅适用于当前数据、字段、模型、消息/密钥和已测区间；五点实验没有证明全参数空间单调性，也没有给出全局最优参数。跨种子摘要采用先平均3凭据的30个配对种子，未把90条观测视作完全独立样本进行显著性推断。

复核材料：[实验协议](../results/rp1_shehab_parameter_extension_v2/protocol.json)、[验证结果](../reports/rp1_shehab_parameter_extension_v2/verification.json)、[全部产品指标](../reports/rp1_shehab_parameter_extension_v2/product_metrics.csv)、[逐字段指标](../reports/rp1_shehab_parameter_extension_v2/field_metrics.csv)、[125组攻击摘要](../reports/rp1_shehab_parameter_extension_v2/attack_summary.csv)、[11250条攻击明细](../reports/rp1_shehab_parameter_extension_v2/attack_details.csv)、[种子配对差值](../reports/rp1_shehab_parameter_extension_v2/paired_parameter_contrasts.csv)。
'''
    (REP/'report_section.md').write_text(section)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--summarize-only',action='store_true');args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);REP.mkdir(parents=True,exist_ok=True)
    row, reg, base, c, obj, policy=context()
    node=m.control(obj,'Shehab')[-1]
    protocol=dict(dataset='D24 Forest CoverType',method='Shehab numeric adaptation',
        input_shape=list(c['raw'].shape),input_sha256=A.fingerprint(c['raw']),
        indices_sha256=A.fingerprint(c['idx']),new_parameters=NEW,reused_parameters=[.25,.5],
        parameter='budget_training_sd_fraction',field=str(c['names'][node.column]),
        field_index=node.column,training_sd=node.sd,field_lower=node.lower,field_upper=node.upper,
        bound='abs(proposal-original)<=fraction*training_sd, intersected with field limits',
        export=policy,export_note='Frozen integer rounding may add at most 0.5 physical units to proposal bound.',
        fixed_parameters={k:v for k,v in node.p.items() if k!='budget_training_sd_fraction'},
        grouping='256 keyed hash partitions; minimum size 10; actual sizes vary, no fixed group_size parameter',
        side_information='Each embedding uses unchanged native Gaussian Bayes T_star; freeze per-product T_star under attack.',
        messages=3,message_bits=64,attacks=R.ATTACKS,levels=R.LEVELS,attack_seeds=list(range(30)),
        attack_mapping='Exact recovery_robustness_v1.mapping/transform/receiver; no new seeds',
        task='Frozen original model, full 87151-row validation; only 8192 embedded rows replaced; clean utility only',
        task_control='Historical full-validation raw metrics',model_training=False,
        mse='Mean squared physical difference across all 8192x10 numeric values; mixed physical units',
        nrmse='sqrt(mean over rows and fields of (difference/training_field_sd)^2)',
        duplicate_check='Exact parameter-key search across results JSON before launch: no matching D24 middle-point records; other-dataset matches excluded',
        historical_sources=[str((OLD/'robustness/Shehab/record.json').relative_to(ROOT)),
                            str((OLD/'uses/D24/Shehab/record.json').relative_to(ROOT))])
    u.write(OUT/'protocol.json',protocol)
    if not args.summarize_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(worker,value) for value in NEW]):print('DONE',f.result(),flush=True)
    summarize()


if __name__=='__main__':main()
