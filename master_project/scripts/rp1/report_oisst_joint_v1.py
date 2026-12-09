"""Validate and publish the completed frozen OISST joint experiment."""
from pathlib import Path
import csv, hashlib, importlib.util, json, math, statistics, sys
from collections import Counter, defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import oisst_joint_utility_robustness_v1 as e
OUT,REP,CFG=e.OUT,e.REP,e.CFG
CHECKS=[]
def ck(name,ok):
    CHECKS.append(dict(check=name,passed=bool(ok)))
    if not ok:raise AssertionError(name)
def mean(xs):return statistics.mean(xs)
def fmt(x):return f'{float(x):.7g}'
def csvwrite(name,rr):
    with (REP/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def md(rr,columns):
    return '| '+' | '.join(columns)+' |\n|'+'|'.join('---' for _ in columns)+'|\n'+''.join('| '+' | '.join(str(r[k]) for k in columns)+' |\n' for r in rr)

def main():
    REP.mkdir(exist_ok=True,parents=True)
    p=e.read(e.rel(CFG/'protocol.json')); results=[e.read(e.rel(OUT/'configurations'/j['config_id']/'complete.json')) for j in p['jobs']]
    summaries=[];mainrows=[];details=[];utrows=[];limits=[];shared=defaultdict(set);source=dict(p['source_manifest'])
    for job,r in zip(p['jobs'],results):
        cid=r['config_id'];name=r['method']+(f" ({r['strength']:g})" if r['strength'] is not None else '')
        ck(cid+'_complete',r['status']=='complete' and len(r['attacks'])==90 and len(r['utilities'])==3)
        source.update(r['source_manifest']);c,obj,policy=e.build_job(job)
        rr=sorted(r['attacks'],key=lambda a:(a['repeat'],a['seed'],a['level_percent']))
        ck(cid+'_distinct',len({(a['repeat'],a['seed'],a['level_percent']) for a in rr})==90)
        for z in r['utilities']:
            ck(cid+f"_clean_{z['repeat']}",z['clean']['ber']==0 and z['clean']['message_bits']==64 and z['clean'].get('crc') is not False)
            ck(cid+f"_product_{z['repeat']}",e.A.sha(ROOT/z['product'])==z['product_sha256'])
            utrows.append(dict(配置编号=cid,方法=r['method'],strength=r['strength'],重复=z['repeat'],
                无攻击BER=z['clean']['ber'],CRC=z['clean'].get('crc'),总NRMSE=z['nrmse'],
                MHW成员改变百分比=100*z['metrics']['mhw_membership_changed_fraction'],DHW变化RMSE=z['metrics']['dhw_change_rmse_C_weeks'],
                复用科学评分=z['science_reused'],科学评分来源=z['science_source'],含水印文件=z['product'],文件SHA256=z['product_sha256']))
        for a in rr:
            ck(cid+str((a['repeat'],a['seed'],a['level_percent']))+'_actual_count',a['changed_count']==a['selected_count']==432448*a['level_percent']//100)
            ck(cid+str((a['repeat'],a['seed'],a['level_percent']))+'_bounds',a['clipped_count']==0 and math.isclose(a['actual_abs_delta_min'],p['amplitude_celsius'],abs_tol=1e-12) and math.isclose(a['actual_abs_delta_max'],p['amplitude_celsius'],abs_tol=1e-12))
            shared[a['repeat'],a['seed'],a['level_percent']].add((a['positions_sha256'],a['signs_sha256']))
            if a['status']=='evaluated':
                expected=np.unpackbits(np.frombuffer(bytes.fromhex(e.records(job)[a['repeat']]['payload_hex']),np.uint8))
                recomputed=float(np.mean(np.asarray(a['decoded_bits'])!=expected))
                ck(cid+str((a['repeat'],a['seed'],a['level_percent']))+'_BER',recomputed==a['ber'] and (recomputed==0)==a['exact_recovery'])
            details.append(dict(配置编号=cid,方法=r['method'],strength=r['strength'],重复=a['repeat'],攻击种子=a['seed'],扰动比例百分比=a['level_percent'],
                状态=a['status'],BER=a['ber'],完整恢复=a['exact_recovery'],CRC=a.get('crc_pass'),完整恢复且CRC未拒绝=a['exact_and_crc'],
                实际改动数=a['changed_count'],接收端量化后改动数=a['receiver_changed_count'],实际改动比例=a['actual_fraction'],
                裁剪数=a['clipped_count'],实际幅度最小摄氏度=a['actual_abs_delta_min'],实际幅度最大摄氏度=a['actual_abs_delta_max'],
                位置SHA256=a['positions_sha256'],方向SHA256=a['signs_sha256'],攻击数据SHA256=a['attacked_sha256'],错误=a.get('error','')))
        costs=dict(总NRMSE=mean(z['nrmse'] for z in r['utilities']),MHW成员改变百分比=100*mean(z['metrics']['mhw_membership_changed_fraction'] for z in r['utilities']),
                   DHW变化RMSE摄氏度周=mean(z['metrics']['dhw_change_rmse_C_weeks'] for z in r['utilities']))
        mainrow=dict(配置编号=cid,方法=name,参数=job['parameters'] if r['method']!='QIM' else f"strength={r['strength']:g}",**costs)
        for level in e.LEVELS:
            aa=[a for a in rr if a['level_percent']==level];valid=[a['ber'] for a in aa if a['ber'] is not None]
            exact=sum(a['exact_recovery'] for a in aa);fail=sum(a['status']=='decoder_failure' for a in aa)
            ck(cid+f'_denominator_{level}',len(aa)==30)
            summaries.append(dict(配置编号=cid,方法=name,扰动比例百分比=level,次数=len(aa),BER有定义次数=len(valid),
                平均BER=mean(valid) if valid else None,最大BER=max(valid) if valid else None,完整恢复次数=exact,完整恢复率=exact/len(aa),
                解码异常数=fail,CRC通过数=sum(a.get('crc_pass') is True for a in aa),CRC不适用数=sum(a.get('crc_pass') is None for a in aa),**costs))
            mainrow[f'{level}%扰动平均BER百分比']=100*mean(valid) if valid else None
        mainrows.append(mainrow)
        # Deterministic replay of one attacked array per product, not new observations.
        for repeat,rec in enumerate(e.records(job)):
            a=next(a for a in rr if a['repeat']==repeat and a['seed']==0 and a['level_percent']==10)
            w=e.u.load(ROOT/rec['saved_product'])['values'];mask=e.u.load(ROOT/a['mask_path']);n=a['selected_count']
            y=w.copy();y.ravel()[mask['positions'][:n]]+=mask['signs'][:n]*p['amplitude_celsius']
            ck(cid+f'_replay_hash_{repeat}',e.A.fingerprint(y)==a['attacked_sha256'])
            dec=e.m.decode(e.clone_receiver(obj),c,e.m.restored(c,y),e.read(rec['side_file']),bytes.fromhex(rec['key_hex']),bytes.fromhex(rec['payload_hex']))
            ck(cid+f'_replay_decode_{repeat}',dec['ber']==a['ber'] and dec['decoded_bits']==a['decoded_bits'] and dec.get('crc')==a.get('crc_pass'))
        # Recalculate one QIM2/5 utility from full original validation context.
        if r['method']=='QIM' and r['strength'] in (2.,5.):
            rec=e.records(job)[0];w=e.u.load(ROOT/rec['saved_product'])['values'];full=c['a']['values'].copy();full[c['idx']]=w
            fresh=e.u.domain.evaluate('D04',full,'validation')['metrics'];old=r['utilities'][0]['metrics']
            ck(cid+'_science_recalculation',all(math.isclose(float(fresh[k]),float(old[k]),abs_tol=1e-12) for k in old))
    ck('paired_masks_all_7',len(shared)==90 and all(len(s)==1 for s in shared.values()))
    ck('630_unique_attacks',len(details)==630)
    ck('21_clean_products',len(utrows)==21)
    ck('six_new_science_scores',sum(not r['复用科学评分'] for r in utrows)==6)
    ck('all_sources_unchanged',all(e.A.sha(ROOT/path)==h for path,h in source.items()))
    for level in e.LEVELS:
        for tau in [0,.01,.05,.10]:
            eligible=[r for r in summaries if r['扰动比例百分比']==level and r['解码异常数']==0 and r['平均BER'] is not None and r['平均BER']<=tau]
            minimum=min((r['总NRMSE'] for r in eligible),default=None)
            winners=[r for r in eligible if r['总NRMSE']==minimum]
            limits.append(dict(扰动比例百分比=level,平均BER上限=tau,达标配置=';'.join(r['方法'] for r in eligible) or '无',
                达标配置中最低NRMSE方法=';'.join(r['方法'] for r in winners) or '无',最低总NRMSE=minimum,
                对应平均BER百分比=';'.join(fmt(100*r['平均BER']) for r in winners),
                对应完整恢复=';'.join(f"{r['完整恢复次数']}/{r['次数']}" for r in winners),
                说明='以平均BER筛选；阈值仅作条件分析；完整恢复为辅助记录；用途无统一容差，不作综合排名'))
    science_all=[dict(配置编号=r['config_id'],重复=z['repeat'],指标=k,数值=v) for r in results for z in r['utilities'] for k,v in z['metrics'].items()]
    sheets=[('联合结果总表',mainrows),('攻击分档汇总',summaries),('逐份用途评分',utrows),('逐次攻击结果',details),('共同保护要求比较',limits),('全部科学指标',science_all)]
    for name,rows in sheets:csvwrite(name+'.csv',rows)
    helper_path=ROOT/'scripts/rp1/analyze_results_systematically_v1.py'
    spec=importlib.util.spec_from_file_location('xlsx_writer',helper_path);helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper);helper.OUT=REP
    helper.make_workbook(sheets);(REP/'三张系统分析表.xlsx').replace(REP/'OISST用途与抗攻击联合结果.xlsx');CHECKS.extend(helper.CHECKS)
    for path in ['scripts/rp1/report_oisst_joint_v1.py','scripts/rp1/prepare_legacy_grids_v4.py','scripts/rp1/daily_mhw_dhw_v1.py',
                 'data/derived/legacy_uniform_v4/D04/prepared.npz','data/derived/legacy_uniform_v4/D04/model.npz']:
        if (ROOT/path).exists():source[path]=e.A.sha(ROOT/path)
    for r in results:
        path=OUT/'configurations'/r['config_id']/'complete.json';source[e.rel(path)]=e.A.sha(path)
    e.write(REP/'source_manifest.json',source)
    e.write(REP/'verification.json',dict(status='VERIFIED',checks=CHECKS,replayed_attacks=21,recomputed_science_products=2,
        scope='630 observations checked, 21 deterministic attack/decode replays, QIM2/5 repeat0 full science recomputation; no new samples counted'))
    e.write(REP/'summary.json',dict(status='complete',configurations=7,products=21,attacks=630,clean_checks=21,new_science_scores=6,
        new_embeddings=0,new_training=0,decoder_errors=sum(r['解码异常数'] for r in summaries),checks=len(CHECKS)))
    report(p,mainrows,summaries,limits)
    print(json.dumps({'status':'VERIFIED','checks':len(CHECKS),'rows':len(details)},ensure_ascii=False))

def report(p,rows,summaries,limits):
    simple=[dict(方法=r['方法'],总NRMSE=fmt(r['总NRMSE']),MHW改变百分比=fmt(r['MHW成员改变百分比']),DHW变化RMSE=fmt(r['DHW变化RMSE摄氏度周']),
                 **{f'{v}%扰动：平均BER（%）':fmt(r[f'{v}%扰动平均BER百分比']) for v in e.LEVELS}) for r in rows]
    text=f'''# OISST用途影响与抗攻击能力联合实验

日期：2026-11-09。已完成7个配置、21份已有含水印数据的联合评价：补算6份QIM数据的科学用途指标，执行630次攻击测试和21次无攻击核验。没有重新嵌入、训练模型、调整参数或新增水印消息。

## 1. 实验条件

- 输入为相同的932×464×1数组，共432448个有效SST数值单元。932为格点数，每个格点有464天数据；攻击单位是“格点—时刻的SST单元”，不是删除记录或修改整条时间序列。
- 每配置使用已有3组密钥/消息，消息长度均为64位。各方法保留原生辅助信息、输出协议和接收端处理；不同方法的密钥/消息不必相同，QIM四档沿用相同三组凭据。
- 随机修改1%、5%、10%的有效单元，实际数量分别为4324、21622、43244（向下取整）。每个被选单元随机增加或减少0.01个训练标准差，即约±{p['amplitude_celsius']:.8f}℃。
- 每组凭据使用10个位置种子，每档有3×10＝30次测试；7×3×3×10＝630次。对应重复和种子在所有配置间共享位置、方向，不同强度使用嵌套位置集合。
- 时间、空间索引及形状不变。只按已登记字段范围裁剪，实际无裁剪；接收端仍使用原有量化/舍入流程。本批每个选中的单元均发生实际修改，量化后改动数也逐次记录。
- 数值和科学用途指标比较原始数据与**攻击前最终含水印数据**，含必要量化的总影响。攻击后仅评价水印恢复，不将攻击造成的科学计算变化混入嵌入成本。
- MHW/DHW沿用固定气候基线和已有计算公式，按每格点365个评分日评价；前后时间上下文保持原协议。DHW为本项目已有的OISST适配指标，不是官方CoralTemp产品或实际珊瑚白化预测。

配置、输入哈希、产品文件哈希及攻击位置在执行前冻结，见[协议](../configs/rp1/oisst_joint_v1/protocol.json)。所有无攻击核验的BER均为0；没有解码异常。QIM全部攻击测试的CRC也通过；其他三方法无同一CRC接口，表中记为不适用。

## 2. 联合结果

本报告以**平均比特错误率（BER）**为主要保护指标。每次测试的BER为错误或未恢复的消息位数除以64；每个扰动比例下取30次测试的算术平均。下表的BER以百分数表示，越低说明位恢复错误越少。表头中的1%、5%、10%表示被扰动的数值单元比例，与BER的百分数含义不同。

用途指标为三份已有含水印数据的均值，DHW变化RMSE单位为℃·周。最大BER、逐次BER及完整恢复次数保留在配套表中，完整恢复次数仅作辅助记录，不作为主要筛选条件。

{md(simple,list(simple[0]))}
随着扰动比例从1%增至10%，HGW的平均BER从0升至0.260417%，SDHSW从0.104167%升至4.11458%，WATERMILL从2.23958%升至19.4792%。QIM四档参数的平均BER均为0。三个非QIM方法中，HGW在各档扰动下的平均BER最低；WATERMILL的数值和科学用途损失较低，但BER较高。

## 3. 这些结果如何用于选择

**方法选择应结合允许的平均BER与用途损失。** 以10%稀疏扰动为例：

- 若要求平均BER=0，本批只有QIM四档满足，其中strength=1的三项用途损失最小。
- 若允许平均BER≤1%，HGW和QIM四档均满足。HGW的平均BER为0.260417%，NRMSE、MHW成员变化和DHW变化均低于这些QIM配置。
- 若允许平均BER≤5%，SDHSW也满足，其平均BER为4.11458%。它的NRMSE和DHW变化低于HGW，但MHW成员改变比例更高，需要按目标科学用途取舍。

上述BER上限仅用于说明候选如何随要求变化，不是通用合格标准。WATERMILL在10%扰动下的平均BER为19.4792%，不满足上述示例要求；不能仅因用途损失低而推荐。其他扰动比例和BER上限的结果见工作簿“共同保护要求比较”。

**参数选择方面，现有结果支持优先采用QIM strength=1。** 四档参数在三档扰动下的平均BER均为0，增大参数未进一步降低本批BER，却增加了用途损失。strength从1增至10，NRMSE从0.000965762增至0.00699471，MHW成员改变从0.204598%增至1.64521%，DHW变化RMSE从0.0313023增至0.0977203℃·周。新增的strength=2、5评分补齐了中间点，变化见完整表。

这些参数结论限于本批稀疏扰动：扰动幅度固定，尚未测试更大幅度、密集噪声、删除或重排，不能推断增大strength在其他条件下也无效。已测平均BER为0，也不保证新数据或其他攻击下仍为0。不同配置使用原生辅助信息和冗余，不是等辅助存储量或等嵌入预算的算法排名。参数点和方法取自已有成功配置，本批不估计未经筛选的总体成功率。

## 4. QIM的strength具体含义

本项目的QIM为量化索引调制。设strength为s，忽略密钥生成的偏移量时，用于表示比特0的量化点为…、0、2s、4s、…，表示比特1的点为…、s、3s、5s、…：两类点交错排列。

因此，**strength控制两类量化点之间的间隔；同一比特相邻量化点的间隔是2×strength**。嵌入时将数值移到目标比特对应的最近量化点；提取时比较数值到两类量化点的距离。本实现还使用密钥偏移、多单元分组汇总、CRC和重复编码。

OISST接收端使用约0.01℃的内部刻度，所以对应关系为：

| strength | 两类量化点间隔 | 同类点间隔 |
|---|---|---|
| 1 | 约0.01℃ | 约0.02℃ |
| 2 | 约0.02℃ | 约0.04℃ |
| 5 | 约0.05℃ | 约0.10℃ |
| 10 | 约0.10℃ | 约0.20℃ |

strength不是百分比，也不是每个数据值实际增加的量。量化后还执行原有舍入与修改预算限制；该批预算最多为7个内部刻度，约0.07℃，因此strength=10并不表示最终数据允许改动0.10℃。数据用途代价应看最终保存数据的实测值。

较大的间隔会增大理想量化点到判决边界的距离，但消息恢复还取决于舍入、裁剪、冗余和攻击方式，不能据此保证整个系统更鲁棒。本次稀疏扰动下，四档参数的平均BER均为0。

实现依据：[量化及距离评分](../SciWaterBench/owb/methods.py)、[固定点表示与预算](../src/watermark/benchmark/numerical_adapters_v2.py)、[导出与接收端恢复](../scripts/rp1/minimum_budget_v1.py)。上述摄氏度换算仅针对本批OISST刻度，不直接用于其他数据集。

## 5. 交付与核验

- [OISST用途与抗攻击联合结果.xlsx](../reports/rp1_oisst_joint_v1/OISST用途与抗攻击联合结果.xlsx)：联合总表、攻击分档汇总、逐份用途评分、630次攻击明细、共同保护要求比较、全部科学指标。
- [联合结果CSV](../reports/rp1_oisst_joint_v1/联合结果总表.csv)、[逐次攻击CSV](../reports/rp1_oisst_joint_v1/逐次攻击结果.csv)。每行保留配置编号，可对应旧总表；旧批次文件保持不变。
- [验证记录](../reports/rp1_oisst_joint_v1/verification.json)：检查所有记录与源文件一致性，并按每份数据选取1次攻击重新构造和解码，共21次；另独立重算QIM强度2、5各1份完整科学评分。这些确定性复核不作为新增样本。
- [结果来源哈希](../reports/rp1_oisst_joint_v1/source_manifest.json)、[实验脚本](../scripts/rp1/oisst_joint_utility_robustness_v1.py)、[汇总验证脚本](../scripts/rp1/report_oisst_joint_v1.py)。原始记录位于`results/rp1_oisst_joint_v1/`；攻击后数组可由原文件和已保存的位置/方向精确重建，并核对逐次哈希。

本批结果由实际执行和保存记录得到，文稿使用AI辅助整理。它补充了OISST稀疏数值扰动下的条件比较；零水印、存在性检测、旧E02计划中的删除攻击及HAR结果不在本批范围内。
'''
    (ROOT/'docs/RP1_OISST_Joint_Utility_Robustness.md').write_text(text,encoding='utf-8')

if __name__=='__main__':main()
