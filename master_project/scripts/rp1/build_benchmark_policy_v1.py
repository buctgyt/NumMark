"""Generate current membership views and a compact policy delivery; no experiments."""
from pathlib import Path
import csv
import html
import json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_benchmark_policy_20261114'
REG='configs/rp1/benchmark_registry_v1.json'


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def sync_views():
    data=json.loads((ROOT/REG).read_text())
    admitted=[r for r in data['methods'] if r['status']=='admitted']
    excluded=[r for r in data['methods'] if r['status']=='excluded']
    pending=[r for r in data['methods'] if r['status']=='pending']
    common=dict(version='3.0',updated=data['date'],registry=REG,
                current_runner=data['entrypoint'],purpose='由统一名单生成；历史清单不提供当前准入')
    def record(r):
        return dict(method=r['id'],name=r['id'],include_in_current_rp1=r['status']=='admitted',
                    reason=r['reason'],aliases=r['aliases'],datasets=r.get('datasets',[]),stages=r.get('stages',[]))
    write(ROOT/'configs/rp1/rp1_current_baseline_scope.json',dict(common,
          active_methods=[record(r) for r in admitted],excluded_methods=[record(r) for r in excluded],
          pending_methods=[record(r) for r in pending],
          historical_snapshot='reports/rp1_benchmark_policy_20261114/备查/configs/rp1/rp1_current_baseline_scope.json'))
    write(ROOT/'configs/rp1/k1_algorithm_admission_v2.json',dict(common,
          scope='当前K1任务；全局排除规则同样适用',allowlist=[r['id'] for r in admitted],
          excluded_from_benchmark=[r['id'] for r in excluded],pending=[r['id'] for r in pending]))
    return data


def build():
    data=sync_views();OUT.mkdir(parents=True,exist_ok=True)
    labels={'admitted':'已准入指定任务','pending':'待核验，不执行','excluded':'排除出benchmark'}
    rows=[{'实现':r['id'],'处理':labels[r['status']],'适用任务':'Dry Bean、HTRU2；S1、S2' if r['status']=='admitted' else '不进入当前执行清单',
           '理由':r['reason'],'旧名称':'、'.join(r['aliases']) or '无'} for r in data['methods']]
    with (OUT/'当前算法名单.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    def table(items):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in items[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r.values())+'</tr>' for r in items)+'</tbody></table></div>'
    count=sum(r['status']=='admitted' for r in data['methods'])
    report=data.get('current_results','reports/rp1_k1_extensions_20261115/DryBean_HTRU2_四种水印用途实验结果.html')
    result_url='../'+Path(report).parent.name+'/'+Path(report).name
    body=f'<h1>Benchmark 规则统一</h1><p class="lead">当前有{count}种具体水印实现准入Dry Bean、HTRU2的S1、S2任务。算法及适用范围见下表。存在性检测接口退出整个benchmark；待核验实现不执行。</p><p>实现准入与单个实验条件的结果分开记录。BER非零、字段或预算不通过的条件只保留保护记录，不进入宏F1等后续用途评价，也不启动转换对照的训练与评分。历史已算出的用途指标仅归档，退出正式汇总。已完成条件复用，评价指标数量不变。</p><p>S1：固定原始模型，用水印数据作为评价输入。S2：用水印训练数据建立模型，在干净评价数据上评分。零水印若数值、标签、顺序全部不变且BER=0，复用原始模型与预测，不重复训练。</p>'
    body+='<nav><a href="当前算法名单.csv">下载全部名单</a><a href="../../configs/rp1/benchmark_registry_v1.json">统一配置</a><a href="../rp1_metric_framework_20261112_v4/评价指标体系表_BER统一版.html">评价指标体系表</a><a href="'+html.escape(result_url,quote=True)+'">当前实验结果</a></nav>'
    body+='<h2>当前准入</h2>'+table([r for r in rows if r['处理']==labels['admitted']])
    body+='<h2>四项要求如何执行</h2>'+table([
        {'要求':'统一算法名单','处理':'统一配置是唯一准入来源。旧总清单和K1清单由它生成。存在性检测接口排除，未登记和待核验实现均不执行。'},
        {'要求':'执行前检查','处理':'新入口先检查算法、数据集、S1/S2阶段、单次执行、无附加编码和数值预算。启动worker也执行检查。相同历史条件跨输出版本复用。'},
        {'要求':'原生提取后评分','处理':'提取不接收真实消息。按登记字段读取原生最终信息位，再与原始信息位比较；擦除计误码，分母不变，不读取接口自报BER替代评分。'},
        {'要求':'统一预算','处理':'修改型入口同时检查逐单元上限和显式NRMSE预算B；零水印要求数值逐值不变，不设置alpha重复注册。常量字段保持不变。'}])
    body+='<h2>评分接口的具体处理</h2><p>每个具体版本登记原生最终信息位的字段，缺少该字段直接报错，不回退。ATBaM及本轮Hu、Zhou、Sardroudi使用 paper_bits；Zhou保留原生BCH及图像恢复，Sardroudi保留原生图像恢复。SelfID与当前零水印版本使用32原始信息位；其他具体版本的位数以准入登记为准。保留原论文编码，不额外添加CRC或纠错。具体版本准入不扩展到同名旧接口。</p>'
    body+='<h2>已有预算怎样解释</h2><p>2026年11月14日的QIM、Li-T旧批次事前登记了 |Δx<sub>ij</sub>| ≤ αs<sub>j</sub>。若p个非恒定字段中只有k个允许修改，则 NRMSE ≤ α√(k/p) ≤ α。新入口明确登记B=α，并保留更细的逐单元限制。这个推导不改变历史实验的事前登记内容，也不产生新的容量或准入结论。</p><p>已完成条件只引用原协议和结果，不因新入口或新预算字段重新嵌入、训练或评分。新的条件才使用新入口的预算检查。</p>'
    for status in ['excluded','pending']:
        group=[r for r in rows if r['处理']==labels[status]]
        body+=f'<details><summary>{labels[status]}：{len(group)}个登记项</summary>'+table(group)+'</details>'
    runner=html.escape(data['entrypoint'])
    body+='<details><summary>执行入口与核验</summary><p>只读检查命令：</p><pre>.venv-rp1-k1/bin/python '+runner+' validate</pre><p>当前入口按登记版本执行。旧执行器、冻结源码和配置保留，历史条件不重跑。</p><p>合成测试覆盖准入拒绝、原生字段选择、擦除分母和预算边界；各批结果报告提供保存产物的独立核验记录。</p></details>'
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Benchmark规则统一</title><style>@font-face{font-family:LocalCN;src:url(../rp1_metric_framework_20261112_v4/ui_font.ttf)}body{margin:0;background:#f4f6f8;color:#213746;font:16px/1.75 LocalCN,"Microsoft YaHei",sans-serif}main{max-width:1100px;margin:auto;padding:30px 22px}h1{color:#000;font-size:28px}h2{font-size:21px}.lead{font-size:18px}nav{display:flex;gap:18px;flex-wrap:wrap}a{color:#246889}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white;margin:14px 0}th,td{text-align:left;vertical-align:top;padding:12px;border:1px solid #dce3e8;overflow-wrap:anywhere}th{background:#eaf0f4}details{margin:20px 0;background:white;padding:16px}summary{cursor:pointer;font-weight:bold}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><main>'+body+'</main></html>'
    (OUT/'Benchmark规则统一与当前算法名单.html').write_text(page)
    print(json.dumps({'report':str(OUT/'Benchmark规则统一与当前算法名单.html'),'counts':{s:sum(r['status']==s for r in data['methods']) for s in labels}},ensure_ascii=False))


if __name__=='__main__':build()
