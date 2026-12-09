"""Link earlier protocol pages to the current execution record."""
from pathlib import Path
import html
import json
import re

ROOT=Path(__file__).resolve().parents[2]


def add_execution_notice(page):
    pointer=ROOT/'configs/rp1/k1_current_execution.json'
    if not pointer.exists():
        return page
    c=json.loads(pointer.read_text())
    target='../'+Path(c['report']).parent.name+'/'+Path(c['report']).name
    if c.get('watermark_experiments_run'):
        heading='当前进度：Dry Bean与HTRU2首批水印用途实验已完成。'
        text='24个水印条件、72项分类比较已完成，包含固定模型读取水印数据和水印数据训练；无攻击BER均为0。气体数据仍保留为困难案例。下方保留原阶段记录，当前结果见'
        tail=''
        if c.get('qim_formal_comparison_excluded'):
            heading='当前纠正：首批QIM退出正式算法比较。'
            text='首批QIM只修改64个单元，省略了载体分组与组内提取汇聚；其12个条件、36项评分保留为诊断。原始记录与Li-T结果保留，当前说明见'
        if c.get('qim_grouped_v2_completed'):
            heading='当前进度：QIM分组修正版已完成，其他算法检查已列出。'
            text='修正版QIM的12个新条件、36项分类比较已完成，全部登记候选单元参与嵌入；Li-T原有结果保留。首批仅64个载体单元的QIM仍只作诊断。35个算法接口的处理清单与当前结果见'
    else:
        heading='当前进度：三套分类原始基线已完成。'
        text='Dry Bean和HTRU2可推进水印用途比较；气体数据几乎漏识别类别6，暂不作为主结论依据。下方保留原阶段记录，当前结果见'
        tail='水印与BER实验尚未运行。'
    if c.get('extensions_v4_completed'):
        heading='当前进度：ATBaM、Li2005扩展实验已完成。'
        text='新增24个水印条件和72项分类评分；合并分组QIM、Li-T后，共48个条件、144项分类比较，无攻击BER均为0。全部条件单次执行，已有结果复用。当前结果见'
    if c.get('extensions_v5_completed'):
        heading='当前进度：四种新增实现已完成，累计八种实现。'
        text=f'本轮新增48个条件、144项分类评分；累计96个条件、288项评分。新增条件中{c["new_zero_ber_conditions"]}个BER为0，{c["new_nonzero_ber_conditions"]}个BER非零，按条件单列。全部单次执行，已有结果复用。当前结果见'
    if c.get('utility_gate_applied'):
        heading='当前规则：无攻击BER=0且约束通过，才进入用途评价。'
        text='正式用途比较保留89个条件、267项分类评分。7个误码条件退出用途比较，其已有21项评分仅归档。下方为原阶段记录，当前正式结果见'
    if c.get('remaining_v7_completed'):
        heading='当前进度：剩余算法整批扩展已完成，累计测评23种算法。'
        text='新增15种实现、164个条件；当前188个修改型条件进入用途评价，共564项正式评分，64个误码条件不纳入。另有8个零水印注册条件。剩余12种的任务或实现缺口已单列。下方保留原阶段记录，最新总表见'
    if c.get('governance_report'):
        policy='../'+Path(c['governance_report']).parent.name+'/'+Path(c['governance_report']).name
        tail+=' 当前准入与执行规范已统一：存在性检测接口排除出整个benchmark。<a href="'+html.escape(policy,quote=True)+'">查看统一名单与规则</a>。已有同条件实验不重跑。'
    notice='<section id="k1-current-execution" style="border-left:5px solid #386e8f;background:#edf4f8;padding:18px;margin:0 0 20px"><strong>'+heading+'</strong><p>'+text+'<a href="'+html.escape(target,quote=True)+'">最新执行记录</a>。'+tail+'</p></section>'
    if 'id="k1-current-execution"' in page:
        return re.sub(r'<section id="k1-current-execution".*?</section>',lambda _:notice,page,count=1,flags=re.S)
    return page.replace('<main>','<main>'+notice,1) if '<main>' in page else page.replace('<body>','<body>'+notice,1)
