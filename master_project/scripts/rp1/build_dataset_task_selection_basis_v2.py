"""Organize the selection table by structure, task and shared algorithm rules.

Only documentation is generated. The v1 module supplies the five-question text;
its build function is never called. Current admission records remain read-only.
"""
from pathlib import Path
from collections import Counter
import csv, hashlib, html, importlib.util, json, shutil, zipfile
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_metric_framework_20261112_v4'
TITLE='数据集与任务选取依据表'

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

GROUPS=['表格数据','时间序列数据','网格数据']
# Structure is the data organization registered for this evaluation, not the
# original provider's file format and not the model's internal feature matrix.
FEATURES={
 'D01':(0,'整数金额；13个可修改字段，类别与还款状态固定','客户记录；相同完整输入分组'),
 'D08':(0,'11个连续理化字段；颜色固定，评分为数值目标','样本记录；相同量化输入及颜色分组'),
 'D11':(0,'3个整数计数＋6个连续字段；其他类别字段固定','访问记录；相同完整输入分组'),
 'D12':(0,'8个整数状态字段；时间字段固定，稀有类单列支持数','状态记录；重复输入分组，保留官方测试'),
 'D13':(0,'7个连续配比量＋整数龄期；强度目标固定','材料记录；同配方不同龄期同组'),
 'D17':(0,'80个连续材料描述符；描述符单位及物理约束未齐','材料记录；组成、化学式和相同描述符合并分组'),
 'D21':(0,'训练侧选定512个非负连续表达字段；类别固定','样本记录；固定482/119/80/120划分'),
 'D23':(0,'17个连续低层特征可修改；其他输入及标签固定','模拟事件记录；固定10万条子集和划分'),
 'D24':(0,'10个整数数值字段＋44个固定类别指示；角度有范围约束','森林记录；相同完整输入分组，不声称空间隔离'),
 'D04':(1,'连续海温（℃）；气候参照固定；来源为时空网格','当前按单格点464日窗口组织；年份分区，365日评分'),
 'D09':(1,'4个连续电力字段＋3个整数分表字段；不同单位分开','每整点取原始一分钟记录，非小时平均；时间分区'),
 'D10':(1,'11个连续污染物／气象量；站点和时间固定','站点小时序列；同站点构造窗口，按时间分区'),
 'D14':(1,'6通道连续加速度／角速度；采样轴固定','128点窗口；按受试者划分'),
 'D15':(1,'4通道连续温度（℃）；工况标签固定','60点周期；工况组合分组，阶段边界隔离'),
 'D16':(1,'2个整数能耗字段＋24个连续环境量；单位不同','10分钟记录；六步历史，按时间分区'),
 'D19':(1,'6个连续气象／流量变量；非负量按字段约束','32日窗口；已知流域按时间分区，非未见流域测试'),
 'D20':(1,'12导联连续波形；标签与采样轴固定','1000点×12导联；按患者隔离折划分'),
 'D07':(2,'2个连续速度分量；保留源单位，不强称SI单位','64×64网格×8帧；独立模拟轨迹分区'),
 'D18':(2,'5个连续气象变量；温度K、气压Pa、风速m/s','4×4位置×8时刻；当前模型按位置池化，不使用邻域'),
 'D25':(2,'原始1m整数高程；计算输出为连续角度','64×64地形块；单瓦片分区，内部62×62评分'),
 'N01':(1,'拟使用7个连续油温／负载量；字段精度待核对','小时序列；未来24步候选，时间划分待冻结'),
 'N02':(2,'连续Z500位势场（m²/s²）；坐标固定','拟用5.625度完整时空网格；时间划分待冻结'),
 'N03':(0,'连续几何参数＋离散朝向／分布编码；两个连续目标','建筑记录；拟按基础几何组合分组，索引待冻结'),
 'N04':(1,'64通道连续脑电；run与事件标签固定','事件窗口；拟按受试者分组，窗口和质控待冻结'),
}

# Primary task labels describe the operational input-output problem. Forecasting
# is a continuous-target problem separated here because time ordering matters.
TASKS={
 'D01-T01':('分类／二分类','A01'), 'D11-T01':('分类／二分类','A01'), 'D23-T01':('分类／二分类','A01'),
 'D12-T01':('分类／多分类','A01'), 'D21-T01':('分类／多分类','A01'), 'D24-T01':('分类／多分类','A01'),
 'D08-T01':('回归／单目标估计','A02'), 'D13-T01':('回归／单目标估计','A02'), 'D17-T01':('回归／单目标估计','A02'),
 'N03':('回归／多目标估计','A02'),
 'D14-T01':('分类／序列单标签','A03'), 'D15-T01':('分类／序列单标签','A03'), 'N04':('分类／序列单标签','A03'),
 'D20-T01':('分类／序列多标签','A04'),
 'D09-T01':('预测／未来单步数值','A05'), 'D10-T01':('预测／未来单步数值','A05'), 'D16-T01':('预测／未来单步数值','A05'),
 'D19-T01':('预测／未来单步数值','A05'), 'D18-T01':('预测／离散位置未来值','A05'), 'N01':('预测／未来多步数值','A05'),
 'D07-T01':('重建／同时刻缺测场','A06'), 'N02':('预测／未来完整场','A07'),
 'D04-T01':('固定计算／事件成员识别','A08'), 'D04-T02':('固定计算／阈值累计量','A08'),
 'D09-T02':('固定计算／差额核算','A08'), 'D10-T02':('固定计算／日均汇总','A08'),
 'D10-T03':('固定计算／峰时定位','A08'), 'D13-T02':('固定计算／比值计算','A08'),
 'D25-T01':('固定计算／坡度','A08'), 'D25-T02':('固定计算／坡向','A08'),
 'D21-S01':('聚类／固定五簇分组','A09'), 'D15-S01':('异常检测／正常参考','A10'),
}

RULES=[
 ('A01','表格单标签分类','统一考虑线性分类器与树模型；二分类／多分类使用对应输出头。上一版逻辑回归、ExtraTrees、提升树为候选集合。','同任务共享字段、标签、划分和评分样本；开发集选家族内配置，冻结后比较水印影响。','模型家族可以共用，不能把不同数据集的类数或正则化参数强行设成相同。'),
 ('A02','表格连续目标回归','统一考虑Ridge与非线性树回归器；多目标使用明确的联合输出或逐目标包装。','同任务共用输入及目标；多目标按分量保留单位与评分，模型选择只用原始开发集。','评分回归与物理量回归分开解释；两个不同单位的误差不能直接合成一个RMSE。'),
 ('A03','序列单标签分类','统一考虑固定特征分类流程、序列变换流程和直接波形学习流程；具体模型清单待组内比较后冻结。','同任务共用窗口、通道及标签；受试者或工况隔离；特征提取规则、变换和模型均冻结。','不同流程比较的是整条用途流程；不能将波形与人工特征的差别全部归因于分类器。'),
 ('A04','序列多标签分类','逐标签逻辑回归或多标签波形模型；每个标签独立输出，不使用互斥softmax。','同任务固定患者划分、标签集合；逐标签阈值仅在原始开发集确定，冻结后评估。','与A03共用信号处理约束，但输出与阈值规则不同。'),
 ('A05','时间或离散位置预测','统一考虑线性滞后模型、非线性滞后模型和序列模型；同任务的信息窗口相同。','输入只能来自预测时已可用信息；未来目标保持干净；按时间划分，单步／多步和变量分别登记。','ERA5虽保留4×4网格，当前任务按位置池化，沿用本规则；不能据此视作A07完整场预测。'),
 ('A06','同时刻缺测场重建','保留固定POD基底与观测系数求解；其他空间重建方法作为候选，不换成未来预测来比较。','训练侧拟合基底；各方法共用观测掩膜与完整原始真值；只在非观测位置评分。','新模型需要足够独立轨迹；当前每阶段4条不等于已验证新空间模型。'),
 ('A07','未来完整场预测','统一考虑不使用邻域的预测参照与使用空间关系的模型；具体实现随任务配置冻结。','同任务共享完整输入场、未来目标、时间跨度及空间权重；保留坐标和边界规则。','不同变量、时效和分辨率不直接混分；WeatherBench目前仍为新增候选。'),
 ('A08','固定领域或派生计算','算法由具体用途定义：事件程序、累计公式、差分或比值；统一的是程序冻结与评分接口。','固定外部参照、参数、单位和有效位置；原始程序输出作保持参照；离散／连续结果按已有指标分别评分。','不要求MHW与坡度使用同一公式；日均等与统计量重复的结果不计额外核心用途证据。'),
 ('A09','指定聚类流程','保留现有固定K-means；需要扩大聚类模型覆盖时另定共同集合。','训练侧拟合并冻结表示和中心；真实类别用于外部质量评价，原始簇标签用于一致性评价。','当前只回答指定聚类流程问题；新实验单次初始化，历史模型不改写。'),
 ('A10','正常参考异常检测','保留现有kNN异常分数；新方法必须共享正常训练范围及异常标签定义。','正常训练参考固定；阈值只用原始开发集确定；冻结测试标签与评分范围。','与有监督状态分类分开；不把指定异常定义推广为所有故障。'),
]

# Correct the old implication that two tasks of the same type are redundant.
COVERAGE={
 'D08-T01':'11个理化输入与有序评分目标；与材料回归同组比较，是否取舍须结合目标和数值分布。',
 'D09-T01':'小时级用电、混合整数与连续测量；可与水文任务共同检验预测规则，不能仅因同为单步预测删去。',
 'D10-T01':'多站点污染物和气象变量；时间变化特征需与其他预测任务比较后判断覆盖增量。',
 'D11-T01':'计数、时长与比率混合；与整数金额二分类不同，同类任务可保留多个数据条件。',
 'D15-T01':'设备周期和工况组合；与跨受试者动作识别共享分类规则，数据依赖结构不同。',
 'D16-T01':'10分钟频率、26变量及整数能耗；与小时用电按尺度和变量依赖比较，尚不能判定冗余。',
 'D17-T01':'80个材料描述符与连续温度目标；输入维度和物理约束不同于Concrete，应在回归组内比较。',
 'D23-T01':'模拟事件及低层运动学特征；与业务二分类同组比较，保留与否还需结合原始模型效用。',
}

# The stage names describe where marked values enter the downstream use,
# not when the watermark algorithm performs embedding.
USAGE={
 'A01':('模型应用阶段','评价样本的数值字段','监督训练','原始训练集拟合分类器；评价时固定模型和预处理参数。'),
 'A02':('模型应用阶段','评价样本的数值字段','监督训练','原始训练集拟合回归器；评价时固定模型和预处理参数。'),
 'A03':('模型应用阶段','评价窗口的信号数值','监督训练','原始训练集拟合分类器；评价时固定处理规则和模型，按输入重算特征。'),
 'A04':('模型应用阶段','评价窗口的心电数值','监督训练','原始训练集拟合逐标签分类器；评价时固定模型、预处理参数和标签阈值。'),
 'A05':('模型应用阶段','评价样本的历史输入','监督训练','原始训练集拟合预测器；评价时固定模型，未来目标保持原值。'),
 'A06':('重建阶段','固定观测位置的速度值','基底拟合','原始训练场拟合POD基底；评价时固定基底和观测位置，按观测求解系数。'),
 'A07':('模型应用阶段','评价样本的历史输入场','监督训练','原始训练集拟合预测器；评价时固定模型，未来目标场保持原值。'),
 'A08':('程序计算阶段','评价数据中的计算输入','固定程序','无需训练模型；固定公式、参数和有效位置，分别计算原始输入与含水印输入的输出。'),
 'A09':('模型应用阶段','评价样本的表达数值','无监督拟合','原始训练集拟合K-means中心；评价时固定中心和标准化参数，按输入分配簇。'),
 'A10':('模型应用阶段','评价周期的温度数值','参考库建立','原始正常训练样本建立kNN参考库；评价时固定参考库、特征规则和检测阈值。'),
}
USAGE_INPUT={
 'D04-T01':'评价窗口的海温','D04-T02':'评价窗口的海温',
 'D09-T02':'功率与分表数值','D10-T02':'小时PM2.5','D10-T03':'小时PM2.5',
 'D13-T02':'水与胶凝材料用量','D25-T01':'高程网格','D25-T02':'高程网格',
}
USAGE_RULES=[
 ('字段含义','水印作用阶段指含水印数据进入下游流程的位置；模型建立方式说明模型、基底或参照如何获得。'),
 ('监督训练','模型在原始训练集拟合，配置在原始开发集选择；评价时固定模型及预处理参数。各数据集分别训练。'),
 ('拟合与参照','POD基底、聚类中心和正常参考库由原始训练数据建立；气候参照由指定历史数据建立。评价时均固定。'),
 ('输入处理','从含水印输入重算特征、滞后量或重建系数；特征规则、标准化参数和模型参数保持固定。'),
 ('评价参照','标签、未来目标、完整场真值和原始程序输出保持原值；按任务登记选择评分参照。'),
 ('结论范围','本表评价既定模型或程序接收含水印输入后的用途变化。含水印训练数据用于重新训练的影响需另设任务。'),
 ('实施状态','28项已有用途沿用登记流程；4项新增候选按本表安排，尚未建立模型。共同算法规则中的新增模型仍待落实。'),
]

def build():
    old=module('selection_text_v1',ROOT/'scripts/rp1/build_dataset_task_selection_basis_v1.py')
    archive=OUT/'备查材料/选取依据表_v3.1'
    if not archive.exists():
        archive.mkdir(parents=True)
        for p in OUT.glob(TITLE+'.*'):shutil.copy2(p,archive/p.name)
        for name in ['数据集与任务选取五问依据.csv','数据集与任务共同算法规则.csv','selection_basis_verification.json','selection_basis_workbook_verification.json','selection_basis_browser_verification.json','选取依据表预览.png']:
            p=OUT/name
            if p.exists():shutil.copy2(p,archive/name)
    regp=OUT/'任务指标登记.json'; confp=ROOT/'configs/rp1/task_admission_review_v4_3.json'; planp=old.PLAN
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [regp,confp,planp,OUT/'已通过任务.csv']}
    reg=json.loads(regp.read_text()); byid={t['task_id']:t for t in reg['tasks']}
    conf=json.loads(confp.read_text()); plan=json.loads(planp.read_text())
    rules={r[0]:r for r in RULES}; records=[]; evidence={}
    for tid,advice,name,*answers in old.DATA:
        key=tid.split('-')[0]; group,numeric,unit=FEATURES[key]; task,rid=TASKS[tid]
        answers[1]=COVERAGE.get(tid,answers[1])
        if tid=='N04':answers[1]='64通道脑电与跨受试者运动想象；与动作、心电信号按通道结构和用途比较后决定增量。'
        if tid=='N03':answers[1]='同一表格输入对应两个连续目标；新增多目标覆盖，实施优先级仍待与其他缺口比较。'
        stage,affected,establishment,protocol=USAGE[rid]
        affected=USAGE_INPUT.get(tid,affected)
        if tid.startswith('D04'):
            establishment='固定程序＋历史参照'
            protocol='按指定历史期建立气候参照；评价时固定参照、阈值和计算程序。'
        status='待建立' if tid.startswith('N') else ('已配置' if rid=='A08' else '已建立')
        records.append(dict(id=tid,name=name,structure=GROUPS[group],numeric_features=numeric,input_unit=unit,task_category=task,algorithm_rule=rid,watermark_stage=stage,affected_input=affected,model_establishment=establishment,establishment_status=status,usage_protocol=protocol,recommendation=advice+'（初步）',answers=answers))
        if tid in byid:
            t=byid[tid];a=t['admission'];mp=ROOT/conf['datasets'][key]['metadata'];sources[str(mp.relative_to(ROOT))]=hashlib.sha256(mp.read_bytes()).hexdigest()
            evidence[tid]=dict(kind='existing',source_metadata=str(mp),baseline=a.get('原始性能或输出基线'),implementation=t['program'],reference=t['reference'],input_fields=a.get('input_fields'),files=a.get('核查来源'))
        else:
            refid={'N01':'R09','N02':'R11','N03':'R12','N04':'R13'}[tid]
            ref=next(r for r in plan['references'] if r['编号']==refid)
            evidence[tid]=dict(kind='candidate',source_url=ref['链接'],implementation='待冻结，未执行',reference=answers[2])
    records.sort(key=lambda r:(GROUPS.index(r['structure']),r['algorithm_rule'],r['id']))
    primary=[]; detail=[]
    for r in records:
        primary.append({'数据结构':r['structure'],'数据集与任务':r['id']+' · '+r['name'],'数值特征':r['numeric_features'],'样本形式与数据划分':r['input_unit'],'任务类别':r['task_category'],'水印作用阶段':r['watermark_stage']+'；'+r['affected_input'],'模型建立方式':r['model_establishment']+'（'+r['establishment_status']+'）；'+r['usage_protocol'],'共同算法规则':r['algorithm_rule']+' · '+rules[r['algorithm_rule']][1],'选取建议':r['recommendation']})
        detail.append(dict(zip(['任务编号']+old.HEADERS[1:],[r['id']]+r['answers'])))
    rule_rows=[dict(zip(['规则编号','适用任务','代表性方法安排','共同规则','例外与解释'],r)) for r in RULES]
    usage_rows=[{'说明项':k,'规则':v} for k,v in USAGE_RULES]
    tables=[('分类主表',primary),('五问依据',detail),('共同算法规则',rule_rows),('作用阶段与建立规则',usage_rows)]
    filenames=[TITLE,'数据集与任务选取五问依据','数据集与任务共同算法规则','数据集与任务作用阶段与建立规则']
    for filename,(_,rr) in zip(filenames,tables):
        with (OUT/(filename+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,list(rr[0]));w.writeheader();w.writerows(rr)
    lib=module('framework_docs_v2',ROOT/'scripts/rp1/build_metric_framework_v4.py');lib.OUT=OUT
    lib.make_workbook(tables,filename=TITLE+'.xlsx',verification='selection_basis_workbook_verification.json')
    payload=dict(version='v3.2',date='2026-11-13',scope='按数据结构组织，逐项登记水印作用阶段与模型建立方式；不改动现有准入结论',rows=records,evidence=evidence,rules=rule_rows,usage_rules=usage_rows,structure_counts=dict(Counter(r['structure'] for r in records)),source_sha256=sources,experiments_run=False)
    (OUT/(TITLE+'.json')).write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    esc=html.escape
    blocks=[]
    for group in GROUPS:
        rs=[r for r in records if r['structure']==group]; trs=[]
        for r in rs:
            ev=evidence[r['id']]
            link=ev.get('source_metadata',ev.get('source_url'))
            qs=''.join(f'<dt>{esc(q)}</dt><dd>{esc(a)}</dd>' for q,a in zip(old.HEADERS[1:],r['answers']))
            source=f'<p>建立与评价：{esc(r["usage_protocol"])}</p><p><a href="{esc(link,quote=True)}">查看来源</a> · {esc(ev["implementation"])}</p>'
            if ev.get('baseline'):source+='<p>已有原始基线：'+esc(ev['baseline'])+'</p>'
            first=f'<strong>{esc(r["name"])}</strong><small>{r["id"]}</small><details><summary>五问依据与证据</summary><dl>{qs}</dl>{source}</details>'
            stage=esc(r['watermark_stage'])+'<small>'+esc(r['affected_input'])+'</small>'
            establishment=esc(r['model_establishment'])+'<small>'+esc(r['establishment_status'])+'</small><span>'+esc(r['usage_protocol'])+'</span>'
            vals=[first,esc(r['numeric_features']),esc(r['input_unit']),esc(r['task_category']),stage,establishment,f'<a href="#{r["algorithm_rule"]}">{r["algorithm_rule"]} · {esc(rules[r["algorithm_rule"]][1])}</a>',esc(r['recommendation'])]
            trs.append(f'<tr data-id="{r["id"]}">'+''.join('<td>'+v+'</td>' for v in vals)+'</tr>')
        headers=['数据集与任务','数值特征','样本形式与数据划分','任务类别','水印作用阶段','模型建立方式','共同算法规则','选取建议']
        blocks.append(f'<section class="group" data-group="{group}"><h2>{group} <small>{len(rs)}项</small></h2><div class="wrap"><table class="main"><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(trs)+'</tbody></table></div></section>')
    rule_html=''.join(f'<article id="{r[0]}"><h3>{r[0]} · {esc(r[1])}</h3><p>{esc(r[2])}</p><p>{esc(r[3])}</p><p class="muted">{esc(r[4])}</p></article>' for r in RULES)
    usage_html='<section id="usage"><h2>水印作用阶段与模型建立方式</h2><dl>'+''.join('<dt>'+esc(k)+'</dt><dd>'+esc(v)+'</dd>' for k,v in USAGE_RULES)+'</dl></section>'
    buttons='<button data-filter="全部" aria-pressed="true">全部32项</button>'+''.join(f'<button data-filter="{g}" aria-pressed="false">{g}</button>' for g in GROUPS)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>数据集与任务选取依据表</title><style>
    @font-face{font-family:doc;src:url('ui_font.ttf')}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f3f6f9;color:#203044;font-family:doc,'Microsoft YaHei',sans-serif;line-height:1.65}main{max-width:1560px;margin:auto;padding:25px}header,section{background:white;border:1px solid #dce4ec;border-radius:9px;padding:22px;margin-bottom:20px}h1,h2,h3{color:#000}h1{font-size:27px;margin:0 0 10px}h2{font-size:22px;margin:0 0 15px}h3{font-size:18px;margin:0 0 8px}p{margin:8px 0 12px}.muted,small{color:#5b6e81;font-size:13px}td small{display:block;margin:6px 0}.note{background:#eef4fa;padding:12px 16px;border-left:4px solid #3977aa}nav{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0}button,.download{font:inherit;background:white;border:1px solid #bdcddd;border-radius:5px;padding:6px 12px;color:#285c87;text-decoration:none;cursor:pointer}button[aria-pressed=true]{background:#254f73;color:white}input{font:inherit;padding:8px;width:min(450px,100%);border:1px solid #bdcddd;border-radius:5px}.count{margin-left:12px;color:#5b6e81}.wrap{overflow-x:auto}table{width:100%;table-layout:fixed;border-collapse:collapse;font-size:14px}th,td{text-align:left;vertical-align:top;border:1px solid #dce4ec;padding:12px;overflow-wrap:anywhere}th{background:#edf3f8}table.main{min-width:1400px}th:nth-child(1){width:16%}th:nth-child(2){width:12%}th:nth-child(3){width:13%}th:nth-child(4){width:8%}th:nth-child(5){width:10%}th:nth-child(6){width:20%}th:nth-child(7){width:12%}th:nth-child(8){width:9%}td:nth-child(6) span{font-size:13px}tbody tr:nth-child(even){background:#f8fafc}a{color:#266598}summary{color:#266598;cursor:pointer;font-size:13px}dt{font-weight:bold;margin-top:10px}dd{margin:3px 0 10px}details{font-size:13px}.rules{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}article{border:1px solid #dce4ec;padding:16px;border-radius:6px;scroll-margin-top:15px}footer{color:#5b6e81;font-size:13px;padding:8px 0}@media(max-width:900px){main{padding:12px}header,section{padding:15px}table{min-width:1100px}.rules{grid-template-columns:1fr}}@media print{nav,input,.count,.download{display:none}body{background:white}main{padding:0}header,section{border:0;padding:0}table{font-size:10px}.wrap{overflow:visible}details{display:none}section{break-before:page}article{break-inside:avoid}@page{size:A3 landscape;margin:12mm}}
    </style><main><header><div class="muted">2026-11-13 · 选取依据 v3.2 · 当前任务登记 v4.4</div><h1>数据集与任务选取依据表</h1><p>按数据结构分组，列明任务类别、水印作用阶段和模型建立方式；选取建议放在最后。共32项：28项已有用途和4项新增候选。</p><div class="note">本表在模型应用、重建或程序计算阶段引入含水印输入。需要训练或拟合的模型先由原始数据建立，评价时固定；含水印训练数据的影响需另设任务。<a href="#usage">查看建立与评价规则</a></div><p class="muted">按当前评价数据归类：保留空间网格的归入网格数据（含静态场与时变场）；其余保留时间顺序的归入时间序列数据；按字段组织记录的归入表格数据。OISST当前使用单格点日序列；ERA5保留4×4位置网格，但现有预测器未利用邻域。整数／连续量描述字段语义和约束，不由数组是否存成浮点型决定。</p><p class="muted">“预测”与“重建”按时间和观测条件单列，数学上可属于连续目标回归；机器学习与数值程序记入实现规则，不与领域互斥。共同规则是待落实的安排，新增模型尚未执行。</p><p class="muted">保留／补充等为组内比较前的初步建议，同类任务可以保留多个数据集。不能仅凭同为分类、回归或单步预测判定冗余。原有五问及证据可在每行展开。</p><p><a class="download" href="数据集与任务选取依据表.xlsx">下载Excel · 分类、五问、算法与建立规则</a> <a class="download" href="#rules">查看共同算法规则</a></p><nav>'''+buttons+'''</nav><input class="search" type="search" aria-label="搜索任务" placeholder="搜索数据集、任务类别或规则编号"><span class="count" aria-live="polite">显示32项</span></header>'''+''.join(blocks)+usage_html+'''<section id="rules"><h2>共同算法规则</h2><p>同规则共享选择和评价原则，各任务分别冻结字段、划分及模型配置。配置选择只用原始开发数据；同条件只运行一次，不增加重复种子或重复抽样。固定程序比较输出保持，不能当作独立真值验证。</p><div class="rules">'''+rule_html+'''</div></section><footer>本轮只调整文档，未运行实验、未修改准入登记或历史结果。8项结构诊断和3项历史训练分析仍见<a href="任务准入审查.html">原任务登记</a>。旧版保存在备查材料；本版结构与证据见<a href="数据集与任务选取依据表.json">JSON登记</a>。</footer></main><script>
    let active='全部';const search=document.querySelector('.search');function filter(){let total=0;document.querySelectorAll('.group').forEach(s=>{let n=0;s.querySelectorAll('tbody tr').forEach(r=>{let ok=(active==='全部'||s.dataset.group===active)&&r.textContent.toLowerCase().includes(search.value.trim().toLowerCase());r.hidden=!ok;if(ok)n++});s.hidden=n===0;total+=n});document.querySelector('.count').textContent='显示'+total+'项'}document.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{active=b.dataset.filter;document.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));filter()}));search.addEventListener('input',filter);
    </script></html>'''
    (OUT/(TITLE+'.html')).write_text(page,encoding='utf-8')
    checks=[]
    def check(n,ok):checks.append(dict(check=n,passed=bool(ok)));assert ok,n
    check('32项ID完整且唯一',set(r['id'] for r in records)==set(TASKS) and len(records)==32)
    with (OUT/'已通过任务.csv').open(encoding='utf-8-sig') as f:
        admitted={r['任务编号'] for r in csv.DictReader(f)}
    check('既有28项用途一一对应',admitted=={r['id'] for r in records if r['id'].startswith('D')})
    check('每个任务关联有效共同规则',all(r['algorithm_rule'] in rules for r in records))
    check('作用阶段与建立方式完整',all(r['watermark_stage'] and r['affected_input'] and r['model_establishment'] and r['usage_protocol'] for r in records))
    check('候选建立状态准确',all((r['establishment_status']=='待建立')==r['id'].startswith('N') for r in records))
    check('POD固定基底并求解系数',next(r for r in records if r['id']=='D07-T01')['usage_protocol']==USAGE['A06'][3])
    check('选取建议是主表最后一列',list(primary[0])[-1]=='选取建议')
    check('输入来源未改动',all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in sources.items()))
    check('每项仍保留五个回答',all(len(r['answers'])==5 for r in records))
    check('无空白字段',all(str(v).strip() for _,rr in tables for r in rr for v in r.values()))
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(OUT/(TITLE+'.xlsx')) as z:
        for i,((name,rr),filename) in enumerate(zip(tables,filenames),1):
            x=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            back=[[''.join(c.itertext()) for c in row.findall('s:c/s:is',ns)] for row in x.findall('s:sheetData/s:row',ns)]
            check(name+' 工作簿逐单元格一致',back==[list(rr[0])]+[list(r.values()) for r in rr])
            with (OUT/(filename+'.csv')).open(encoding='utf-8-sig') as f:check(name+' CSV一致',list(csv.DictReader(f))==rr)
    (OUT/'selection_basis_verification.json').write_text(json.dumps(dict(version='v3.2',status='passed',checks=checks,structure_counts=payload['structure_counts']),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(version='v3.2',rows=len(records),groups=payload['structure_counts'],checks=len(checks)),ensure_ascii=False))

if __name__=='__main__':build()
