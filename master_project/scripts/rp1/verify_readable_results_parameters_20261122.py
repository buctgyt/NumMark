"""Independent read-only check of source linkage and exported review tables."""
from pathlib import Path
from collections import Counter
from html.parser import HTMLParser
from urllib.parse import unquote
import json, csv, hashlib, math
from openpyxl import load_workbook

R=Path(__file__).resolve().parents[2]
O=R/'reports/rp1_results_parameters_20261122_v1'
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
d=read(O/'汇总数据.json');src=read(R/'reports/rp1_three_tables_20261119_v25/三表内容与汇总.json')['sheets']
checks=[]
def check(label,ok):
    checks.append((label,bool(ok)))
    if not ok:raise AssertionError(label)
def close(a,b):
    if a in (None,'') and b in (None,''):return True
    if a is None or b is None:return a is b
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14)
    return a==b
def method(x):return {'QIM（分组版）':'QIM','Farfoura-rowwise':'Farfoura'}.get(x,x)
stages={'模型输入用途':'S1','训练用途':'S2'}
u=d['修改型用途评分'];p=d['修改型保护条件']
uk=lambda x:(x['数据集'],x['用途阶段'],x['区域'],x['算法'],x['强度α'],x['模型或程序'])
ui={uk(x):x for x in u}
pi={(x['数据集'],x['用途阶段'],x['区域'],x['算法'],x['强度α']):x for x in p}
for x in u:
    key=uk(x)
    check('用途评分对应通过的保护条件 '+str(key),pi[key[:5]]['保护检查结果']=='通过')
    check('结果来源存在 '+str(key),(R/x['结果来源']).exists())

expected_class=[x for x in src['588项分类判定'] if x['实现版本']!='Farfoura-PEE-k1-v7']
check('当前分类评分数',len(expected_class)==len([x for x in u if x['数据集'] in ['Dry Bean','HTRU2']]))
for x in expected_class:
    key=(x['数据集'],stages[x['用途场景']],'',method(x['算法']),x['强度α'],x['模型'])
    y=ui[key]
    for k,v in [('性能变化',x['宏F1下降（百分点）']),('输出变化',x['U08类别改变率（%）']),('改变数量',x['分类标签改变数'])]:
        check('分类指标 '+str(key)+k,close(y[k],v))
for x in src['Tourism ETS主实验30项']:
    key=('Tourism',x['阶段'],'',x['方法'],x['α'],'ETS');y=ui[key]
    check('ETS性能 '+str(key),close(y['性能变化'],x['RMSE相对增加（%）']))
    check('ETS输出 '+str(key),close(y['输出变化'],x['预测输出RMSE']))
for name,ds,st,model,metric,out in [
    ('重建全部36条件','周海温','S1','POD重建','RMSE相对增加（%）','输出变化RMSE（℃）'),
    ('热浪完整用途判定','日海温','S3','MHW识别',None,'改变率（%）'),
    ('历史DeepAR144条件','Electricity',None,'DeepAR','RMSE相对增加（%）',None)]:
    for x in src[name]:
        if name=='历史DeepAR144条件' and x['数据集']!='electricity':continue
        key=(ds,st or x['用途'],x.get('区域',''),x['算法'],x['α'],model)
        if x['用途状态']!='完成':check('失败条件无用途评分 '+str(key),key not in ui);continue
        y=ui[key]
        if metric:check('连续任务性能 '+str(key),close(y['性能变化'],x[metric]))
        if out:check('连续任务输出 '+str(key),close(y['输出变化'],x[out]))

check('总览保护条件数',sum(x['保护条件数'] for x in d['任务结果总览'])==528)
check('总览评分数',sum(x['用途评分数'] for x in d['任务结果总览'])==len(u)==791)
check('零水印数据覆盖',Counter(x['数据集'] for x in d['零水印注册'])==Counter({'Dry Bean':6,'HTRU2':6,'Electricity':2,'Tourism':2,'周海温':1,'日海温':4}))
check('26种算法参数均覆盖',set(x['算法或项目'] for x in d['逐算法参数依据'])==set(x['算法'] for x in p)|set(x['算法'] for x in d['零水印注册']))

wb=load_workbook(O/'总体结果与参数依据.xlsx',read_only=True,data_only=True)
for title,rows in d.items():
    ws=wb[title];values=list(ws.values);hs=values[0]
    check('Excel行数 '+title,len(values)-1==len(rows))
    for i,(actual,expected) in enumerate(zip(values[1:],rows)):
        for k,v in zip(hs,actual):check('Excel '+title+str(i)+k,close(v,expected.get(k)))
wb.close()

class Links(HTMLParser):
    def __init__(self):super().__init__();self.hrefs=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':self.hrefs.extend(v for k,v in attrs if k=='href')
for file in O.glob('*.html'):
    parser=Links();parser.feed(file.read_text())
    for href in parser.hrefs:
        if href.startswith(('http','#')):continue
        check('HTML链接 '+href,(file.parent/unquote(href)).exists())
for path,h in read(O/'source_manifest.json')['sources'].items():
    check('来源未改写 '+path,hashlib.sha256((R/path).read_bytes()).hexdigest()==h)
result={'status':'PASS','checks':len(checks),'scope':'独立核对源表指标、保护条件关联、Excel数值、HTML链接和来源哈希；未运行实验。','alpha_0_01_utility_scores':sum(x['强度α']==.01 for x in u),'new_experiments':0}
(O/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
