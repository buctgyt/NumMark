"""Publish the BC supplement; retain historical master and frozen evidence."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
import csv,json,hashlib
R=Path(__file__).resolve().parents[2];P=R/'reports/rp1_bc2009_completion_v1'
summary=json.loads((P/'summary.json').read_text());by={x['数据集编号']:x for x in summary}
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def save(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
oldpath=R/'reports/rp1_nonqim_joint_v1/results_master.csv';old=read(oldpath);new=[];diff=[]
for row in old:
 r=dict(row);did=r['dataset']
 if r['method']=='BC2009-int64-adapted' and did in by:
  s=by[did];paths=[R/s['记录目录']/f'r{k}/record.json' for k in range(3)];rr=[json.loads(p.read_text()) for p in paths]
  r.update(row_type='专项核验实测（编码退化）',origin='BC2009七数据集补核验；沿用原冻结输入与密钥',
   parameter_summary='固定signed-int64最高位特征；训练期精度；原validation三组密钥',parameters_json=json.dumps({'encoding':'signed-int64 MSB','quantum':rr[0]['quantum'],'phase':'validation'},ensure_ascii=False),
   input_shape=json.dumps(rr[0]['numeric_shape']),input_sha256=rr[0]['data_hash'],repeat_count='3',
   clean_status='原数据均接受；实测编码退化，不计有效兼容',detection_status='原生精确特征核验；不同内容与单值修改均误接受',
   positive_accept_count=str(s['原数据接受次数']),detection_evaluated_repeats='3',wrong_key_false_count=str(s['错误密钥误接受次数']),wrong_key_trials='27',
   total_modified_percent_input='0',statistics_status='逐值核对输入未修改；未另行计算模型指标',
   paper_status='可报告当前编码的核验失败；不可据原数据接受推荐',supported_statement='该冻结输入下特征全0；不同内容及单值修改仍被接受。',
   limitations='不同内容误接受3/3；单值修改误接受3/3；仅为当前int64适配及选定输入，不能推断原论文所有编码失败。',
   gap_codes='',sources=';'.join(str(p.relative_to(R)) for p in paths),
   audit_notes='2026-11-11补齐原跳过的注册及核验；使用冻结映射和同一训练精度；保留历史主表。未补分强度攻击或重复模型评分。',
   diagnostic_count=str(sum(len(x['outcomes']) for x in rr)),special_conditions='原始数据不变；合成变号对照仅核查实现，不作为实际攻击性能')
  for k in row:
   if row[k]!=r[k]:diff.append({'config_id':r['config_id'],'field':k,'before':row[k],'after':r[k]})
 new.append(r)
assert len(new)==len(old)==1340
assert sum(a!=b for a,b in zip(old,new))==7
save(P/'results_master.csv',new);save(P/'总表字段更新.csv',diff)
# Publish a current compatibility table, with original per-dataset history retained.
base=R/'reports/rp1_stage_presentation_v1/tables'
status=read(base/'当前方法数据集核验状态.csv')
for r in status:
 if r['方法']=='BC2009-int64-adapted' and r['数据集编号'] in by:
  r['无攻击核验状态']='已观察编码退化';r['检查定义']='补测原数据、不同内容、单值修改、错误密钥、证书篡改及变号诊断；原数据接受不足以记为兼容'
  r['限制']='特征全0；不同内容误接受3/3；单值修改误接受3/3；沿用原int64适配'
  r['来源']=by[r['数据集编号']]['记录目录']
save(P/'当前方法数据集核验状态.csv',status)
counts=read(base/'当前方法核验计数.csv')
for r in counts:
 if r['方法']=='BC2009-int64-adapted':r['已观察编码退化']='8';r['缺少核验记录']='0'
save(P/'当前方法核验计数.csv',counts)
# Surgical PPT amendment: 4 slides and table styling remain intact.
src=R/'ppt/已取得的阶段性成果/已取得的阶段性成果_收集表修订.pptx'
out=src.with_name('已取得的阶段性成果_收集表修订_BC核验完成.pptx')
ns={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main'}
updates={}
with ZipFile(src) as z:
 for i in [3,4]:
  path=f'ppt/slides/slide{i}.xml';root=E.fromstring(z.read(path))
  for t in root.findall('.//a:t',ns):
   if t.text=='1（另7项待核验）':t.text='8'
   elif t.text=='至少一组已测配置通过无攻击核验记为兼容；结论限于当前输入与已测配置。':t.text='兼容：至少一组已测配置通过无攻击核验，且未确认编码退化；结论限于当前输入与配置。'
  updates[path]=E.tostring(root,xml_declaration=True,encoding='UTF-8',standalone=True)
 with ZipFile(out,'w',ZIP_DEFLATED) as dest:
  for x in z.infolist():dest.writestr(x,updates.get(x.filename,z.read(x.filename)))
# Add completion notice to existing maintained docs, without rewriting historical reports.
notice='**2026-11-11 BC2009补核验完成：** 原7个待核验数据集均已实测确认编码退化：原数据接受率100%，不同内容及单值修改后的误接受率也均为100%。RNA-Seq错误密钥误接受27/27，其余六项为0/27。\n\n当前[完整结果总表](../reports/rp1_bc2009_completion_v1/results_master.csv)仍为1340行，仅更新这7行；[逐数据集核验结果](../reports/rp1_bc2009_completion_v1/七数据集核验结果.csv)及[补测说明](../reports/rp1_bc2009_completion_v1/核验说明.html)保留输入、计数及实现边界。PPT现按14项兼容、8项已确认编码退化、0项待核验展示；14项沿用既有统计，不代表本次重新验证其内容认证能力。\n\n'
for name in ['README.md','RP1_Stage_Results_Report.md','RP1_Protection_Utility_Results_Master.md','RP1_Required_Experiments.md']:
 p=R/'docs'/name;s=p.read_text()
 if '**2026-11-11 BC2009补核验完成：**' not in s:
  pos=s.find('\n\n');s=s[:pos+2]+notice+s[pos+2:]
 s=s.replace('../reports/rp1_nonqim_joint_v1/results_master.csv','../reports/rp1_bc2009_completion_v1/results_master.csv')
 p.write_text(s)
info=dict(master_rows=1340,updated_rows=7,unmodified_rows=1333,original_master_sha256=hashlib.sha256(oldpath.read_bytes()).hexdigest(),new_master_sha256=hashlib.sha256((P/'results_master.csv').read_bytes()).hexdigest(),updated_ppt=str(out.relative_to(R)))
(P/'publication_verification.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
print(info)
