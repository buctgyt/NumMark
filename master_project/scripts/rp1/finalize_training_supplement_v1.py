"""Wait for the authorized training batch, then verify/report; no experiment retry."""
from pathlib import Path
import time,subprocess,json,sys,traceback,hashlib
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_training_supplement_20261116_v1'
def state(value):
 p=O/'finalizer_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def main():
 start=time.time();state({'status':'waiting_for_training','started_unix':start})
 while not (O/'run_summary.json').exists():
  if (O/'batch_errors.json').exists():raise RuntimeError('Training batch reported errors; preserve results and stop')
  if time.time()-start>172000:raise TimeoutError('No completed batch within finalizer deadline')
  time.sleep(15)
 state({'status':'verifying_saved_results'})
 subprocess.run([str(R/'.venv-rp1-k1/bin/python'),str(R/'scripts/rp1/build_training_supplement_delivery_v1.py')],cwd=R,check=True)
 p=O/'执行与后续安排.md';text=p.read_text();summary=json.loads((O/'run_summary.json').read_text())
 passed=sum(s['utility_completed'] for s in summary['datasets'].values())
 text=text.replace('真实实验已在持久后台启动。完成情况以同目录的`run_summary.json`和核验报告为准。',f'本轮已完成：6个条件完成保护检查，{passed}个完成用途评价，新增训练{summary["new_fits"]}次（含转换对照）。保存预测核算通过；详见同目录结果HTML和Excel。')
 p.write_text(text)
 # Refresh only the document hash after updating its completion sentence.
 m=O/'delivery_manifest.json';d=json.loads(m.read_text());d['files'][str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest();m.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
 state({'status':'completed','conditions':6,'utility_completed':passed,'new_fits':summary['new_fits'],'report':'reports/rp1_training_supplement_20261116_v1/预测训练用途补充结果.html','finished_unix':time.time()})
if __name__=='__main__':
 try:main()
 except Exception:
  state({'status':'error','traceback':traceback.format_exc(),'automatic_retry':False});raise
