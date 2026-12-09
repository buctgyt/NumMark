"""Durable 16-condition supervisor; one launch per stage, no automatic retry."""
from pathlib import Path
import subprocess,os,time,traceback
from tourism_s2_runtime_v1 import claim,dump
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_forecast_four_20261117_v1'
def main():
 claim(O/'batch_started.json',{'conditions':16,'stages':['S1','S2'],'time':time.time(),'automatic_retry':False});ps=[]
 for stage in ['s1','s2']:
  log=(O/(stage+'_supervisor.log')).open('w');p=subprocess.Popen([str(R/'.venv-rp1-k1/bin/python'),'-u',str(R/'scripts/rp1'/('run_forecast_four_'+stage+'_v1.py')),'run'],cwd=R,stdout=log,stderr=subprocess.STDOUT);ps.append((stage,p,log))
 errors=[]
 for stage,p,log in ps:
  code=p.wait();log.close();dump(O/(stage+'_exit.json'),{'exit_code':code})
  if code:errors.append({'stage':stage,'code':code})
 if errors:dump(O/'batch_errors.json',errors);raise RuntimeError('Errors retained; no retry')
 subprocess.run([str(R/'.venv-rp1-k1/bin/python'),str(R/'scripts/rp1/build_forecast_four_delivery_v1.py')],cwd=R,check=True)
if __name__=='__main__':
 try:main()
 except Exception:dump(O/'supervisor_error.json',{'traceback':traceback.format_exc()});raise
