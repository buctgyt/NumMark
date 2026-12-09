"""Finish saved-result verification and document publication; no experiment entry."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import subprocess,sys
from k4_mhw_domain_v1 import *
assert load(OUT/'run_summary.json')['status']=='completed'
assert load(OUT/'run_summary.json')['protection_completed']==96
revision=load(OUT/'verification_io_revision.json')
assert sha(ROOT/revision['executed_verifier'])==revision['executed_sha256']
for name in ['verify_k4_mhw_domain_v1_io.py','build_k4_mhw_domain_v1.py','sync_k4_mhw_domain_v1.py','build_research_three_tables_v5.py']:
 subprocess.run([sys.executable,str(ROOT/'scripts/rp1'/name)],cwd=ROOT,check=True)
dump(OUT/'pipeline_completed.json',{'status':'completed','at':now(),'tables_synchronized':True,'verification_io_revision':'verification_io_revision.json','new_experiments_during_finalization':0})
