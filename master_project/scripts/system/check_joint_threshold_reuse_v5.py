"""Post-hoc requirement change demonstration: reuse, never run experiments."""
import copy,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from watermark.system.console_api.storage import Store
from watermark.system.console_api.schemas import PlanSpec,ExecutionSpec
from watermark.system.console_api.planning import make_plan
from watermark.system.console_api.execution import prepare_execution
from watermark.system.console_api.robustness_storage import RobustnessStore
from watermark.system.console_api.robustness_schemas import RobustnessPlanSpec
from watermark.system.console_api.utility_storage import UtilityStore
from watermark.system.console_api.utility_schemas import UtilityTaskSpec,UtilityRunSpec
from watermark.system.console_api import utility,robustness
OUT=ROOT/'reports/system_maintenance/console_joint_v5/full_energy';s=Store(ROOT/'results/system_console_joint_v5');us=UtilityStore(s);rs=RobustnessStore(s)
full=json.loads((OUT/'energy_full_results.json').read_text());p=full['plan'];spec=copy.deepcopy(p['spec']);spec['parent_plan_id']=p['id'];spec['name']='Energy 用途阈值变化示例（事后判定，无新实验）';spec['utility']['task_loss_max']=.5
with s.connect() as db:before=[db.execute('SELECT count(*) FROM '+t).fetchone()[0] for t in ['executions','robustness_runs','utility_runs']]
old=next((x for x in s.plans(p['dataset']['id']) if x['name']==spec['name']),None)
q=s.plan(old['id']) if old else s.save_plan(make_plan(s.dataset(p['dataset']['id']),PlanSpec.model_validate(spec)))
ids=[]
for row in full['all_conditions']['rows']:
 if not row['execution_id']:continue
 r=s.execution(row['execution_id'])
 if r['status']!='completed':continue
 private=s.execution_private(r['id']);e,reused=prepare_execution(s,ExecutionSpec(plan_id=q['id'],candidate_id=row['candidate']['id'],message=private['message'],key=private['key']))
 assert reused and e['id']==r['id'];ids.append(e['id'])
t,reused=utility.prepare_task(s,us,UtilityTaskSpec(plan_id=q['id'],model='ridge'));assert reused
assert all(v['reused'] for v in utility.prepare_runs(s,us,q['id'],t['id'],UtilityRunSpec(execution_ids=ids)))
a,_=robustness.prepare_plan(s,rs,RobustnessPlanSpec(plan_id=q['id'],requirements=[v for v in spec['protection']['attacks'] if v['attack']=='delete']))
result=utility.joint(s,us,rs,q['id'],t['id'],a['id'])
with s.connect() as db:after=[db.execute('SELECT count(*) FROM '+table).fetchone()[0] for table in ['executions','robustness_runs','utility_runs']]
assert before==after
kept=[r for r in result['rows'] if r['status']=='met'];assert len(kept)==1 and kept[0]['candidate']['method']=='Shehab' and kept[0]['candidate']['parameters']['strength']==.5
(OUT/'threshold_change.json').write_text(json.dumps(dict(purpose='post-hoc requirement change demonstration, not a new experiment or prespecified confirmatory threshold',before_counts=before,after_counts=after,new_measurements=0,result=result),ensure_ascii=False,indent=2)+'\n')
print('Threshold change verified with zero new measurements:',before)
