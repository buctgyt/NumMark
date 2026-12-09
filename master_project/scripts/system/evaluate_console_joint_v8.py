"""Authorized fixed Bike follow-up; never retrain or rerun an existing condition."""
import ast,csv,io,json,sqlite3,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from watermark.system.console_api.storage import Store,sha,canonical,now
from watermark.system.console_api.schemas import PlanSpec,ExecutionSpec
from watermark.system.console_api.planning import make_plan
from watermark.system.console_api.execution import prepare_execution,execute,sources,results_for_plan
from watermark.system.console_api import utility,robustness
from watermark.system.console_api.utility_storage import UtilityStore
from watermark.system.console_api.utility_schemas import UtilityTaskSpec,UtilityRunSpec
from watermark.system.console_api.robustness_storage import RobustnessStore
from watermark.system.console_api.robustness_schemas import RobustnessPlanSpec,RobustnessRunSpec

OUT=ROOT/'reports/system_maintenance/console_joint_v8';DEST=ROOT/'results/system_console_joint_v8'
CONFIG=ROOT/'configs/system/console_joint_v8_bike_plan.json';SOURCE=ROOT/'results/system_console_joint_v5/console.sqlite3'

def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def freeze(p,x):
    if p.exists():assert json.loads(p.read_text())==x, 'Frozen content changed: '+str(p)
    else:write(p,x)
def snapshot(c):
    return {t:{str(row[0]):sha(canonical(list(row)).encode()) for row in c.execute('SELECT id,payload FROM '+t)} for t in ['executions','utility_runs','robustness_runs','plans','robustness_plans']}
def record_artifact_hashes(c):
    return {t:{canonical(list(row[:2])):sha(row[2]) for row in c.execute('SELECT '+keys+',data FROM '+t)} for t,keys in [('execution_artifacts','execution_id,name'),('utility_artifacts','run_id,name'),('robustness_artifacts','run_id,name')]}
def main():
    OUT.mkdir(parents=True,exist_ok=True);DEST.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(CONFIG.read_text());old=json.loads((ROOT/'reports/system_maintenance/console_joint_v5/bike_results.json').read_text())
    source=sqlite3.connect(f'file:{SOURCE}?mode=ro',uri=True);before=snapshot(source);before_artifacts=record_artifact_hashes(source)
    if not (DEST/'console.sqlite3').exists():
        dest=sqlite3.connect(DEST/'console.sqlite3');source.backup(dest);dest.close()
    store=Store(DEST);us=UtilityStore(store);rs=RobustnessStore(store)
    dataset=store.dataset(cfg['dataset']['id']);raw=store.raw_dataset(dataset['id']);assert sha(raw)==cfg['dataset']['sha256']
    task=us.run(cfg['task']['id']);assert sha(us.artifact(task['id'],'model.json'))==cfg['task']['model_sha256']
    original_source=ROOT/cfg['source']['path'];assert sha(original_source.read_bytes())==cfg['source']['sha256']
    allrows=list(csv.reader(io.StringIO(original_source.read_text(),newline='')));s=io.StringIO(newline='');w=csv.writer(s,lineterminator='\n');w.writerow(allrows[0]);w.writerows(allrows[4097:]);donor_raw=s.getvalue().encode()
    assert sha(donor_raw)==cfg['attacks']['donor']['expected_sha256'];donor,_=store.register(donor_raw,'bike_update_donor_v8.csv')
    private=store.execution_private(cfg['existing_execution_bindings'][0]['execution_id'])
    assert sha(private['message'].encode())==cfg['requirements']['message_sha256'] and sha(private['key'].encode())==cfg['requirements']['key_sha256']
    freeze(OUT/'preregistration.json',dict(created_scope='冻结后只读；首次创建早于本批新嵌入',authorization='用户明确要求完成上一轮联合实验、选择过程对照及中英文稿同步',planned_config_sha256=sha(CONFIG.read_bytes()),
        sources=sources(),utility_sources=utility.sources(),robustness_sources=robustness.sources(),runner_sha256=sha(Path(__file__).read_bytes()),dataset=dataset,task_id=task['id'],model_sha256=cfg['task']['model_sha256'],donor=donor,
        message_sha256=cfg['requirements']['message_sha256'],key_sha256=cfg['requirements']['key_sha256'],alpha=cfg['solver_change']['alpha'],configurations=cfg['configurations'],
        serialization='精确可行域仅允许16×机器精度量级的浮点边界写出修正，逐值留档；更大越界直接失败，不拟合新阈值',new_embeddings_max=4,new_attack_conditions_max=24,new_training=0))
    ledger_path=OUT/'ledger.json';ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    plans={}
    for role in ['main_comparison','solver_diagnostic_only']:
        if role not in ledger:
            base=json.loads(json.dumps(old['plan']['spec']));base['name']='Bike v8 '+role
            for f in base['fields']:
                if f['name']=='temp':f.update(value_min=0,value_max=1)
            base['methods']=([dict(method=m,parameters=[.005,.02,.05,.1]) for m in ['QIM','Shehab']]+[dict(method='LSB',parameters=[1])] if role=='main_comparison' else [dict(method='Shehab',parameters=[.005,.02,.05])])
            base['protection']['attacks']=[dict(attack=a,intensity_percent=l,ber_max=b) for a in ['zero','update','delete'] for l,b in [(10,.1),(50,.3)]]
            p=store.save_plan(make_plan(dataset,PlanSpec.model_validate(base)));ledger[role]=p['id'];write(ledger_path,ledger)
        plans[role]=store.plan(ledger[role]);linked,reused=utility.prepare_task(store,us,UtilityTaskSpec(plan_id=plans[role]['id'],model='extra_trees',train_fraction=.7));assert reused and linked['id']==task['id']
    rows=[];new_ids=[];start=time.perf_counter()
    for conf in cfg['configurations']:
        p=plans[conf['role']];candidate=next(c for c in p['candidates'] if c['method']==conf['method'] and c['parameters']['strength']==conf['strength'])
        assert candidate['status']=='pending_trial'
        if conf['embed_action']=='reuse_equal_feasible_box':
            rec=store.execution(conf['source_execution_id']);_,physical,indices=utility.parse_csv(raw);j=allrows[0].index('temp')
            from decimal import Decimal
            assert all(0<=Decimal(physical[i][j])-Decimal(str(conf['strength'])) and Decimal(physical[i][j])+Decimal(str(conf['strength']))<=1 for i in indices)
            rec,reused=store.reserve_execution(rec['condition_sha256'],rec,private,p['id'],candidate['id']);assert reused
        else:
            spec=dict(plan_id=p['id'],candidate_id=candidate['id'],**private)
            if conf['method']=='Shehab' and conf['role']=='main_comparison':spec.update(shehab_profile='training_sd',scale_task_id=task['id'])
            rec,reused=prepare_execution(store,ExecutionSpec(**spec))
            if conf['embed_action']=='reuse':assert reused and rec['id']==conf['source_execution_id']
            if not reused:
                if rec['protocol']=='shehab-csv-bounded-v2' and conf['role']=='main_comparison':assert rec['parameters']['solver_settings']['alpha_f']==cfg['solver_change']['alpha']
                execute(store,rec['id'])
            rec=store.execution(rec['id'])
        print('CONFIG',conf['id'],rec['status'],rec['metrics']['recovery']['ber'] if rec.get('metrics') else rec.get('error'),flush=True)
        row=dict(configuration=conf,record=rec,reused_from_v5=bool(conf['source_execution_id']),assessment=None,utility=None,attacks=[])
        if rec['status']=='completed':
            row['assessment']=next(x['assessment'] for x in results_for_plan(store,p['id']) if x['record']['id']==rec['id'])
            entries=utility.prepare_runs(store,us,p['id'],task['id'],UtilityRunSpec(execution_ids=[rec['id']]))
            for entry in entries:
                if not entry['reused']:utility.evaluate(store,us,entry['record']['id'])
                row['utility']=us.run(entry['record']['id'])
        rows.append(row);write(OUT/'progress.json',dict(rows=rows))
    main_plan=plans['main_comparison'];requirements=main_plan['spec']['protection']['attacks']
    ap,_=robustness.prepare_plan(store,rs,RobustnessPlanSpec(plan_id=main_plan['id'],requirements=requirements,donor_dataset_id=donor['id']))
    for row in rows:
        if row['configuration']['role']!='main_comparison':continue
        rec=row['record'];eligible=bool(row['assessment'] and row['assessment']['basic_checks_passed'])
        for req in requirements:
            if not eligible:
                row['attacks'].append(dict(**req,status='not_entered',ber=None,reason='未通过无攻击恢复或字段约束；按登记规则不进入新增攻击',record=None));continue
            problem,reason=robustness.issue(ap,rec,req)
            if problem:row['attacks'].append(dict(**req,status=problem,ber=None,reason=reason,record=None));continue
            cond=robustness.condition(ap,rec,req);run=robustness.existing_run(rs,cond)
            if run is None:
                run,reused=rs.reserve(cond)
                if not reused:robustness.execute_attack(store,rs,run['id'])
            cell=robustness.assess_cell(rs,ap,rec,req);row['attacks'].append(cell)
            print('ATTACK',row['configuration']['id'],req['attack'],req['intensity_percent'],cell['status'],cell.get('ber'),flush=True)
        write(OUT/'progress.json',dict(rows=rows))
    scopes={}
    for name,ats in [('zero',['zero']),('update',['update']),('delete',['delete']),('zero_update',['zero','update']),('all',['zero','update','delete'])]:
        a,_=robustness.prepare_plan(store,rs,RobustnessPlanSpec(plan_id=main_plan['id'],requirements=[r for r in requirements if r['attack'] in ats],donor_dataset_id=donor['id']))
        scopes[name]=dict(attack_plan=a,joint=utility.joint(store,us,rs,main_plan['id'],task['id'],a['id']))
    with store.connect() as c:after=snapshot(c);after_artifacts=record_artifact_hashes(c)
    assert snapshot(source)==before and record_artifact_hashes(source)==before_artifacts
    for t,oldrecords in before.items():assert all(after[t].get(k)==v for k,v in oldrecords.items())
    for t,oldrecords in before_artifacts.items():assert all(after_artifacts[t].get(k)==v for k,v in oldrecords.items())
    counts={t:len(after[t])-len(before[t]) for t in after};assert counts['executions']==4 and counts['robustness_runs']<=24 and counts['utility_runs']==4
    result=dict(status='completed',created_at=now(),protocol_sha256=sha((OUT/'preregistration.json').read_bytes()),dataset=dataset,task=task,plans=plans,rows=rows,scopes=scopes,
                new_counts=counts,new_training=0,old_records_and_artifacts_unchanged=True,elapsed_seconds=time.perf_counter()-start,
                stop_rule='没有通过的Shehab配置则停止扩展；不追加参数、密钥、消息或随机种子')
    freeze(OUT/'joint_results.json',result)
    write(OUT/'preservation.json',dict(source_records=before,source_artifacts=before_artifacts,unchanged=True,new_counts=counts))
    print('DONE',counts,flush=True)

if __name__=='__main__':main()
