from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse
from fastapi import FastAPI, Request, BackgroundTasks
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .catalog import ROOT, catalog
from .planning import make_plan
from .schemas import PlanSpec, ExecutionSpec
from .execution import prepare_execution, execute, results_for_plan
from .storage import MAX_BYTES, InputError, Store
from .robustness_storage import RobustnessStore
from .robustness_schemas import RobustnessPlanSpec, RobustnessRunSpec
from . import robustness, utility
from .utility_storage import UtilityStore
from .utility_schemas import UtilityTaskSpec, UtilityRunSpec

PREFIX='/api/console/v1'


def create_app(storage:Path|None=None, *, frontend:Path|None=None, port:int=5188):
    store=Store(storage or ROOT/'results/system_console_v1')
    store.recover_interrupted()
    attack_store=RobustnessStore(store)
    attack_store.recover_interrupted()
    utility_store=UtilityStore(store)
    utility_store.recover_interrupted()
    app=FastAPI(title='DataMark 水印配置与执行',version='0.5.0',docs_url=PREFIX+'/docs',openapi_url=PREFIX+'/openapi.json')
    app.state.store=store
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])

    @app.middleware('http')
    async def local_writes(request:Request,call_next):
        if request.method not in ('GET','HEAD','OPTIONS'):
            if request.headers.get('x-datamark-client')!='console-v1':
                return JSONResponse({'detail':'请求缺少本地控制台标识'},403)
            origin=request.headers.get('origin')
            if origin:
                parsed=urlparse(origin)
                try: allowed=parsed.scheme=='http' and parsed.hostname in ('127.0.0.1','localhost') and parsed.port in (port,5178)
                except ValueError:allowed=False
                if not allowed:return JSONResponse({'detail':'不接受其他站点发起的写入请求'},403)
            size=request.headers.get('content-length')
            if size:
                try:too_large=int(size)>MAX_BYTES+65536 or int(size)<0
                except ValueError:return JSONResponse({'detail':'请求长度无效'},400)
                if too_large:return JSONResponse({'detail':'请求超过大小限制'},413)
        response=await call_next(request)
        if request.url.path.startswith(PREFIX):response.headers['Cache-Control']='no-store'
        response.headers['X-Content-Type-Options']='nosniff'
        return response

    @app.exception_handler(InputError)
    async def input_error(request,exc):return JSONResponse({'detail':exc.message},exc.status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request,exc):
        return JSONResponse({'detail':'请求字段或数值格式不合法','errors':[{'field':'.'.join(map(str,e['loc'])),'message':e['msg']} for e in exc.errors()]},422)

    @app.get(PREFIX+'/health')
    def health():return {'status':'ready','version':'0.5.0','utility_enabled':True,'execution_enabled':True,'robustness_enabled':True,'execution_scope':'clean_recovery_per_column_distortion_and_record_attacks','storage':'sqlite','upload_max_bytes':MAX_BYTES}

    @app.get(PREFIX+'/catalog')
    def methods():return catalog()

    @app.get(PREFIX+'/datasets')
    def datasets():return {'datasets':store.datasets()}

    @app.post(PREFIX+'/datasets')
    async def register(request:Request,filename:str):
        if request.headers.get('content-type','').split(';')[0] not in ('text/csv','application/octet-stream'):
            raise InputError('请提交 CSV 原始字节',415)
        raw=bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw)>MAX_BYTES:raise InputError('CSV 超过 5 MiB',413)
        dataset,reused=store.register(bytes(raw),filename)
        return {'dataset':dataset,'reused':reused}

    @app.get(PREFIX+'/datasets/{dataset_id}')
    def dataset(dataset_id:str):return store.dataset(dataset_id)

    @app.get(PREFIX+'/datasets/{dataset_id}/plans')
    def list_plans(dataset_id:str):return {'plans':store.plans(dataset_id)}

    @app.post(PREFIX+'/plans',status_code=201)
    def plan(spec:PlanSpec):return store.save_plan(make_plan(store.dataset(spec.dataset_id),spec))

    @app.get(PREFIX+'/plans/{plan_id}')
    def get_plan(plan_id:str):return store.plan(plan_id)

    @app.get(PREFIX+'/plans/{plan_id}/export')
    def export(plan_id:str):
        value=store.plan(plan_id)
        return Response(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',media_type='application/json',headers={'Content-Disposition':f'attachment; filename="DataMark_plan_{value["id"]}.json"'})

    @app.post(PREFIX+'/executions',status_code=202)
    def start_execution(spec:ExecutionSpec,background_tasks:BackgroundTasks):
        record,reused=prepare_execution(store,spec)
        if not reused:background_tasks.add_task(execute,store,record['id'])
        return {'record':record,'reused':reused}

    @app.get(PREFIX+'/plans/{plan_id}/executions')
    def executions(plan_id:str):return {'executions':results_for_plan(store,plan_id)}

    @app.get(PREFIX+'/plans/{plan_id}/executions/{execution_id}/assessment')
    def execution_assessment(plan_id:str,execution_id:str):
        link=next((x for x in results_for_plan(store,plan_id) if x['record']['id']==execution_id),None)
        if not link:raise InputError('该执行记录未关联到当前方案',404)
        if not link['assessment']:raise InputError('当前执行尚无完整测量',409)
        return Response(json.dumps(link['assessment'],ensure_ascii=False,indent=2)+'\n',media_type='application/json',
            headers={'Content-Disposition':f'attachment; filename="DataMark_assessment_{link["record"]["id"]}.json"'})

    @app.get(PREFIX+'/executions/{execution_id}')
    def execution(execution_id:str):return store.execution(execution_id)

    @app.get(PREFIX+'/executions/{execution_id}/export')
    def export_execution(execution_id:str):
        record=store.execution(execution_id)
        return Response(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n',media_type='application/json',
            headers={'Content-Disposition':f'attachment; filename="DataMark_execution_{record["id"]}.json"'})

    @app.get(PREFIX+'/executions/{execution_id}/artifacts/{name}')
    def download(execution_id:str,name:str):
        if name not in ('watermarked.csv','extraction_context.json','extracted_bits.json'):
            raise InputError('执行文件不存在',404)
        data=store.artifact(execution_id,name)
        # Resolve the stored id, not request text, for download headers.
        identity=store.execution(execution_id)['id']
        return Response(data,media_type='text/csv; charset=utf-8' if name.endswith('.csv') else 'application/json',
            headers={'Content-Disposition':f'attachment; filename="{identity}_{name}"'})

    @app.post(PREFIX+'/robustness-plans',status_code=201)
    def create_attack_plan(spec:RobustnessPlanSpec):
        record,reused=robustness.prepare_plan(store,attack_store,spec)
        return {'plan':record,'reused':reused}

    @app.get(PREFIX+'/plans/{plan_id}/robustness-plans')
    def attack_plans(plan_id:str):return {'plans':attack_store.plans(plan_id)}

    @app.get(PREFIX+'/robustness-plans/{identity}')
    def attack_assessment(identity:str):return robustness.assessment(store,attack_store,identity)

    @app.get(PREFIX+'/robustness-plans/{identity}/export')
    def export_attack_assessment(identity:str):
        result=robustness.assessment(store,attack_store,identity)
        return Response(json.dumps(result,ensure_ascii=False,indent=2)+'\n',media_type='application/json',
            headers={'Content-Disposition':f'attachment; filename="DataMark_protection_{result["attack_plan"]["id"]}.json"'})

    @app.post(PREFIX+'/robustness-plans/{identity}/run',status_code=202)
    def run_attacks(identity:str,spec:RobustnessRunSpec,background_tasks:BackgroundTasks):
        submitted,skipped=robustness.prepare_runs(store,attack_store,identity,spec)
        for item in submitted:
            if not item['reused']:background_tasks.add_task(robustness.execute_attack,store,attack_store,item['record']['id'])
        return {'submitted':submitted,'skipped':skipped,'new_embeddings':0}

    @app.get(PREFIX+'/robustness-runs/{identity}')
    def get_attack_run(identity:str):return attack_store.run(identity)

    @app.get(PREFIX+'/robustness-runs/{identity}/artifacts/{name}')
    def attack_artifact(identity:str,name:str):
        if name not in ('attacked.csv','attack_selection.json','extracted_bits.json'):
            raise InputError('攻击文件不存在',404)
        record=attack_store.run(identity);data=attack_store.artifact(identity,name)
        return Response(data,media_type='text/csv; charset=utf-8' if name.endswith('.csv') else 'application/json',
            headers={'Content-Disposition':f'attachment; filename="{record["id"]}_{name}"'})

    @app.post(PREFIX+'/utility-tasks',status_code=202)
    def task(spec:UtilityTaskSpec,background_tasks:BackgroundTasks):
        record,reused=utility.prepare_task(store,utility_store,spec)
        if not reused:background_tasks.add_task(utility.train,store,utility_store,record['id'])
        return {'record':record,'reused':reused}

    @app.get(PREFIX+'/plans/{plan_id}/utility-records')
    def utility_records(plan_id:str):return {'records':utility_store.records(plan_id)}

    @app.post(PREFIX+'/plans/{plan_id}/utility-tasks/{task_id}/run',status_code=202)
    def run_utility(plan_id:str,task_id:str,spec:UtilityRunSpec,background_tasks:BackgroundTasks):
        submitted=utility.prepare_runs(store,utility_store,plan_id,task_id,spec)
        for item in submitted:
            if not item['reused']:background_tasks.add_task(utility.evaluate,store,utility_store,item['record']['id'])
        return {'submitted':submitted,'new_embeddings':0}

    @app.get(PREFIX+'/plans/{plan_id}/joint-assessment')
    def joint_assessment(plan_id:str,task_id:str,attack_plan_id:str|None=None):
        return utility.joint(store,utility_store,attack_store,plan_id,task_id,attack_plan_id)

    @app.get(PREFIX+'/plans/{plan_id}/joint-assessment/export')
    def export_joint(plan_id:str,task_id:str,attack_plan_id:str|None=None):
        value=utility.joint(store,utility_store,attack_store,plan_id,task_id,attack_plan_id)
        return Response(json.dumps(value,ensure_ascii=False,indent=2)+'\n',media_type='application/json',
            headers={'Content-Disposition':f'attachment; filename="DataMark_joint_{value["plan_id"]}.json"'})

    @app.get(PREFIX+'/utility-records/{identity}/artifacts/{name}')
    def utility_artifact(identity:str,name:str):
        if name not in ('model.json','predictions.csv'):raise InputError('用途文件不存在',404)
        r=utility_store.run(identity);data=utility_store.artifact(identity,name)
        return Response(data,media_type='text/csv; charset=utf-8' if name.endswith('.csv') else 'application/json',
            headers={'Content-Disposition':f'attachment; filename="{r["id"]}_{name}"'})

    @app.api_route(PREFIX+'/{unmatched:path}',methods=['GET','POST','PUT','PATCH','DELETE'])
    def unknown(unmatched:str):raise InputError('接口不存在',404)

    front=frontend if frontend is not None else ROOT/'apps/watermark-console/dist'
    if front.exists():app.mount('/',StaticFiles(directory=front,html=True),name='console')
    return app
