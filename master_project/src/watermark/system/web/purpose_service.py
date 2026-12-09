"""Local admission, immutable plans and isolated workers for purpose experiments."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from . import csv_data, purpose, selection
from .service import ROOT, InputError, checked_id, now, read_json, write_json

MAX_ARTIFACT_BYTES = 8 * 1024**3
TIMEOUT_SECONDS = 1800
ACTIVE = {'queued', 'running'}
EXAMPLES = ROOT / 'data/derived/purpose_independent_v1'


class PurposeService:
    def __init__(self, service):
        self.service = service
        self.root = service.root / 'purpose_runs'
        self.root.mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='purpose')
        self.futures = {}
        for path in self.root.glob('*/state.json'):
            state = read_json(path)
            if state['status'] in ACTIVE:
                if self._alive(state):
                    self.futures[state['id']] = self.pool.submit(self._adopt, state['id'])
                else:
                    write_json(path, {**state, 'status':'interrupted','stage':'interrupted',
                        'error':'服务重启时未找到原实验进程；保留已有产物，不自动重跑', 'updated_at':now()})

    def _alive(self, state):
        try:
            cmd = Path(f"/proc/{int(state.get('worker_pid', 0))}/cmdline").read_bytes().split(b'\0')
            return all(str(v).encode() in cmd for v in ('watermark.system.web.purpose_worker', self.service.root, state['id']))
        except (OSError, ValueError):
            return False

    def _adopt(self, identity):
        while self.state(identity)['status'] in ACTIVE:
            state = self.state(identity)
            if not self._alive(state):
                self._fail(identity, '原实验进程已结束且未写入完整结果', 'interrupted')
                break
            time.sleep(1)

    def close(self):
        self.pool.shutdown(wait=True)

    def directory(self, identity):
        return self.root / checked_id(identity)

    def state(self, identity):
        return read_json(self.directory(identity) / 'state.json')

    def history(self):
        return sorted([read_json(p) for p in self.root.glob('*/state.json')], key=lambda x:x['created_at'], reverse=True)

    def engine(self):
        sources = dict(self.service.general_engine)
        for name in ('purpose.py','purpose_worker.py','purpose_service.py','selection.py','selection_service.py','research.py'):
            p = Path(__file__).parent / name
            sources[str(p.relative_to(ROOT))] = csv_data.file_hash(p)
        return sources

    def preview(self, body):
        plan = purpose.inspect(self.service, body)
        if plan['estimate']['artifact_bytes'] > MAX_ARTIFACT_BYTES:
            raise InputError('预计产物超过 8 GiB，请减少数据、候选或重复次数')
        if shutil.disk_usage(self.root).free < plan['estimate']['artifact_bytes'] + 512*1024**2:
            raise InputError('磁盘空间不足以保存完整实验产物')
        plan['engine'] = self.engine()
        return {'plan':plan, 'preview_sha256':selection.sha(plan)}

    def submit(self, body):
        if not isinstance(body,dict) or set(body)!={'request','preview_sha256'}:
            raise InputError('请先预检，并提交 request 与 preview_sha256')
        checked = self.preview(body['request'])
        if body['preview_sha256'] != checked['preview_sha256']:
            raise InputError('配置、数据或实现与预检不一致，请重新预检')
        with self.lock:
            if sum(s['status'] in ACTIVE for s in self.history()) >= 2:
                raise InputError('已有两个用途实验等待或执行中，请完成后再提交')
            identity = uuid.uuid4().hex
            directory = self.directory(identity); directory.mkdir()
            plan = {**checked['plan'],'id':identity,'created_at':now(),
                'preview_sha256':checked['preview_sha256'],'timeout_seconds':TIMEOUT_SECONDS}
            write_json(directory/'plan.json',plan)
            state = {'id':identity,'title':plan['purpose']['title'],'dataset_name':plan['dataset']['filename'],
                'created_at':plan['created_at'],'updated_at':now(),'status':'queued','stage':'queued','progress':0,
                'evaluations':plan['estimate']['evaluations']}
            write_json(directory/'state.json',state)
            self.futures[identity] = self.pool.submit(self._execute,identity)
            return state

    def _fail(self, identity, error, status='failed'):
        state = self.state(identity)
        if state['status'] in ACTIVE:
            write_json(self.directory(identity)/'state.json', {**state,'status':status,'stage':status,'error':error,'updated_at':now()})

    def _execute(self, identity):
        env = os.environ.copy()
        env.update(PYTHONPATH=str(ROOT/'src'), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        try:
            with (self.directory(identity)/'worker.log').open('wb') as log:
                subprocess.run([sys.executable,'-m','watermark.system.web.purpose_worker',str(self.service.root),identity],
                    cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=TIMEOUT_SECONDS,check=True)
        except subprocess.TimeoutExpired:
            self._fail(identity, '实验超过预先规定的 1800 秒执行上限，已有产物保留')
        except Exception as e:
            self._fail(identity, '用途实验进程失败：'+str(e)[:500])

    def report(self, identity):
        return read_json(self.directory(identity)/'report.json')

    def verify(self, identity):
        from .purpose_worker import verify
        return verify(self.directory(identity), deep=False)

    def export(self, identity, name):
        top = {'plan.json','report.json','selection_lock.json','manifest.json','verification.json','comparison.csv','trials.csv','partitions.csv'}
        safe = name in top or bool(re.fullmatch(r'(selection|confirmation)/original\.csv', name)) or bool(re.fullmatch(
            r'(selection|confirmation)/p[1-8]/r(?:[1-9]|1[0-9]|20)/(?:watermarked\.csv|trial\.json|(?:clean|noise-[1-4]|rounding-[1-4])/(?:predictions\.csv|columns\.npz|report\.json|extracted_watermark\.txt))', name))
        if not safe: raise InputError('此文件不可导出')
        directory = self.directory(identity)
        path = (directory/name).resolve()
        path.relative_to(directory.resolve())
        if not path.is_file(): raise FileNotFoundError(path)
        return path

    def catalog(self):
        items=[]
        for name in ('spambase','abalone'):
            path=EXAMPLES/name/'manifest.json'
            if path.exists():
                m=read_json(path)
                items.append({k:m[k] for k in ('id','name','rows','source_page','license','transform','preset')})
        return {'protocol':purpose.PROTOCOL,'examples':items,'notes':[
            '约 60% 干净训练、20% 参数筛选、20% 独立验收；按重复特征和实体 ID 分组。',
            '示例用途阈值为执行前固定的探索性要求，不代表行业标准。',
            '同一数据与划分的验收结果被查看后，反复调参不再构成新的独立验收。']}

    def import_example(self, name):
        if name not in ('spambase','abalone'): raise InputError('用途示例不存在')
        directory=EXAMPLES/name;manifest=read_json(directory/'manifest.json')
        if csv_data.file_hash(directory/'data.csv')!=manifest['sha256']:raise InputError('示例文件哈希改变')
        with tempfile.NamedTemporaryFile(dir=self.service.temporary,delete=False) as f:
            path=Path(f.name)
        try:
            shutil.copyfile(directory/'data.csv',path)
            info=self.service.import_file(path,name+'_purpose.csv',{'header':'yes','encoding':'utf-8-sig','delimiter':',','preset':''})
            return {'dataset':info,'preset':manifest['preset']}
        finally:path.unlink(missing_ok=True)
