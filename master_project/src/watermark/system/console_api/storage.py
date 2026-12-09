from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 50000
MAX_COLUMNS = 512
MAX_CELLS = 2_000_000


class InputError(Exception):
    def __init__(self, message, status=422):
        self.message, self.status = message, status


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def profile_csv(raw:bytes,filename:str):
    if not raw or len(raw)>MAX_BYTES:
        raise InputError('CSV 不能为空且不得超过 5 MiB',413)
    try:
        text=raw.decode('utf-8-sig',errors='strict')
    except UnicodeError as e:
        raise InputError('请上传 UTF-8 编码的 CSV，不会自动转换原始数据') from e
    if '\x00' in text:
        raise InputError('CSV 不能包含空字符')
    filename=filename.replace('\\','/').rsplit('/',1)[-1].strip()
    if not filename or len(filename)>200 or any(ord(c)<32 for c in filename):
        raise InputError('文件名无效')
    try:
        reader=csv.reader(io.StringIO(text,newline=''),strict=True)
        headers=next(reader)
        if not headers or len(headers)>MAX_COLUMNS or any(not h.strip() or h!=h.strip() or len(h)>128 for h in headers):
            raise InputError('表头须非空、无首尾空格，每列名称不超过 128 字符，最多 512 列')
        if len(set(headers))!=len(headers):
            raise InputError('字段名重复；请先明确各列名称')
        fields=[dict(name=h,missing=0,non_numeric=0,nonfinite=0,finite=0,integer=True,minimum=None,maximum=None) for h in headers]
        preview=[];count=0
        for row in reader:
            if not row:
                continue
            count+=1
            if count>MAX_ROWS or count*len(headers)>MAX_CELLS:
                raise InputError('超过 50,000 行或 2,000,000 单元格上限',413)
            if len(row)!=len(headers):
                raise InputError(f'数据第 {count} 行列数与表头不一致')
            if any(len(v)>4096 for v in row):
                raise InputError('单元格不得超过 4096 字符')
            if len(preview)<5:preview.append(row)
            for stat,value in zip(fields,row):
                if not value.strip():stat['missing']+=1;continue
                try:
                    num=Decimal(value.strip())
                except InvalidOperation:
                    stat['non_numeric']+=1;continue
                if not num.is_finite():stat['nonfinite']+=1;continue
                try:v=float(num)
                except (ValueError,OverflowError):stat['nonfinite']+=1;continue
                if not math.isfinite(v):stat['nonfinite']+=1;continue
                stat['finite']+=1
                stat['integer'] &= num == num.to_integral_value()
                stat['minimum']=v if stat['minimum'] is None else min(stat['minimum'],v)
                stat['maximum']=v if stat['maximum'] is None else max(stat['maximum'],v)
        if not count:raise InputError('CSV 至少需要一行数据')
    except (csv.Error,StopIteration) as e:
        raise InputError('CSV 引号或表头格式有误') from e
    for stat in fields:
        stat['complete_numeric']=stat['finite']==count
        stat['kind']='integer' if stat['complete_numeric'] and stat['integer'] else 'numeric' if stat['complete_numeric'] else 'empty' if stat['missing']==count else 'mixed' if stat['finite'] else 'text'
    return dict(name=filename,sha256=sha(raw),version='sha256:'+sha(raw),parser_version='csv-inspect-v1',
                size_bytes=len(raw),row_count=count,column_count=len(headers),fields=fields,preview=preview,
                transformations=[],missing_policy='report_only; no fill, drop or rounding',status='registered')


class Store:
    def __init__(self,root:Path):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.root.chmod(0o700)
        self.path=self.root/'console.sqlite3'
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS datasets(id TEXT PRIMARY KEY, sha256 TEXT NOT NULL UNIQUE, profile TEXT NOT NULL, raw BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS plans(id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, revision INTEGER NOT NULL, payload TEXT NOT NULL, FOREIGN KEY(dataset_id) REFERENCES datasets(id), UNIQUE(dataset_id,revision));
                CREATE TABLE IF NOT EXISTS executions(id TEXT PRIMARY KEY, condition_sha256 TEXT NOT NULL UNIQUE, status TEXT NOT NULL, payload TEXT NOT NULL, private_json TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS execution_links(plan_id TEXT NOT NULL REFERENCES plans(id), candidate_id TEXT NOT NULL, execution_id TEXT NOT NULL REFERENCES executions(id), PRIMARY KEY(plan_id,candidate_id,execution_id));
                CREATE TABLE IF NOT EXISTS execution_artifacts(execution_id TEXT NOT NULL REFERENCES executions(id), name TEXT NOT NULL, data BLOB NOT NULL, sha256 TEXT NOT NULL, PRIMARY KEY(execution_id,name));
                CREATE TABLE IF NOT EXISTS execution_assessments(plan_id TEXT NOT NULL REFERENCES plans(id), execution_id TEXT NOT NULL REFERENCES executions(id), payload TEXT NOT NULL, PRIMARY KEY(plan_id,execution_id));
            ''')
        self.path.chmod(0o600)

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=15)
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                yield db
        finally:
            db.close()

    def register(self,raw,filename):
        profile=profile_csv(raw,filename)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT profile FROM datasets WHERE sha256=?',(profile['sha256'],)).fetchone()
            if row:return json.loads(row[0]),True
            profile.update(id='d_'+uuid.uuid4().hex,created_at=now())
            db.execute('INSERT INTO datasets VALUES(?,?,?,?)',(profile['id'],profile['sha256'],canonical(profile),raw))
        return profile,False

    def dataset(self,identity):
        with self.connect() as db:
            row=db.execute('SELECT profile FROM datasets WHERE id=?',(identity,)).fetchone()
        if not row:raise InputError('数据集不存在',404)
        return json.loads(row[0])

    def raw_dataset(self, identity):
        with self.connect() as db:
            row=db.execute('SELECT raw,profile FROM datasets WHERE id=?',(identity,)).fetchone()
        if not row:raise InputError('数据集不存在',404)
        if sha(row[0]) != json.loads(row[1])['sha256']:
            raise InputError('原始数据哈希校验失败',409)
        return row[0]

    def datasets(self):
        with self.connect() as db:
            records=db.execute('SELECT profile FROM datasets ORDER BY rowid DESC LIMIT 200').fetchall()
        return [json.loads(r[0]) for r in records]

    def plan(self,identity):
        with self.connect() as db:
            row=db.execute('SELECT payload FROM plans WHERE id=?',(identity,)).fetchone()
        if not row:raise InputError('方案不存在',404)
        result=json.loads(row[0]);claimed=result.pop('record_sha256')
        if sha(canonical(result).encode())!=claimed:raise InputError('方案记录校验失败',409)
        result['record_sha256']=claimed
        return result

    def plans(self,dataset_id):
        self.dataset(dataset_id)
        with self.connect() as db:
            rows=db.execute('SELECT id,revision,payload FROM plans WHERE dataset_id=? ORDER BY revision DESC',(dataset_id,)).fetchall()
        return [dict(id=r[0],revision=r[1],name=json.loads(r[2])['spec']['name'],created_at=json.loads(r[2])['created_at']) for r in rows]

    def save_plan(self,payload):
        dataset=self.dataset(payload['spec']['dataset_id'])
        parent=payload['spec']['parent_plan_id']
        if parent and self.plan(parent)['dataset']['id']!=dataset['id']:
            raise InputError('父方案属于其他数据集，不能据此创建版本')
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            revision=db.execute('SELECT COALESCE(MAX(revision),0)+1 FROM plans WHERE dataset_id=?',(dataset['id'],)).fetchone()[0]
            payload.update(id='p_'+uuid.uuid4().hex,revision=revision,created_at=now())
            payload['record_sha256']=sha(canonical(payload).encode())
            db.execute('INSERT INTO plans VALUES(?,?,?,?)',(payload['id'],dataset['id'],revision,canonical(payload)))
        return payload

    @staticmethod
    def signed_record(record):
        record=dict(record)
        record.pop('record_sha256',None)
        record['record_sha256']=sha(canonical(record).encode())
        return record

    @staticmethod
    def checked_record(payload):
        record=json.loads(payload)
        if Store.signed_record(record)['record_sha256'] != record.get('record_sha256'):
            raise InputError('执行记录哈希校验失败',409)
        return record

    def reserve_execution(self, condition_sha256, record, private, plan_id, candidate_id):
        """Reserve once, including concurrent submissions and different plan versions."""
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT payload FROM executions WHERE condition_sha256=?',(condition_sha256,)).fetchone()
            reused=bool(row)
            if row:
                record=self.checked_record(row[0])
            else:
                record=self.signed_record(dict(record,id='r_'+uuid.uuid4().hex,
                    condition_sha256=condition_sha256,status='running',phase='queued',created_at=now(),updated_at=now()))
                db.execute('INSERT INTO executions VALUES(?,?,?,?,?)',
                    (record['id'],condition_sha256,'running',canonical(record),canonical(private)))
            db.execute('INSERT OR IGNORE INTO execution_links VALUES(?,?,?)',(plan_id,candidate_id,record['id']))
        return record,reused

    def execution(self, identity):
        with self.connect() as db:
            row=db.execute('SELECT payload FROM executions WHERE id=?',(identity,)).fetchone()
        if not row:raise InputError('执行记录不存在',404)
        return self.checked_record(row[0])

    def execution_private(self, identity):
        with self.connect() as db:
            row=db.execute('SELECT private_json FROM executions WHERE id=?',(identity,)).fetchone()
        if not row:raise InputError('执行记录不存在',404)
        return json.loads(row[0])

    def executions_for_plan(self, plan_id):
        self.plan(plan_id)
        with self.connect() as db:
            rows=db.execute('SELECT e.payload,l.candidate_id FROM executions e JOIN execution_links l ON e.id=l.execution_id WHERE l.plan_id=? ORDER BY e.rowid DESC',(plan_id,)).fetchall()
        return [dict(record=self.checked_record(p),candidate_id=c) for p,c in rows]

    def assessment(self, plan_id, execution_id):
        with self.connect() as db:
            row=db.execute('SELECT payload FROM execution_assessments WHERE plan_id=? AND execution_id=?',(plan_id,execution_id)).fetchone()
        return self.checked_record(row[0]) if row else None

    def save_assessment(self, plan_id, execution_id, record):
        record=self.signed_record(record)
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO execution_assessments VALUES(?,?,?)',(plan_id,execution_id,canonical(record)))
        return self.assessment(plan_id,execution_id)

    def update_execution(self, identity, **changes):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT payload,status FROM executions WHERE id=?',(identity,)).fetchone()
            if not row:raise InputError('执行记录不存在',404)
            if row[1]!='running':raise InputError('已结束的执行记录不可覆盖',409)
            record=self.checked_record(row[0]);record.update(changes,updated_at=now())
            record=self.signed_record(record)
            db.execute('UPDATE executions SET status=?,payload=? WHERE id=?',(record['status'],canonical(record),identity))
        return record

    def save_artifact(self, identity, name, data):
        digest=sha(data)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT status FROM executions WHERE id=?',(identity,)).fetchone()
            if not row or row[0]!='running':raise InputError('只能为正在执行的任务保存文件',409)
            db.execute('INSERT INTO execution_artifacts VALUES(?,?,?,?)',(identity,name,data,digest))
        return dict(name=name,sha256=digest,size_bytes=len(data))

    def artifact(self, identity, name):
        self.execution(identity)
        with self.connect() as db:
            row=db.execute('SELECT data,sha256 FROM execution_artifacts WHERE execution_id=? AND name=?',(identity,name)).fetchone()
        if not row:raise InputError('执行文件不存在',404)
        if sha(row[0])!=row[1]:raise InputError('执行文件哈希校验失败',409)
        return row[0]

    def recover_interrupted(self):
        # This local service uses one process per storage directory.
        with self.connect() as db:
            rows=db.execute("SELECT id FROM executions WHERE status='running'").fetchall()
        for (identity,) in rows:
            self.update_execution(identity,status='interrupted',phase='interrupted',
                error='上次服务退出时任务未完成；保留已有文件，不自动重复执行。')
