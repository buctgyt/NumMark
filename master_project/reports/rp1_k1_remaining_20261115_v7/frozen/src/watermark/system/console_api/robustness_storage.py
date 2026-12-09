"""Immutable attack plans and once-only attack records, separate from embedding."""
import uuid
from .storage import Store, InputError, canonical, sha, now


class RobustnessStore:
    def __init__(self,store):
        self.store=store
        with store.connect() as db:
            db.executescript('''
CREATE TABLE IF NOT EXISTS robustness_plans(id TEXT PRIMARY KEY, plan_id TEXT NOT NULL REFERENCES plans(id), identity TEXT UNIQUE NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS robustness_runs(id TEXT PRIMARY KEY, identity TEXT UNIQUE NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS robustness_artifacts(run_id TEXT NOT NULL REFERENCES robustness_runs(id), name TEXT NOT NULL, data BLOB NOT NULL, sha256 TEXT NOT NULL, PRIMARY KEY(run_id,name));
''')

    def save_plan(self,record):
        identity=sha(canonical(record).encode())
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT payload FROM robustness_plans WHERE identity=?',(identity,)).fetchone()
            if old:return Store.checked_record(old[0]),True
            record=Store.signed_record(dict(record,id='a_'+uuid.uuid4().hex,created_at=now()))
            db.execute('INSERT INTO robustness_plans VALUES(?,?,?,?)',(record['id'],record['plan_id'],identity,canonical(record)))
        return record,False

    def plan(self,identity):
        with self.store.connect() as db:row=db.execute('SELECT payload FROM robustness_plans WHERE id=?',(identity,)).fetchone()
        if not row:raise InputError('攻击计划不存在',404)
        return Store.checked_record(row[0])

    def plans(self,plan_id):
        self.store.plan(plan_id)
        with self.store.connect() as db:rows=db.execute('SELECT payload FROM robustness_plans WHERE plan_id=? ORDER BY rowid DESC',(plan_id,)).fetchall()
        return [Store.checked_record(r[0]) for r in rows]

    def find(self,identity):
        with self.store.connect() as db:row=db.execute('SELECT payload FROM robustness_runs WHERE identity=?',(identity,)).fetchone()
        return Store.checked_record(row[0]) if row else None

    def run(self,identity):
        with self.store.connect() as db:row=db.execute('SELECT payload FROM robustness_runs WHERE id=?',(identity,)).fetchone()
        if not row:raise InputError('攻击记录不存在',404)
        return Store.checked_record(row[0])

    def reserve(self,condition):
        identity=sha(canonical(condition).encode())
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT payload FROM robustness_runs WHERE identity=?',(identity,)).fetchone()
            if old:return Store.checked_record(old[0]),True
            record=Store.signed_record(dict(id='b_'+uuid.uuid4().hex,condition=condition,condition_sha256=identity,
                status='running',phase='queued',created_at=now(),updated_at=now(),metrics=None,error=None,artifacts=[],
                new_embeddings=0,observations_per_condition=1))
            db.execute('INSERT INTO robustness_runs VALUES(?,?,?,?)',(record['id'],identity,'running',canonical(record)))
        return record,False

    def update(self,identity,**changes):
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT payload,status FROM robustness_runs WHERE id=?',(identity,)).fetchone()
            if not row or row[1]!='running':raise InputError('已结束的攻击记录不可覆盖',409)
            record=Store.checked_record(row[0]);record.update(changes,updated_at=now());record=Store.signed_record(record)
            db.execute('UPDATE robustness_runs SET status=?,payload=? WHERE id=?',(record['status'],canonical(record),identity))
        return record

    def save_artifact(self,identity,name,data):
        digest=sha(data)
        with self.store.connect() as db:
            row=db.execute('SELECT status FROM robustness_runs WHERE id=?',(identity,)).fetchone()
            if not row or row[0]!='running':raise InputError('任务未运行，不能保存攻击文件',409)
            db.execute('INSERT INTO robustness_artifacts VALUES(?,?,?,?)',(identity,name,data,digest))
        return dict(name=name,sha256=digest,size_bytes=len(data))

    def artifact(self,identity,name):
        record=self.run(identity)
        with self.store.connect() as db:row=db.execute('SELECT data,sha256 FROM robustness_artifacts WHERE run_id=? AND name=?',(identity,name)).fetchone()
        if not row:raise InputError('攻击文件不存在',404)
        if sha(row[0])!=row[1]:raise InputError('攻击文件哈希校验失败',409)
        declared=next((a for a in record['artifacts'] if a['name']==name),None)
        if declared and declared['sha256']!=row[1]:raise InputError('攻击文件与执行记录不一致',409)
        return row[0]

    def recover_interrupted(self):
        with self.store.connect() as db:rows=db.execute("SELECT id FROM robustness_runs WHERE status='running'").fetchall()
        for (identity,) in rows:self.update(identity,status='interrupted',error='服务退出时攻击任务未完成；保留已有文件，不自动重试。')
