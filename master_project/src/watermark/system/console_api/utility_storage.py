"""Durable task models and utility measurements; no uploads of executable models."""
import uuid
from .storage import Store, InputError, canonical, sha, now


class UtilityStore:
    def __init__(self, store):
        self.store = store
        with store.connect() as db:
            db.executescript('''
CREATE TABLE IF NOT EXISTS utility_runs(id TEXT PRIMARY KEY, identity TEXT UNIQUE NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS utility_links(plan_id TEXT NOT NULL REFERENCES plans(id), run_id TEXT NOT NULL REFERENCES utility_runs(id), PRIMARY KEY(plan_id,run_id));
CREATE TABLE IF NOT EXISTS utility_artifacts(run_id TEXT NOT NULL REFERENCES utility_runs(id), name TEXT NOT NULL, data BLOB NOT NULL, sha256 TEXT NOT NULL, PRIMARY KEY(run_id,name));
''')

    def reserve(self, kind, condition, plan_id):
        identity = sha(canonical([kind, condition]).encode())
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old = db.execute('SELECT payload FROM utility_runs WHERE identity=?', (identity,)).fetchone()
            if old:
                record = Store.checked_record(old[0])
            else:
                record = Store.signed_record(dict(id='u_'+uuid.uuid4().hex, kind=kind, condition=condition,
                    condition_sha256=identity, status='running', phase='queued', created_at=now(), updated_at=now(),
                    metrics=None, error=None, artifacts=[]))
                db.execute('INSERT INTO utility_runs VALUES(?,?,?,?,?)', (record['id'], identity, kind, 'running', canonical(record)))
            db.execute('INSERT OR IGNORE INTO utility_links VALUES(?,?)', (plan_id,record['id']))
        return record, bool(old)

    def run(self, identity):
        with self.store.connect() as db:
            row = db.execute('SELECT payload FROM utility_runs WHERE id=?', (identity,)).fetchone()
        if not row: raise InputError('用途任务或评价记录不存在',404)
        return Store.checked_record(row[0])

    def records(self, plan_id):
        self.store.plan(plan_id)
        with self.store.connect() as db:
            rows = db.execute('SELECT r.payload FROM utility_runs r JOIN utility_links l ON l.run_id=r.id WHERE l.plan_id=? ORDER BY r.rowid DESC',(plan_id,)).fetchall()
        return [Store.checked_record(r[0]) for r in rows]

    def update(self, identity, **changes):
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT payload,status FROM utility_runs WHERE id=?',(identity,)).fetchone()
            if not row or row[1]!='running': raise InputError('已结束的用途记录不可覆盖',409)
            r=Store.checked_record(row[0]);r.update(changes,updated_at=now());r=Store.signed_record(r)
            db.execute('UPDATE utility_runs SET status=?,payload=? WHERE id=?',(r['status'],canonical(r),identity))
        return r

    def save_artifact(self, identity, name, data):
        with self.store.connect() as db:
            status=db.execute('SELECT status FROM utility_runs WHERE id=?',(identity,)).fetchone()
            if not status or status[0]!='running':raise InputError('用途任务未运行',409)
            db.execute('INSERT INTO utility_artifacts VALUES(?,?,?,?)',(identity,name,data,sha(data)))
        return dict(name=name,sha256=sha(data),size_bytes=len(data))

    def artifact(self, identity, name):
        record=self.run(identity)
        with self.store.connect() as db:row=db.execute('SELECT data,sha256 FROM utility_artifacts WHERE run_id=? AND name=?',(identity,name)).fetchone()
        if not row:raise InputError('用途文件不存在',404)
        if sha(row[0])!=row[1]:raise InputError('用途文件哈希校验失败',409)
        declared=next((a for a in record['artifacts'] if a['name']==name),None)
        if declared and declared['sha256']!=row[1]:raise InputError('用途文件与记录不一致',409)
        return row[0]

    def recover_interrupted(self):
        with self.store.connect() as db:rows=db.execute("SELECT id FROM utility_runs WHERE status='running'").fetchall()
        for (identity,) in rows:self.update(identity,status='interrupted',error='服务退出时用途任务未完成；保留记录，不自动重试。')
