"""Serialization-only repair; frozen numerical implementation is unchanged."""
from pathlib import Path
import run_generation_v14 as r
g=r.g

if __name__=='__main__':
    original=g.dump
    record=r.OUT/'repairs/tablemark_serialization.json'
    if not record.exists():
        original(record,dict(created_utc=g.base.now(),failure='NumPy int64 proposal count was not JSON serializable; no metadata was written.',
            numerical_change=False,source_sha256=g.sha(__file__),original_runner_sha256=g.sha(r.__file__),
            action='Convert NumPy scalar metadata to Python scalars; retain failed attempt separately, then rerun identical seeds and parameters.'))
        folder=r.OUT/'runs/TableMark/site0/gap1/r000'
        if folder.exists() and not (folder/'metadata.json').exists():
            target=r.OUT/'repairs/failed_tablemark_site0_gap1_r000';folder.rename(target)
    g.dump=lambda path,value:original(path,g.plain(value))
    r.run_tablemark()
