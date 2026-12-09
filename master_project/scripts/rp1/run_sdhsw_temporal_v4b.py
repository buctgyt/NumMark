"""Separately freeze and execute D04 SDHSW after restoring original time layout.

Generic v4 source, configs, records and exception remain untouched. Reuse its
protocol in an isolated namespace with a dedicated adapter and result directory.
"""
from pathlib import Path
import argparse,json,sys,types
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1.sdhsw_temporal_adapter_v4b import make_method
SOURCE=ROOT/'scripts/rp1/legacy_uniform_v4.py'
OUT=ROOT/'results/rp1_legacy_uniform_v4/adaptations/sdhsw_temporal'
CONFIG=ROOT/'configs/rp1/legacy_uniform_v4_sdhsw_temporal'
PROTOCOL='legacy-uniform-v4b-sdhsw-temporal'

def engine():
    name='scripts.rp1._sdhsw_temporal_v4b_isolated_engine';module=types.ModuleType(name);module.__file__=str(SOURCE);sys.modules[name]=module
    exec(compile(SOURCE.read_text(),str(SOURCE),'exec'),module.__dict__)
    module.OUT=OUT;module.CONFIG=CONFIG;module.NAMES=('SDHSW',);module.IDS=('D04',);module.make_method=make_method
    return module

def prepare(run):
    path=CONFIG/'D04.json'
    if path.exists():run.lock(run.read(path));return
    run.prepare('D04');cfg=run.read(path)
    for p in [Path(__file__),ROOT/'scripts/rp1/sdhsw_temporal_adapter_v4b.py',ROOT/'tests/test_sdhsw_temporal_v4b.py']:
        cfg['code'][str(p.relative_to(ROOT))]=run.sha(p)
    cfg['version']=PROTOCOL;cfg['seed']='rp1-legacy-uniform-v4b-sdhsw-temporal'
    original=ROOT/'results/rp1_legacy_uniform_v4/execution/D04/SDHSW/development/r0/record.json'
    cfg['superseded_generic_adapter_record']=dict(path=str(original.relative_to(ROOT)),sha256=run.sha(original),
        reason='Generic adaptation gave a432448x1field matrix; original SDHSW contract is932cells x464consecutive times. New mapping restores this contract with one genuine SST variable.')
    cfg['revision']='Dedicated original cell-time matrix mapping; original generic failure retained; no pooling across versions'
    run.write(path,cfg);run.lock(cfg)
    statement=dict(dataset='D04',method='SDHSW',protocol=PROTOCOL,configuration_path=str(path.relative_to(ROOT)),
        configuration_sha256=run.sha(path),replacement_execution=str((OUT/'execution/D04/SDHSW').relative_to(ROOT)),
        original_record=cfg['superseded_generic_adapter_record'],priority='Use this independent complete1development/3calibration/3validation set for the current pair; retain original generic exception as superseded adaptation evidence; do not pool repeats.')
    run.write(OUT/'replacement.json',statement)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','development','calibration','validation','run']);args=p.parse_args()
    run=engine()
    if args.stage=='prepare':prepare(run);return
    cfg=run.read(CONFIG/'D04.json');run.lock(cfg)
    for phase in ('development','calibration','validation'):
        if args.stage not in ('run',phase):continue
        for repeat in range(cfg['repeats'][phase]):
            rec=run.one(cfg,'SDHSW',phase,repeat)
            print(json.dumps({k:rec[k] for k in ('dataset','method','phase','repeat','status','seconds','positive','detection_validation','reason') if k in rec},ensure_ascii=False),flush=True)
            if rec['status'] in ('incompatible','execution_error'):raise SystemExit(1)
if __name__=='__main__':main()
