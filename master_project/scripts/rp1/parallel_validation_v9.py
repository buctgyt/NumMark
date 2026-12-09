"""Stagger independent validation repeats while original serial worker is paused.
Does not change frozen numerical code, parameters, controls or thresholds.
"""
import os, signal, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import literature_comparison_v9 as r

def main():
    pid=int(sys.argv[1]);stat=Path(f'/proc/{pid}/stat')
    original_start=stat.read_text().split()[21]
    folder=r.OUT/'execution/D20/SensorStream'
    deadline=time.monotonic()+1200;paused=False
    signal.signal(signal.SIGTERM,lambda *args: (_ for _ in ()).throw(SystemExit('supervisor timeout')))
    try:
        while not (folder/'calibration/r2/record.json').exists():
            if time.monotonic()>deadline:raise TimeoutError('calibration not ready')
            assert stat.read_text().split()[21]==original_start
            time.sleep(1)
        r.check_frozen()
        # Avoid duplicate writes: pause the only active original combination worker.
        assert stat.read_text().split()[21]==original_start
        os.kill(pid,signal.SIGSTOP);paused=True
        for _ in range(100):
            if stat.read_text().split()[2]=='T':break
            time.sleep(.01)
        assert stat.read_text().split()[2]=='T'
        assert not any((folder/'validation'/f'r{k}').exists() for k in (1,2)), 'original worker already reached scheduled repeats'
        r.write(r.OUT/'parallel_validation_schedule.json',dict(worker_pid=pid,
            original_worker_paused=True,parallel_repeats=[1,2],calibration_records={str(p.relative_to(ROOT)):r.sha(p) for p in (folder/'calibration').glob('*/record.json')},
            scheduler_sha256=r.sha(Path(__file__)),numerical_protocol_changed=False))
        print('CALIBRATION_READY_ORIGINAL_WORKER_PAUSED',pid,flush=True)
        with ProcessPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(r.run_one,'SensorStream','D20','validation',k) for k in (1,2)]
            for f in futures:
                rec=f.result();print('PARALLEL_VALIDATION_DONE',rec['repeat'],flush=True)
    finally:
        if paused:
            os.kill(pid,signal.SIGCONT)
            print('ORIGINAL_WORKER_RESUMED',pid,flush=True)
    record=r.read(r.OUT/'parallel_validation_schedule.json');record['completed']=True;record['original_worker_resumed']=True
    r.write(r.OUT/'parallel_validation_schedule.json',record)

if __name__=='__main__':main()
