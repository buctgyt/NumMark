"""Process-shared three-slot GPU admission for the two purpose stages."""
from pathlib import Path
from contextlib import contextmanager
import fcntl,time
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_forecast_four_20261117_v1'
@contextmanager
def gpu_slot(uuid):
 folder=O/'gpu_slots'/uuid;folder.mkdir(parents=True,exist_ok=True);held=None
 while held is None:
  for i in range(3):
   f=(folder/str(i)).open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);held=f;break
   except BlockingIOError:f.close()
  if held is None:time.sleep(1)
 try:yield
 finally:fcntl.flock(held,fcntl.LOCK_UN);held.close()
