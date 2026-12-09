from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "downstream/sdeim_python/src"))
sys.path.insert(0, str(ROOT / "v2_srp_watermark/src"))
