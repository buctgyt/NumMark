"""唯一的 CP-P2-RUNNER-03 TASK_OFF problem assembly entry."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.watermark.rp2_da.problem_assembly import assemble_taskoff


def main() -> dict:
    """Assemble metadata and stop before Clarabel, candidate, or evaluation."""
    return assemble_taskoff()


if __name__ == "__main__":
    print(main())

