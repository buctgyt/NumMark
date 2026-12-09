"""Compatibility entry for rendering Figures 2 and 3 of the publication proof."""
from pathlib import Path
import os

if __name__ == '__main__':
    runner = Path(__file__).resolve().with_name('run.sh')
    os.execv(runner, [str(runner), 'figures'])
