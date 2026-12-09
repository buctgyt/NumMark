#!/usr/bin/env python3
"""Replay a saved selection from its frozen evidence, without starting the app."""
from pathlib import Path
import argparse
import json
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.system.web.selection_service import SelectionService


def main():
    parser=argparse.ArgumentParser(description='复算已保存的用途筛选；不执行嵌入、预测或训练')
    parser.add_argument('selection_id')
    parser.add_argument('--storage',type=Path,default=ROOT/'results/system_web_v1')
    args=parser.parse_args()
    result=SelectionService(SimpleNamespace(root=args.storage)).replay(args.selection_id)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['status']=='verified' else 1

if __name__=='__main__':raise SystemExit(main())
