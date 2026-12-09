#!/usr/bin/env python3
"""Verify immutable plans; --deep also rebuilds splits/model and actual extraction."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.system.web.purpose_worker import verify
from watermark.system.web.service import checked_id,write_json

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('id');parser.add_argument('--storage',type=Path,default=ROOT/'results/system_web_v1')
    parser.add_argument('--deep',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=verify(args.storage/'purpose_runs'/checked_id(args.id),deep=args.deep)
    if args.output:write_json(args.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
