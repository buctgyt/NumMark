#!/usr/bin/env python3
"""Serve local planning and explicit single-condition watermark execution."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))

def main():
    parser=argparse.ArgumentParser(description='DataMark 数据登记、候选配置与无攻击水印执行服务')
    parser.add_argument('--port',type=int,default=5188)
    parser.add_argument('--storage',type=Path,default=ROOT/'results/system_console_v1')
    args=parser.parse_args()
    if not 1024<=args.port<=65535:parser.error('端口须在 1024–65535 范围内')
    from watermark.system.console_api.app import create_app
    import uvicorn
    uvicorn.run(create_app(args.storage,port=args.port),host='127.0.0.1',port=args.port)
if __name__=='__main__':main()
