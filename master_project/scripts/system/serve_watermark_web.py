#!/usr/bin/env python3
"""Launch the repository's local watermark + classification web application."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from watermark.system.web.server import create_server
from watermark.system.web.research_service import Service
from watermark.system.web.csv_data import Limits


def main():
    parser = argparse.ArgumentParser(description="数据水印与下游任务评价，本地单用户 Web 服务")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--storage", type=Path, default=ROOT / "results/system_web_v1")
    parser.add_argument("--max-upload-mib", type=int, default=256)
    parser.add_argument("--max-rows", type=int, default=1_000_000)
    args = parser.parse_args()
    if not 1 <= args.max_upload_mib <= 1024 or not 1 <= args.max_rows <= 2_000_000:
        parser.error("上传上限需为 1–1024 MiB，行数上限需为 1–2,000,000")
    service = Service(args.storage, Limits(max_bytes=args.max_upload_mib * 1024**2, max_rows=args.max_rows))
    server = create_server(service, args.port)
    print(f"DataMark Local: http://127.0.0.1:{server.server_port}", flush=True)
    print(f"运行产物: {service.root}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()


if __name__ == "__main__":
    main()
