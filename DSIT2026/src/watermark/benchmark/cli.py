"""One entry point for adapter inventory, preflight, run and verification."""
import argparse
import csv
import json
import sys

from .common import ROOT, json_value
from .methods import METHODS
from .runner import preflight, read_config, run, verify


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list-methods")
    p = sub.add_parser("preflight")
    p.add_argument("config")
    p = sub.add_parser("run")
    p.add_argument("config")
    p.add_argument("--output")
    p = sub.add_parser("verify")
    p.add_argument("output")
    p.add_argument("--full-detection", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "list-methods":
        connected = {v["literature_id"]: k for k, v in METHODS.items()}
        with (ROOT / "configs/rp1/benchmark_redesign_v1/method_registry.csv").open(encoding="utf-8-sig", newline="") as f:
            result = [{"literature_id": r["literature_id"], "name": r["implementation_name"],
                       "operation": r["operation"], "adapter": connected.get(r["literature_id"]),
                       "status": "connected_with_boundaries" if r["literature_id"] in connected else "not_connected"} for r in csv.DictReader(f)]
    elif args.command == "preflight":
        result = preflight(read_config(args.config))
    elif args.command == "verify":
        result = verify(args.output, full_detection=args.full_detection)
    else:
        result = run(args.config, args.output)
        result = {k: v for k, v in result.items() if k != "records"}
    print(json.dumps(json_value(result), ensure_ascii=False, indent=2, allow_nan=False))
    if args.command == "verify":
        return 0 if result["verified"] else 1
    if args.command == "preflight":
        return 0 if all(r["status"] == "ready_for_engineering_run" for r in result["checks"]) else 2
    if args.command == "run":
        counts = result["counts"]
        if counts.get("execution_error"):
            return 1
        if counts.get("blocked_missing_dependency") or counts.get("incompatible"):
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
