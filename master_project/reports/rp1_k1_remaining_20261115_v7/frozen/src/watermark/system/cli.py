"""Local evidence catalog and registered-input replay commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import (CatalogError, atomic_json, canonical, digest, read_json,
                     source_ref, verify_sources)
from .evidence import check_batch, historical_counts, import_batch, iter_records
from .registry import build_registry, check_compatibility
from .report import build_report, comparison_rows


def emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def load_registry(root: Path, store: Path, config: dict) -> dict:
    path = store / "registry.json"
    if path.exists():
        registry = read_json(path)
        fingerprint = registry["registry_sha256"]
        if digest(canonical({k: v for k, v in registry.items() if k != "registry_sha256"})) != fingerprint:
            raise CatalogError("registry_content_changed")
        errors = verify_sources(root, registry["sources"])
        if errors:
            raise CatalogError(f"registry_source_changed; use a new versioned store: {errors[:3]}")
        return registry
    registry = build_registry(root, config)
    atomic_json(path, registry)
    return registry


def verify_store(root: Path, store: Path) -> list[dict]:
    checks = [check_batch(root, p.parent)
              for p in sorted((store / "batches").glob("*/manifest.json"))]
    errors = [error for c in checks for error in c["errors"]]
    if errors:
        raise CatalogError(f"source_or_catalog_changed: {errors[:5]}")
    return checks


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="科学数据水印系统：证据目录与登记输入复算")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument("--store", type=Path, default=Path("reports/system_maintenance/s0_s1_v1"))
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("bootstrap", help="登记、导入全部批次、校验并生成首份报告")
    imp = sub.add_parser("import_results", help="幂等导入历史证据")
    imp.add_argument("--batch", default="all", choices=["all", "v13", "v14", "v15", "v16", "tin_v14"])
    ins = sub.add_parser("inspect", help="查看目录、卡片或原始证据记录")
    ins.add_argument("--kind", choices=["summary", "methods", "datasets", "tasks", "use_profiles", "records",
                                       "executable_cases"],
                     default="summary")
    ins.add_argument("--method")
    ins.add_argument("--batch")
    ins.add_argument("--table")
    ins.add_argument("--limit", type=int, default=10)
    ins.add_argument("--offset", type=int, default=0)
    comp = sub.add_parser("check_compatibility", help="检查目录操作和数据／任务分支")
    comp.add_argument("--method", required=True)
    comp.add_argument("--operation", required=True)
    comp.add_argument("--dataset")
    comp.add_argument("--task")
    comp.add_argument("--case", help="S2登记复算样例ID；新文件不支持")
    compare = sub.add_parser("compare", help="原分组比较；不提供跨组总排名")
    compare.add_argument("--branch", choices=["observational", "generative", "zero_watermark"], required=True)
    compare.add_argument("--method")
    sub.add_parser("verify", help="核对源文件、目录及成品记录关联身份")
    sub.add_parser("report", help="生成HTML报告与CSV导出")
    replay = sub.add_parser("evaluate", help="S2：复算登记输入；不嵌入、不训练")
    replay.add_argument("--case", required=True, help="登记样例ID或all")
    replay.add_argument("--run-id", required=True, help="独立运行ID；同ID可按哈希恢复")
    replay.add_argument("--device", default="cuda:2", help="周神经重建必须使用CUDA")
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    root = args.root.resolve()
    store = (root / args.store).resolve() if not args.store.is_absolute() else args.store.resolve()
    try:
        if args.command == "evaluate":
            from .replay import evaluate
            result = evaluate(root, case_id=args.case, run_id=args.run_id, device=args.device)
            emit(result)
            return 0 if result["status"] == "completed" else 1
        allowed = root / "reports/system_maintenance"
        if not store.is_relative_to(allowed) or store == allowed:
            raise CatalogError("store_must_be_a_versioned_subdirectory_of_reports/system_maintenance")
        config_path = root / "configs/system/catalog_v1.json"
        config = read_json(config_path)
        store.mkdir(parents=True, exist_ok=True)
        config_ref = source_ref(root, "configs/system/catalog_v1.json")
        import_config = store / "import_config.json"
        if import_config.exists() and read_json(import_config) != config_ref:
            raise CatalogError("import_configuration_changed; use a new versioned store")
        if not import_config.exists():
            atomic_json(import_config, config_ref)
        registry = load_registry(root, store, config)
        if args.command in ("bootstrap", "import_results"):
            result = []
            for batch in config["batches"]:
                if args.command == "bootstrap" or args.batch in ("all", batch["id"]):
                    result.append(import_batch(root, store, batch, config))
            if args.command == "import_results":
                emit({"imports": result, "historical_counts": historical_counts(store)})
                return 0
        checks = verify_store(root, store)
        if args.command in ("bootstrap", "report"):
            report = build_report(root, store, registry)
            emit({"report": report, "verified_batches": len(checks),
                  "imports": result if args.command == "bootstrap" else []})
        elif args.command == "verify":
            emit({"status": "verified", "batches": checks, "historical_counts": historical_counts(store)})
        elif args.command == "check_compatibility":
            if args.operation in ("evaluate", "evaluate_registered_input"):
                from .replay import available_cases
                matches = [c for c in available_cases(root)
                           if c["method"] == args.method and
                           (not args.dataset or c["dataset"] == args.dataset) and
                           (not args.task or args.task in c["tasks"])]
                selected = [c for c in matches if c["id"] == args.case]
                result = {"compatible": bool(selected), "operation": args.operation,
                          "case": args.case, "registered_cases": matches,
                          "new_input_support": False, "resources_checked_at_execution": True,
                          "reasons": [] if selected else ["exact_registered_case_required"]}
            else:
                result = check_compatibility(registry, args.method, args.operation, args.dataset, args.task)
            emit(result)
            return 0 if result["compatible"] else 2
        elif args.command == "compare":
            emit(comparison_rows(store, branch=args.branch, method=args.method))
        elif args.command == "inspect":
            if args.limit < 1 or args.offset < 0:
                raise CatalogError("limit_must_be_positive_and_offset_nonnegative")
            if args.kind == "summary":
                from .replay import available_cases
                emit({"method_counts": registry["method_counts"],
                      "historical_counts": historical_counts(store),
                      "supported": ["inspect", "check_compatibility", "import_results", "compare", "report",
                                    "evaluate (registered cases only)"],
                      "executable_cases": available_cases(root),
                      "pending": ["new input adapters", "S3 full cases", "S4 method operations", "S5 UI"]})
            elif args.kind == "executable_cases":
                from .replay import available_cases
                emit([c for c in available_cases(root) if not args.method or c["method"] == args.method])
            elif args.kind == "records":
                rows = iter_records(store, method=args.method, batch=args.batch, table=args.table)
                import itertools
                emit(list(itertools.islice(rows, args.offset, args.offset + args.limit)))
            else:
                rows = registry[args.kind]
                if args.method:
                    rows = [r for r in rows if r["id"] == args.method]
                if args.kind == "methods":
                    from .replay import available_cases
                    emit({"frozen_S0_method_cards": rows,
                          "current_execution_cases": [c for c in available_cases(root)
                                                      if not args.method or c["method"] == args.method]})
                else:
                    emit(rows)
        return 0
    except (CatalogError, OSError, ValueError, KeyError) as error:
        emit({"status": "failed", "reason": str(error),
              "action": "Correct the missing dependency or use a new versioned store; old evidence is not overwritten"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
