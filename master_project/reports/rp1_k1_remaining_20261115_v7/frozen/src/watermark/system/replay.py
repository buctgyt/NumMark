"""Single-machine, immutable attempts and hash-checked resume for S2 replay."""

from __future__ import annotations

import contextlib
import fcntl
import html
import importlib
import os
import platform
import re
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .common import atomic_json, canonical, digest, inside, read_json, sha256, verify_sources
from .contracts import record
from .replay_support import ReplayError, require

ADAPTERS = {
    "daily_mhw_dhw": "watermark.system.replay_daily",
    "weekly_fixed_reconstruction": "watermark.system.replay_weekly",
    "generation_distribution": "watermark.system.replay_generation",
}


def configuration(root):
    path = root / "configs/system/replay_v2.json"
    if not path.exists():
        path = root / "configs/system/replay_v1.json"
    require(path.is_file(), "replay_registry_missing", str(path))
    cfg = read_json(path)
    require(cfg["schema_version"] == "1.0", "unsupported_replay_schema", cfg["schema_version"])
    ids = [c["id"] for c in cfg["cases"]]
    require(len(ids) == len(set(ids)), "invalid_replay_registry", "duplicate cases")
    for case in cfg["cases"]:
        require(case["adapter"] in ADAPTERS and re.fullmatch(r"[a-zA-Z0-9_-]+", case["id"]),
                "invalid_replay_registry", case["id"])
        require(case["units"] == "degree_Celsius", "unknown_units", case["units"])
    return cfg


def available_cases(root):
    if not any((root / f"configs/system/replay_v{version}.json").exists() for version in (1, 2)):
        return []
    return [{k: c[k] for k in ("id", "adapter", "method", "dataset", "tasks", "resources")}
            for c in configuration(root)["cases"]]


def code_identity(root):
    paths = list((root / "src/watermark/system").glob("*.py"))
    paths += [root / "scripts/system/watermark_system.py"]
    return {str(p.relative_to(root)): sha256(p) for p in sorted(paths)}


@contextlib.contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ReplayError("resource_busy", str(path))
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def dependency_check(root, case):
    errors = verify_sources(root, case["dependencies"])
    if errors:
        raise ReplayError(errors[0]["reason"], errors[0]["path"])


def resource_check(case, out, device):
    required = case["resources"]["minimum_free_disk_bytes"]
    require(shutil.disk_usage(out).free >= required, "insufficient_storage",
            f"need {required} free bytes on the output filesystem")
    if case["resources"]["cuda"]:
        require(bool(re.fullmatch(r"cuda:\d+", device)), "cuda_required", "no CPU neural inference")
        try:
            import torch
        except ImportError as error:
            raise ReplayError("missing_runtime_dependency", str(error))
        require(torch.cuda.is_available(), "cuda_unavailable", "no available CUDA runtime")
        number = int(device.split(":")[1])
        require(number < torch.cuda.device_count(), "invalid_cuda_device", device)
        free, _ = torch.cuda.mem_get_info(number)
        require(free >= case["resources"]["minimum_free_gpu_bytes"], "insufficient_gpu_memory",
                f"{device} needs {case['resources']['minimum_free_gpu_bytes']} bytes free")


def outputs_check(folder, manifest):
    for name, expected in manifest["outputs"].items():
        target = inside(folder, name)
        require(target.is_file() and sha256(target) == expected,
                "completed_output_changed", str(target))


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def execute_case(root, run_dir, case, config_hash, device):
    case_dir = run_dir / "cases" / case["id"]
    case_dir.mkdir(parents=True, exist_ok=True)
    state_path = case_dir / "state.json"
    previous = read_json(state_path) if state_path.exists() else None
    if previous and previous["run_status"] == "completed":
        dependency_check(root, case)
        attempt = inside(case_dir, previous["attempt"])
        require((attempt / "manifest.json").is_file() and
                sha256(attempt / "manifest.json") == previous.get("manifest_sha256"),
                "completed_manifest_changed", str(attempt))
        manifest = read_json(attempt / "manifest.json")
        outputs_check(attempt, manifest)
        return {**previous, "resume": "verified_without_recomputation"}

    attempt_number = 1 + (previous["attempt_number"] if previous else 0)
    attempt = case_dir / "attempts" / f"{attempt_number:04d}"
    attempt.mkdir(parents=True, exist_ok=False)
    temp = attempt / "tmp"
    temp.mkdir()
    # All numerical and CUDA imports happen after a usable temporary path exists.
    os.environ["TMPDIR"] = str(temp)
    import tempfile
    tempfile.tempdir = str(temp)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "2"
    state = {"case": case["id"], "attempt": str(attempt.relative_to(case_dir)),
             "attempt_number": attempt_number, "run_status": "running",
             "started_utc": utcnow(), "source_stage": "registered_historical_replay",
             "new_embeddings": 0, "new_training": 0}
    atomic_json(state_path, state)
    started = time.monotonic()
    try:
        dependency_check(root, case)
        resource_check(case, attempt, device)
        run = record(
            "RunSpec", f"{run_dir.name}/{case['id']}/{attempt_number}", operation="evaluate",
            input_versions={d["path"]: d["sha256"] for d in case["dependencies"]},
            config_sha256=config_hash, key_id=None, message_digest=None,
            randomness={"new_random_draws": 0, "new_training": False},
            comparison_group=case["comparison_group"], stage="registered_historical_replay",
            history=[{"historical_experiment_id": case["historical_experiment_id"],
                      "prior_use": case["prior_use"]}],
            run_status="running", sources=case["protocols"],
            gaps=["Not a new independent experiment or operational suitability assessment"])
        atomic_json(attempt / "run.json", run)
        adapter = importlib.import_module(ADAPTERS[case["adapter"]])
        gpu_lock = (lock(root / "results/system_runs/.locks" / f"{device.replace(':', '_')}.lock")
                    if case["resources"]["cuda"] else contextlib.nullcontext())
        # Like the frozen runners, BLAS limits are set before NumPy/Torch import.
        # No new optional thread-control package is required by the system.
        with gpu_lock:
            result = adapter.run(root, case, attempt, device)
        require(all(c["status"] in ("exact", "within_registered_engineering_tolerance")
                    for c in result["checks"]), "invalid_check_status", case["id"])
        engineering_status = ("matched_with_engineering_tolerance"
                              if any(c["status"] != "exact" for c in result["checks"]) else "exact_match")
        dependency_check(root, case)
        run["run_status"] = "completed"
        atomic_json(attempt / "run.json", run)
        atomic_json(attempt / "verification.json", {
            "engineering_status": engineering_status,
            "comparison": case.get("engineering_comparison", {"rule": "exact; paired undefined NaNs allowed"}),
            "original_sources_unchanged": True, **result})
        environment = {"python": platform.python_version(), "executable": sys.executable,
                       "platform": platform.platform(), "device": result.get("device", "CPU"),
                       "GPU": result.get("GPU"), "private_key_access": False}
        for name in ("numpy", "scipy", "torch", "netCDF4"):
            if name in sys.modules:
                environment[name] = getattr(sys.modules[name], "__version__", "unknown")
        atomic_json(attempt / "environment.json", environment)
        state.update(run_status="completed", finished_utc=utcnow(),
                     elapsed_seconds=time.monotonic()-started,
                     engineering_status=engineering_status, business_status="not_evaluated",
                     checks=len(result["checks"]), artifact_id=result["artifact_id"])
        atomic_json(attempt / "manifest.json", {
            "case": case["id"], "config_sha256": config_hash,
            "sources": case["dependencies"],
            "outputs": {str(p.relative_to(attempt)): sha256(p)
                        for p in sorted(attempt.rglob("*"))
                        if p.is_file() and not p.is_relative_to(temp)},
            "result": state,
        })
        state["manifest_sha256"] = sha256(attempt / "manifest.json")
    except (Exception, KeyboardInterrupt) as error:
        state.update(run_status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     finished_utc=utcnow(), elapsed_seconds=time.monotonic()-started,
                     reason_code=getattr(error, "code", "execution_error"), reason=str(error))
        atomic_json(attempt / "failure.json", state)
        (attempt / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        if (attempt / "run.json").exists():
            run = read_json(attempt / "run.json")
            run["run_status"] = state["run_status"]
            atomic_json(attempt / "run.json", run)
    atomic_json(state_path, state)
    return state


def run_report(run_dir, summary):
    states = summary["cases"]
    report_id = digest(canonical(states))[:16]
    summary_name = f"summary_{report_id}.json"
    rows = []
    for state in states:
        base = f"cases/{state['case']}/{state['attempt']}"
        target = f"{base}/verification.json" if state["run_status"] == "completed" else f"{base}/failure.json"
        rows.append(f"<tr><td>{html.escape(state['case'])}</td><td>{state['run_status']}</td>"
                    f"<td>{html.escape(state.get('engineering_status', state.get('reason_code', '')))}</td>"
                    f'<td><a href="{target}">核验／失败记录</a></td></tr>')
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>S2复算验收</title>'
            '<style>body{font:16px/1.7 system-ui;max-width:1100px;margin:40px auto;padding:20px}'
            'table{border-collapse:collapse;width:100%}td,th{padding:10px;border:1px solid #cbd5df}'
            '</style><h1>S2：登记输入复算</h1>'
            '<p>日MHW/DHW、周固定重建和生成分布适配。结果逐项与各自冻结输出核对。'
            '原生数组、模型系数和离散值须精确一致；周连续指标采用登记的工程浮点容限，逐项保留实际差值。</p>'
            '<p>既有检测仅按同一原生数组哈希关联，未重新运行检测器。没有新嵌入、训练或独立实验；'
            '工程一致不表示科学或业务适用。业务结论：未评价。</p>'
            '<table><tr><th>登记样例</th><th>运行状态</th><th>工程核验</th><th>证据</th></tr>'
            + "".join(rows) + f'</table><p><a href="{summary_name}">结构化摘要</a></p></html>')
    # A report revision follows each run attempt; previous versions remain.
    name = f"report_{report_id}.html"
    path = run_dir / name
    snapshot = {**summary, "report": str(path)}
    if path.exists():
        require(path.read_text(encoding="utf-8") == page and
                read_json(run_dir / summary_name) == snapshot,
                "completed_report_changed", str(path))
    else:
        path.write_text(page, encoding="utf-8")
        atomic_json(run_dir / summary_name, snapshot)
    return name


def evaluate(root, *, case_id, run_id, device="cuda:2"):
    require(bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}", run_id)),
            "invalid_run_id", "use letters, digits, underscore or hyphen")
    cfg = configuration(root)
    chosen = [c for c in cfg["cases"] if case_id in ("all", c["id"])]
    require(bool(chosen), "unregistered_input", case_id)
    config_hash = digest(canonical(cfg))
    run_dir = root / "results/system_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    signature = {"config_sha256": config_hash, "implementation_sha256": code_identity(root),
                 "case_ids": [c["id"] for c in chosen], "device": device}
    with lock(run_dir / ".lock"):
        signature_path = run_dir / "execution_signature.json"
        if signature_path.exists():
            require(read_json(signature_path) == signature, "run_identity_changed",
                    "use a new run ID for changed code/configuration/device/selection")
        else:
            atomic_json(signature_path, signature)
        states = []
        for case in chosen:
            print(f"S2 {case['id']}: checking dependencies and replay", flush=True, file=sys.stderr)
            states.append(execute_case(root, run_dir, case, config_hash, device))
            print(f"S2 {case['id']}: {states[-1]['run_status']}", flush=True, file=sys.stderr)
        summary = {"stage": "S2", "run_id": run_id,
                   "status": "completed" if all(s["run_status"] == "completed" for s in states) else "incomplete",
                   "cases": states, "new_embeddings": 0, "new_training": 0,
                   "new_independent_experiments": 0, "business_status": "not_evaluated",
                   "new_input_support": False, "stage_A_complete": False}
        summary["report"] = str(run_dir / run_report(run_dir, summary))
        atomic_json(run_dir / "summary.json", summary)
        return summary
