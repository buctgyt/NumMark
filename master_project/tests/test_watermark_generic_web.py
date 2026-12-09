"""Generic CSV ingestion, paired holdout tasks, and legacy compatibility."""
import csv
import io
import json
import sys
import threading
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from watermark.system.web.general_service import Service
from watermark.system.web.service import Service as LegacyService, InputError
from watermark.system.web.csv_data import Limits, file_hash
from watermark.system.web.classification_task import group_split
from watermark.system.web.server import create_server


@pytest.fixture
def service(tmp_path):
    instance = Service(tmp_path / "workspace")
    yield instance
    instance.close()


def sample(n=1200):
    stream = io.StringIO(newline="")
    w = csv.writer(stream)
    w.writerow(["ID", "高度", "坡度", "标记", "标签", "说明"])
    for i in range(n):
        w.writerow([f"r{i}", 2000 + i, (i * 17) % 60, i % 2, "森林甲" if i % 60 < 30 else "森林乙", "中文,备注"])
    return stream.getvalue().encode()


def upload(service, raw=None, opts=None):
    pending = service.upload(raw if raw is not None else sample(), "自有数据.csv", opts)
    service.imports[pending["id"]].result(timeout=30)
    return service.dataset(pending["id"])


def settings(info, task=False):
    return {"dataset_id": info["id"], "column": "高度", "strength": 2, "message": "中文测试水印",
            "label_column": "标签", "id_column": "ID", "protected_columns": ["说明", "标记"],
            "preserve_integer": True, "task": {"id": "numeric_ridge_holdout", "label": "标签",
                "features": ["高度", "坡度", "标记"], "seed": 42, "test_fraction": 0.2} if task else {"id": "none"}}


def execute(service, config):
    state = service.submit(config)
    service.futures[state["id"]].result(timeout=60)
    assert service.state(state["id"])["status"] == "completed", service.state(state["id"])
    return service.report(state["id"])


def test_generic_import_does_not_require_model_schema_and_preserves_cell_text(service):
    info = upload(service)
    assert info["status"] == "ready" and info["rows"] == 1200
    assert info["preview"][0][-1] == "中文,备注"
    fields = {f["name"]: f for f in info["fields"]}
    assert fields["高度"]["kind"] == "integer"
    assert fields["标记"]["binary"]
    assert fields["说明"]["kind"] == "text"
    assert not info["shopper_compatible"]
    assert info["source_sha256"] == file_hash(service._dataset_dir(info["id"]) / "source.csv")


@pytest.mark.parametrize("opts,raw,columns,first", [
    ({"header": "no"}, b"1,2\n3,4\n", ["Column_1", "Column_2"], ["1", "2"]),
    ({"encoding": "gb18030", "delimiter": ";"}, "高度;标签\n1;森林\n".encode("gb18030"), ["高度", "标签"], ["1", "森林"]),
    ({}, b"\xef\xbb\xbfx,y\n1,2\n", ["x", "y"], ["1", "2"]),
])
def test_header_encoding_and_separator_are_explicit(service, opts, raw, columns, first):
    info = upload(service, raw, opts)
    assert info["status"] == "ready", info
    assert info["columns"] == columns and info["preview"][0] == first


@pytest.mark.parametrize("raw", [b"x,x\n1,2\n", b"x,y\n1\n", b"x,y\n", b"\xff\xfe\n", b"x\n\x00\n"])
def test_bad_import_has_persisted_failure_and_no_usable_cache(service, raw):
    info = upload(service, raw)
    assert info["status"] == "failed" and info["error"]
    assert not (service._dataset_dir(info["id"]) / "numeric.bin").exists()
    with pytest.raises(InputError):
        service.inspect_capacity({"dataset_id": info["id"], "column": "x", "strength": 1})


def test_unlabelled_watermark_only_is_real_and_does_not_invent_task_metrics(service):
    config = settings(upload(service))
    report = execute(service, config)
    assert report["detection"]["watermarked"]["extracted_text"] == config["message"]
    assert report["detection"]["watermarked"]["payload_ber"] == 0
    assert report["task"]["status"] == "not_requested"
    assert report["task"]["prediction_changed_count"] is None and report["task"]["original"] is None
    assert "predictions.csv" not in report["downloads"]
    assert report["distortion"]["integer_preserved"] and report["distortion"]["protected_columns_unchanged"]
    original = list(csv.reader(io.StringIO(service.download(report["id"], "original.csv").decode())))
    marked = list(csv.reader(io.StringIO(service.download(report["id"], "watermarked.csv").decode())))
    assert all(a[:1] + a[2:] == b[:1] + b[2:] for a, b in zip(original, marked))
    assert all(float(r[1]).is_integer() for r in marked[1:])
    check = service.detect_upload(report["id"], service.download(report["id"], "watermarked.csv"))
    assert check["detection"]["payload_ber"] == 0 and check["same_artifact"]
    wrong = service.detect_upload(report["id"], service.download(report["id"], "original.csv"))
    assert wrong["detection"]["payload_ber"] > 0


def test_classification_trains_clean_only_and_reuses_exact_test_split(service):
    info = upload(service)
    config = settings(info, task=True)
    first = execute(service, config)
    path = service._run_dir(first["id"])
    train, test = np.load(path / "train_rows.npy"), np.load(path / "test_rows.npy")
    assert len(train) + len(test) == info["rows"] and not set(train) & set(test)
    assert first["task"]["evaluation_rows"] == len(test) and first["task"]["training_rows"] == len(train)
    assert first["model"]["classes"] == ["森林乙", "森林甲"]
    assert first["task"]["original"]["accuracy"] >= 0
    with np.load(path / "model.npz") as m:
        from watermark.system.web.csv_data import matrix
        data = matrix(service._dataset_dir(info["id"]), info)
        assert np.allclose(m["mean"], data[train][:, [1, 2, 3]].mean(0))
    replay = execute(service, {"source_run_id": first["id"]})
    assert replay["artifact_sha256"] == first["artifact_sha256"]
    assert replay["task"] == first["task"]
    assert replay["model"]["trained_in_this_run"] is False
    assert file_hash(service._run_dir(replay["id"]) / "test_rows.npy") == file_hash(path / "test_rows.npy")
    (path / "test_rows.npy").write_bytes(b"changed")
    with pytest.raises(InputError, match="已改变"):
        service.submit({"source_run_id": first["id"]})


def test_duplicate_feature_groups_do_not_leak_between_train_and_test():
    x = np.repeat(np.arange(20).reshape(-1, 1), 3, axis=0)
    y = (x[:, 0] >= 10).astype(int)
    train, test, groups = group_split(x, [0], y, 42, 0.2)
    assert groups == 20
    assert not set(x[train, 0]) & set(x[test, 0])
    y[1] = 1
    with pytest.raises(InputError, match="冲突标签"):
        group_split(x, [0], y, 42, 0.2)


@pytest.mark.parametrize("change", [
    {"column": "标签"}, {"column": "ID"}, {"column": "标记"}, {"column": "说明"},
    {"strength": 1.5}, {"bounds": [4000, 1000]}, {"bounds": [2500, None]},
])
def test_role_and_numeric_constraints_rejected_before_run(service, change):
    with pytest.raises(InputError):
        service.submit({**settings(upload(service)), **change})
    assert not service.runs()


def test_missing_numeric_cells_allow_import_but_reject_task_or_carrier(service):
    raw = sample().replace(b"2000,", b",", 1)
    info = upload(service, raw)
    assert info["status"] == "ready" and info["fields"][1]["missing"] == 1
    with pytest.raises(InputError, match="缺失"):
        service.submit(settings(info))
    config = settings(info, task=True)
    config["column"] = "坡度"
    with pytest.raises(InputError, match="缺失"):
        service.submit(config)


def test_cache_corruption_is_a_failed_run_with_no_fabricated_report(service):
    info = upload(service)
    cache = service._dataset_dir(info["id"]) / "numeric.bin"
    with cache.open("r+b") as f:
        f.write(b"changed!")
    run = service.submit(settings(info))
    service.futures[run["id"]].result(timeout=30)
    assert service.state(run["id"])["status"] == "failed"
    assert "已改变" in service.state(run["id"])["error"]
    assert not (service._run_dir(run["id"]) / "report.json").exists()


def test_legacy_reports_and_extraction_survive_generic_workspace(tmp_path):
    root = tmp_path / "legacy"
    old = LegacyService(root)
    info = old.upload(old.task.sample(), "shopper.csv")
    run = old.submit({"dataset_id": info["id"], "column": "ProductRelated_Duration", "strength": 10})
    old.futures[run["id"]].result(timeout=30)
    marked = old.download(run["id"], "watermarked.csv")
    report_before = old.download(run["id"], "report.json")
    old.close()
    service = Service(root)
    try:
        assert service.download(run["id"], "report.json") == report_before
        assert service.detect_upload(run["id"], marked)["detection"]["payload_ber"] == 0
        assert execute(service, {"source_run_id": run["id"]})["artifact_sha256"] == service.report(run["id"])["artifact_sha256"]
    finally:
        service.close()


def test_limits_fail_without_materializing_full_file(tmp_path):
    service = Service(tmp_path / "limited", Limits(max_rows=10))
    try:
        info = upload(service, sample(11))
        assert info["status"] == "failed" and "最多 10 行" in info["error"]
    finally:
        service.close()


@pytest.mark.parametrize("task", [None, "classification", [], {"id": "unknown"},
    {"id": "numeric_ridge_holdout", "label": "标签", "features": [{}]}])
def test_malformed_task_has_actionable_input_error(service, task):
    config = settings(upload(service))
    config["task"] = task
    with pytest.raises(InputError):
        service.submit(config)


def test_numeric_bounds_preserve_boundary_records_and_enforce_saved_values(service):
    info = upload(service)
    config = {**settings(info), "bounds": [2000, 3199]}
    report = execute(service, config)
    raw = service.download(report["id"], "watermarked.csv").decode()
    values = np.array([float(r[1]) for r in list(csv.reader(io.StringIO(raw)))[1:]])
    assert values.min() >= 2000 and values.max() <= 3199
    assert values[0] == 2000 and values[-1] == 3199
    assert report["detection"]["watermarked"]["payload_ber"] == 0


@pytest.mark.parametrize("host", ["127.0.0.1:18765", "localhost:18765"])
def test_streamed_http_import_download_and_detect_over_forwarded_authority(service, host):
    raw = sample()
    service.limits = Limits(max_bytes=len(raw))
    server = create_server(service, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def request(method, endpoint, data=None):
        c = HTTPConnection("127.0.0.1", server.server_port, timeout=20)
        try:
            c.request(method, endpoint, data, {"Host": host, "Origin": "http://" + host})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()
    try:
        status, response = request("GET", "/api/catalog")
        assert status == 200 and json.loads(response)["max_bytes"] == len(raw)
        status, response = request("POST", "/api/datasets?filename=custom.csv&header=yes", raw)
        assert status == 202
        pending = json.loads(response)
        service.imports[pending["id"]].result(timeout=30)
        status, response = request("GET", "/api/datasets/" + pending["id"])
        info = json.loads(response)
        assert status == 200 and info["status"] == "ready"
        status, response = request("POST", "/api/runs", json.dumps(settings(info)))
        assert status == 202
        run = json.loads(response)
        service.futures[run["id"]].result(timeout=30)
        status, marked = request("GET", f"/api/runs/{run['id']}/files/watermarked.csv")
        assert status == 200
        # The exported representation may be a little larger than the uploaded source.
        service.limits = Limits(max_bytes=len(marked))
        status, response = request("POST", f"/api/runs/{run['id']}/detect", marked)
        assert status == 200 and json.loads(response)["detection"]["payload_ber"] == 0
        assert request("GET", f"/api/runs/{run['id']}/files/source.csv")[1] == raw
        assert request("GET", f"/api/runs/{run['id']}/files/config.json")[0] == 400
        assert not list(service.temporary.iterdir())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
