"""Actual QIM, frozen model, persistence, and HTTP-flow integration checks."""
import csv
import io
import json
import shutil
import socket
import sys
import threading
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from watermark.system.web.server import create_server
from watermark.system.web.service import ASSETS, InputError, Service, ShopperTask, digest, write_json
from watermark.system.web import qim_text
from watermark.system.web import server as web_server


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr("watermark.system.web.service.secrets.token_bytes", lambda n: b"k" * n)
    instance = Service(tmp_path / "store")
    yield instance
    instance.close()


def config(service, raw=None):
    upload = service.upload(raw or service.task.sample(), "sample.csv")
    return {"dataset_id": upload["id"], "column": "ProductRelated_Duration",
            "strength": 10, "message": "DWM-0001"}


def execute(service, settings=None):
    run = service.submit(settings or config(service))
    service.futures[run["id"]].result(timeout=30)
    assert service.state(run["id"])["status"] == "completed", service.state(run["id"])
    return service.report(run["id"])


def rewritten(raw, edit):
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
    edit(rows)
    out = io.StringIO(newline="")
    csv.writer(out).writerows(rows)
    return out.getvalue().encode("utf-8")


def test_saved_artifact_drives_real_detection_and_paired_classification(service):
    report = execute(service)
    run_id = report["id"]
    marked_bytes = service.download(run_id, "watermarked.csv")
    original = service.task.parse(service.download(run_id, "original.csv"))
    marked = service.task.parse(marked_bytes)
    assert report["artifact_sha256"] == digest(marked_bytes)
    assert report["detection"]["watermarked"]["extracted_text"] == "DWM-0001"
    assert report["detection"]["watermarked"]["payload_ber"] == 0
    assert report["detection"]["watermarked"]["coded_ber"] == 0
    assert report["detection"]["original"]["payload_ber"] > 0
    assert report["detection"]["wrong_key"]["payload_ber"] > 0
    assert report["task"]["original"] == service.task.evaluate(original)[2]
    assert report["task"]["watermarked"] == service.task.evaluate(marked)[2]
    assert report["model"]["trained_in_this_run"] is False
    assert report["distortion"]["protected_columns_unchanged"]
    assert report["distortion"]["max_abs"] <= 10 + 1e-9
    j = original.headers.index("ProductRelated_Duration")
    for left, right in zip(original.rows, marked.rows):
        assert left[:j] == right[:j] and left[j + 1:] == right[j + 1:]
    selected = report["configuration"]["carrier_rows"]
    outside = np.setdiff1d(np.arange(len(original.rows)), selected)
    assert np.array_equal(original.numeric[outside], marked.numeric[outside])
    assert service.detect_upload(run_id, marked_bytes)["detection"]["payload_ber"] == 0
    assert service.detect_upload(run_id, marked_bytes)["same_artifact"]
    assert service.detect_upload(run_id, service.download(run_id, "original.csv"))["detection"]["payload_ber"] > 0


def test_replay_reuses_credentials_and_reproduces_bytes(service):
    first = execute(service)
    second = execute(service, {"source_run_id": first["id"]})
    assert second["id"] != first["id"]
    assert second["artifact_sha256"] == first["artifact_sha256"]
    assert second["task"] == first["task"]
    assert second["detection"] == first["detection"]
    assert len(service.runs()) == 2
    with pytest.raises(InputError, match="不能同时"):
        service.submit({"source_run_id": first["id"], "strength": 20})


def test_changed_engine_rejects_replay_and_detection(service):
    report = execute(service)
    marked = service.download(report["id"], "watermarked.csv")
    service.engine_identity = {**service.engine_identity, "changed_version": "test"}
    with pytest.raises(InputError, match="版本已改变"):
        service.submit({"source_run_id": report["id"]})
    with pytest.raises(InputError, match="版本核验"):
        service.detect_upload(report["id"], marked)


def test_missing_labels_preserves_output_comparison_without_invented_metrics(service):
    def remove_target(rows):
        index = rows[0].index("target")
        for row in rows:
            row.pop(index)
    raw = rewritten(service.task.sample(), remove_target)
    report = execute(service, config(service, raw))
    assert report["task"]["original"] is None
    assert report["task"]["watermarked"] is None
    assert report["task"]["delta"] is None
    assert report["task"]["label_status"] == "not_provided"
    assert isinstance(report["task"]["prediction_changed_count"], int)
    assert b"accuracy,,,,fraction" in service.download(report["id"], "metrics.csv")


@pytest.mark.parametrize("message,repetition", [
    ("A", 3), ("short", 3), ("数据所有者：张三", 3),
    ("水印 UTF-8 🙂\n版权所有", 3), ("English watermark longer than eight characters", 3),
    ("这是一个更长的中文水印。" * 5, 1), ("x" * 200, 1),
])
def test_variable_utf8_payload_roundtrips_through_csv_and_exports(service, message, repetition):
    settings = {**config(service), "message": message, "repetition": repetition}
    report = execute(service, settings)
    d = report["detection"]["watermarked"]
    assert d["extracted_text"] == message
    assert d["payload_hex"] == message.encode("utf-8").hex()
    assert d["payload_bits"] == len(message.encode("utf-8")) * 8
    assert d["payload_bit_errors"] == d["payload_ber"] == d["coded_ber"] == 0
    assert d["crc_pass"] and d["header_valid"] and d["utf8_valid"]
    assert "accepted" not in d
    marked = service.download(report["id"], "watermarked.csv")
    independent = service.detect_upload(report["id"], marked)["detection"]
    assert independent == d
    assert service.download(report["id"], "extracted_watermark.txt").decode("utf-8") == message
    assert service.download(report["id"], "extracted_watermark.bin") == message.encode("utf-8")
    assert b"payload_ber" in service.download(report["id"], "watermark_metrics.csv")
    assert "接受" not in service.download(report["id"], "report.html").decode("utf-8")


def test_capacity_is_actual_utf8_bytes_and_exact_boundary(service):
    settings = config(service)
    for repetition in (3, 1):
        limits = service.inspect_capacity({**settings, "repetition": repetition})
        assert limits["max_payload_bytes"] > 8
        maximum = limits["max_payload_bytes"]
        report = execute(service, {**settings, "message": "x" * maximum, "repetition": repetition})
        assert report["detection"]["watermarked"]["payload_ber"] == 0
        with pytest.raises(InputError, match="容量不足"):
            service.submit({**settings, "message": "x" * (maximum + 1), "repetition": repetition})
    with pytest.raises(InputError, match="UTF-8 字节"):
        service.submit({**settings, "message": "中" * 30})


@pytest.mark.parametrize("message,utf8_valid", [("中文水印", True), ("ASCII test", False)])
def test_corrupted_csv_reports_actual_errors_even_when_text_is_decodable(service, message, utf8_valid):
    report = execute(service, {**config(service), "message": message})
    def corrupt(rows):
        column = rows[0].index(report["configuration"]["column"])
        for i in report["configuration"]["carrier_rows"]:
            rows[i + 1][column] = format(float(rows[i + 1][column]) + report["configuration"]["strength"], ".17g")
    damaged = rewritten(service.download(report["id"], "watermarked.csv"), corrupt)
    result = service.detect_upload(report["id"], damaged)["detection"]
    assert result["payload_ber"] == result["coded_ber"] == 1
    assert result["payload_bit_errors"] == result["payload_bits"]
    assert result["utf8_valid"] is utf8_valid
    assert result["extracted_text"] != message
    if not utf8_valid:
        assert result["extracted_text"] is None
    assert not result["message_matches"]


def test_decoder_does_not_receive_truth_and_ber_excludes_header_crc_and_repetition():
    codec = qim_text.TextQIM()
    payload = b"A"
    meta = qim_text.framing(1, 3)
    key = b"k" * 32
    source = np.linspace(100, 1000, meta["coded_bits"] * 2)
    marked = codec.embed(source, payload, key, 10, 3)
    assignment, _ = codec._maps(len(marked), key, meta)
    # Damage two of the three copies of the last payload bit: A becomes @.
    bit = (qim_text.HEADER_BYTES * 8 + 7) * 3
    marked[(assignment == bit) | (assignment == bit + 1)] += 10
    extracted = codec.extract(marked, key, 10, meta)
    result = qim_text.evaluate_extraction(extracted, payload)
    assert result["extracted_text"] == "@"
    assert result["payload_bit_errors"] == 1 and result["payload_bits"] == 8
    assert result["payload_ber"] == 1 / 8
    assert result["coded_bit_errors"] == 2
    assert result["coded_ber"] == 2 / meta["coded_bits"]
    assert result["frame_bit_errors"] == 1 and not result["crc_pass"]
    other_reference = qim_text.evaluate_extraction(extracted, b"@")
    assert other_reference["extracted_text"] == "@" and other_reference["payload_ber"] == 0
    assert not other_reference["crc_pass"]  # CRC and payload BER have distinct meanings.
    corrected = codec.embed(source, payload, key, 10, 3)
    corrected[assignment == bit] += 10
    correction = qim_text.evaluate_extraction(codec.extract(corrected, key, 10, meta), payload)
    assert correction["payload_ber"] == 0 and correction["coded_bit_errors"] == 1
    assert correction["crc_pass"]


def test_legacy_fixed_length_extraction_remains_available(service):
    values = np.linspace(100, 1000, 512)
    key = b"k" * 32
    marked = service.qim_class("QIM").embed(values, b"DWM-0001", key, {"strength": 10})
    result = service._detect_values(marked, key, 10, "DWM-0001")
    assert result["extracted_text"] == "DWM-0001" and result["payload_ber"] == 0
    assert result["coded_bit_count"] == 240 and result["header_valid"] is None


@pytest.mark.parametrize("field,value", [
    ("strength", 0), ("strength", float("nan")), ("strength", 1e20),
    ("strength", True), ("column", "target"), ("column", "ProductRelated"),
    ("message", ""), ("message", "  \n"), ("message", "\ud800"), ("message", "x" * 4097),
    ("repetition", 2), ("repetition", True),
])
def test_invalid_settings_rejected_before_creating_run(service, field, value):
    settings = config(service)
    settings[field] = value
    with pytest.raises(InputError):
        service.submit(settings)
    assert service.runs() == []


def test_capacity_and_input_corruption_are_explicit(service):
    with pytest.raises(InputError, match="容量不足"):
        service.submit(config(service, service.task.sample(count=100)))
    settings = config(service)
    (service.root / "datasets" / settings["dataset_id"] / "input.csv").write_bytes(b"changed")
    with pytest.raises(InputError, match="改变"):
        service.submit(settings)


@pytest.mark.parametrize("mutation", ["duplicate", "nonfinite", "label", "ragged", "duplicate_id"])
def test_invalid_csv_cannot_enter_evaluation(service, mutation):
    def edit(rows):
        if mutation == "duplicate": rows[0][1] = rows[0][2]
        elif mutation == "nonfinite": rows[1][rows[0].index("PageValues")] = "NaN"
        elif mutation == "label": rows[1][rows[0].index("target")] = "2"
        elif mutation == "ragged": rows[1].pop()
        elif mutation == "duplicate_id": rows[1][0] = rows[2][0]
    with pytest.raises(InputError):
        service.upload(rewritten(service.task.sample(), edit), "invalid.csv")
    assert service.datasets() == []


def test_worker_failure_persists_and_restart_marks_interrupted_jobs(service, monkeypatch):
    def fail(*args):
        raise RuntimeError("模型执行失败测试")
    monkeypatch.setattr(service.task, "evaluate", fail)
    run = service.submit(config(service))
    service.futures[run["id"]].result(timeout=30)
    state = service.state(run["id"])
    assert state["status"] == "failed" and "模型执行失败" in state["error"]
    state["status"] = "running"
    write_json(service.root / "runs" / run["id"] / "state.json", state)
    restarted = Service(service.root)
    try:
        assert restarted.state(run["id"])["stage"] == "interrupted"
    finally:
        restarted.close()


def test_model_change_rejects_silent_reuse(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    for name in ("metadata.json", "model.npz", "prepared.npz"):
        shutil.copyfile(ASSETS / name, assets / name)
    task = ShopperTask(assets)
    (assets / "metadata.json").write_text("{}")
    with pytest.raises(InputError, match="已改变"):
        task.identity()


def test_credential_and_path_downloads_are_not_exposed(service):
    report = execute(service)
    for name in ("config.json", "../../keys/key.bin", "state.json"):
        with pytest.raises(InputError):
            service.download(report["id"], name)
    with pytest.raises(InputError):
        service.state("../../etc/passwd")
    assert (service.root / "keys" / (report["id"] + ".bin")).stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("browser_host", [None, "127.0.0.1:18765", "localhost:18765", "[::1]:18765"])
def test_http_upload_run_download_detect_and_same_origin_boundary(service, browser_host):
    server = create_server(service, port=0)
    browser_host = browser_host or f"127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def request(method, path, body=None, headers=None):
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=20)
        try:
            browser_headers = {"Host": browser_host, "Sec-Fetch-Site": "same-origin"}
            if method == "POST":
                browser_headers["Origin"] = "http://" + browser_host
            browser_headers.update(headers or {})
            connection.request(method, path, body=body, headers=browser_headers)
            response = connection.getresponse()
            return response.status, response.read(), dict(response.getheaders())
        finally:
            connection.close()
    try:
        code, page, _ = request("GET", "/")
        assert code == 200 and "创建实验".encode() in page
        assert request("GET", "/app.js")[0] == 200
        assert request("GET", "/styles.css")[0] == 200
        code, raw, _ = request("GET", "/api/sample.csv")
        assert code == 200
        code, body, _ = request("POST", "/api/datasets?filename=sample.csv", raw)
        assert code == 201
        dataset = json.loads(body)
        settings = {"dataset_id": dataset["id"], "column": "ProductRelated_Duration", "strength": 10}
        code, body, _ = request("POST", "/api/capacity", json.dumps(settings))
        assert code == 200 and json.loads(body)["max_payload_bytes"] >= 18
        code, body, _ = request("POST", "/api/runs", json.dumps(settings))
        assert code == 202
        run = json.loads(body)
        service.futures[run["id"]].result(timeout=30)
        assert request("GET", f"/api/runs/{run['id']}/report")[0] == 200
        code, marked, headers = request("GET", f"/api/runs/{run['id']}/files/watermarked.csv")
        assert code == 200 and "attachment" in headers["Content-Disposition"]
        code, body, _ = request("POST", f"/api/runs/{run['id']}/detect", marked)
        assert code == 200 and json.loads(body)["detection"]["payload_ber"] == 0
        assert request("POST", "/api/runs", b"{", {"Origin": "https://unrelated.example"})[0] == 403
        for host in ("unrelated.example", "127.0.0.1.evil.example:18765", "localhost:65536",
                     "localhost:0", "localhost:abc", "localhost:18765/", "user@localhost:18765"):
            assert request("GET", "/api/catalog", headers={"Host": host})[0] == 403
        assert request("GET", "/api/catalog", headers={"host": browser_host})[0] == 403
        assert request("POST", "/api/runs", b"{", {"origin": "http://" + browser_host})[0] == 403
        for origin in ("null", "http://localhost:1", "http://127.0.0.1:2"):
            assert request("POST", "/api/runs", b"{", {"Origin": origin})[0] == 403
        assert request("GET", "/api/catalog", headers={"Sec-Fetch-Site": "cross-site"})[0] == 403
        assert request("GET", "/../../etc/passwd")[0] == 404
        assert request("POST", "/api/runs", b"[")[0] == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("lengths,body,half_close,status,message", [
    (["0"], b"", False, 400, "请求体为空"),
    (["8388609"], b"", False, 413, "8 MiB"),
    (["-1"], b"", False, 400, "上传长度"),
    (["abc"], b"", False, 400, "上传长度"),
    ([], b"", False, 400, "上传长度"),
    (["1", "2"], b"", False, 400, "上传长度"),
    (["10"], b"x", True, 400, "上传未完成"),
    (["10"], b"x", False, 408, "上传等待超时"),
])
def test_http_upload_transport_errors_are_explicit(service, monkeypatch, lengths, body,
                                                   half_close, status, message):
    monkeypatch.setattr(web_server, "BODY_TIMEOUT_SECONDS", 0.1)
    server = create_server(service, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        connection.putrequest("POST", "/api/datasets?filename=test.csv")
        for value in lengths:
            connection.putheader("Content-Length", value)
        connection.endheaders(body)
        if half_close:
            connection.sock.shutdown(socket.SHUT_WR)
        response = connection.getresponse()
        assert response.status == status
        assert message in json.loads(response.read())["error"]
        assert service.datasets() == []
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_upload_accepts_exact_byte_limit(service, monkeypatch):
    raw = service.task.sample()
    monkeypatch.setattr(web_server, "MAX_BYTES", len(raw))
    server = create_server(service, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        connection.request("POST", "/api/datasets?filename=boundary.csv", raw)
        response = connection.getresponse()
        assert response.status == 201
        assert json.loads(response.read())["filename"] == "boundary.csv"
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
