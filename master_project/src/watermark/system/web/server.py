"""Loopback-only HTTP/JSON adapter for the local single-user prototype."""
from __future__ import annotations

import json
import mimetypes
import re
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .service import InputError, MAX_BYTES, Service

STATIC = Path(__file__).parent / "static"
BODY_TIMEOUT_SECONDS = 20


class RequestError(InputError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def create_server(service: Service, port: int = 8765):
    from .selection_service import SelectionService
    selection_service = SelectionService(service)
    from .purpose_service import PurposeService
    purpose_service = PurposeService(service)
    class Handler(BaseHTTPRequestHandler):
        server_version = "DataMark/0.1"

        def log_message(self, format, *args):
            # Do not log uploaded data or configuration bodies.
            pass

        def _response(self, status, data, content_type="application/json; charset=utf-8", filename=None):
            file_path = data if isinstance(data, Path) else None
            if file_path is None and not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            length = file_path.stat().st_size if file_path else len(data)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            if file_path:
                with file_path.open("rb") as f:
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        self.wfile.write(block)
            else:
                self.wfile.write(data)

        def _length(self, limit):
            if self.headers.get("Transfer-Encoding"):
                raise InputError("不支持分块上传")
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,15}", lengths[0]):
                raise InputError("缺少或无效的上传长度")
            length = int(lengths[0])
            if length == 0:
                raise InputError("请求体为空，请选择含数据的 CSV 或提交完整配置")
            if length > limit:
                raise RequestError(413, f"文件超过上传上限 {limit:,} 字节（{limit // 1024 // 1024} MiB），请先拆分文件")
            return length

        def _body(self):
            length = self._length(MAX_BYTES)
            self.connection.settimeout(BODY_TIMEOUT_SECONDS)
            try:
                data = self.rfile.read(length)
            except TimeoutError as e:
                raise RequestError(408, "上传等待超时，请检查 SSH 转发连接后重新选择文件上传") from e
            if len(data) != length:
                raise InputError("上传未完成")
            return data

        def _file_body(self):
            length = self._length(service.limits.max_bytes)
            self.connection.settimeout(60)
            with tempfile.NamedTemporaryFile(dir=service.temporary, delete=False) as f:
                path = Path(f.name)
                try:
                    remaining = length
                    while remaining:
                        block = self.rfile.read(min(1024 * 1024, remaining))
                        if not block:
                            raise InputError("上传未完成，请重新选择文件")
                        f.write(block)
                        remaining -= len(block)
                except Exception as e:
                    path.unlink(missing_ok=True)
                    if isinstance(e, TimeoutError):
                        raise RequestError(408, "上传等待超时，请检查 SSH 转发连接后重试") from e
                    raise
            return path

        def _guard(self):
            # SSH forwards bytes unchanged: the browser's Host/Origin use the
            # tunnel's local port, which need not equal our listening port.
            hosts = self.headers.get_all("Host", [])
            if len(hosts) != 1:
                return False
            host = hosts[0]
            authority = re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::([0-9]{1,5}))?", host)
            if not authority or (authority[1] is not None and not 1 <= int(authority[1]) <= 65535):
                return False
            # Compare against the browser-facing authority, including its port.
            # An unrelated local origin must not be allowed to submit requests.
            origins = self.headers.get_all("Origin", [])
            if len(origins) > 1 or (origins and origins[0] != "http://" + host):
                return False
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                return False
            return True

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            self._dispatch("POST")

        def _dispatch(self, method):
            try:
                if not self._guard():
                    self._response(403, {"error": "仅允许本地同源访问"})
                    return
                url = urlsplit(self.path)
                path = unquote(url.path)
                parts = path.strip("/").split("/")
                if method == "GET":
                    if path in ("/", "/app.js", "/batch.js", "/research.js", "/selection.js", "/purpose.js", "/purpose-cases.json", "/styles.css"):
                        name = {"/": "index.html", "/app.js": "app.js", "/batch.js": "batch.js", "/research.js": "research.js", "/selection.js": "selection.js", "/purpose.js": "purpose.js", "/purpose-cases.json": "purpose-cases.json", "/styles.css": "styles.css"}[path]
                        content_type = {"index.html": "text/html", "app.js": "text/javascript", "batch.js": "text/javascript", "research.js": "text/javascript", "selection.js": "text/javascript", "purpose.js": "text/javascript", "purpose-cases.json": "application/json", "styles.css": "text/css"}[name]
                        self._response(200, (STATIC / name).read_bytes(), content_type + "; charset=utf-8")
                    elif path == "/api/purpose/catalog":
                        self._response(200, purpose_service.catalog())
                    elif path == "/api/purpose":
                        self._response(200, purpose_service.history())
                    elif len(parts) == 3 and parts[:2] == ["api", "purpose"]:
                        self._response(200, purpose_service.state(parts[2]))
                    elif len(parts) == 4 and parts[:2] == ["api", "purpose"] and parts[3] == "report":
                        self._response(200, purpose_service.report(parts[2]))
                    elif len(parts) >= 5 and parts[:2] == ["api", "purpose"] and parts[3] == "files":
                        name = "/".join(parts[4:])
                        self._response(200, purpose_service.export(parts[2], name),
                                       mimetypes.guess_type(name)[0] or "application/octet-stream", parts[-1])
                    elif len(parts) == 4 and parts[:3] == ["api", "selection", "research-files"]:
                        name = parts[3]
                        self._response(200, selection_service.research_file(name),
                                       "text/csv; charset=utf-8" if name.endswith(".csv") else "application/json; charset=utf-8", name)
                    elif path == "/api/selection/catalog":
                        self._response(200, selection_service.sources())
                    elif path == "/api/selections":
                        self._response(200, selection_service.history())
                    elif len(parts) == 3 and parts[:2] == ["api", "selections"]:
                        self._response(200, selection_service.get(parts[2]))
                    elif len(parts) == 5 and parts[:2] == ["api", "selections"] and parts[3] == "files":
                        name = parts[4]
                        self._response(200, selection_service.export(parts[2], name),
                                       "text/csv; charset=utf-8" if name.endswith(".csv") else "application/json; charset=utf-8", name)
                    elif path == "/api/catalog":
                        self._response(200, service.catalog() if hasattr(service, "catalog") else service.task.catalog())
                    elif path == "/api/datasets":
                        self._response(200, service.datasets())
                    elif len(parts) == 3 and parts[:2] == ["api", "datasets"] and hasattr(service, "dataset"):
                        self._response(200, service.dataset(parts[2]))
                    elif path == "/api/sample.csv":
                        self._response(200, service.task.sample(), "text/csv; charset=utf-8", "online_shoppers_sample.csv")
                    elif path == "/api/runs":
                        self._response(200, service.runs())
                    elif path == "/api/batches":
                        self._response(200, service.batches())
                    elif len(parts) == 3 and parts[:2] == ["api", "batches"]:
                        self._response(200, service.batch(parts[2]))
                    elif len(parts) == 5 and parts[:2] == ["api", "batches"] and parts[3] == "files":
                        name = parts[4]
                        self._response(200, service.batch_export(parts[2], name),
                                       "text/csv; charset=utf-8" if name.endswith(".csv") else "application/json; charset=utf-8", name)
                    elif len(parts) == 7 and parts[:2] == ["api", "batches"] and parts[3] == "evaluations":
                        name = parts[6]
                        self._response(200, service.research_artifact(parts[2], parts[4], parts[5], name),
                                       mimetypes.guess_type(name)[0] or "application/octet-stream", name)
                    elif len(parts) == 3 and parts[:2] == ["api", "runs"]:
                        self._response(200, service.state(parts[2]))
                    elif len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "report":
                        self._response(200, service.report(parts[2]))
                    elif len(parts) == 5 and parts[:2] == ["api", "runs"] and parts[3] == "files":
                        name = parts[4]
                        self._response(200, service.download_path(parts[2], name) if hasattr(service, "download_path") else service.download(parts[2], name),
                                       (mimetypes.guess_type(name)[0] or "application/octet-stream"), name)
                    else:
                        self._response(404, {"error": "页面或接口不存在"})
                else:
                    if path == "/api/datasets":
                        query = {k: v[0] for k, v in parse_qs(url.query).items()}
                        name = query.pop("filename", "data.csv")
                        if hasattr(service, "import_file"):
                            uploaded = self._file_body()
                            try:
                                self._response(202, service.import_file(uploaded, name, query))
                            finally:
                                uploaded.unlink(missing_ok=True)
                        else:
                            self._response(201, service.upload(self._body(), name))
                    elif len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "reimport":
                        self._response(202, service.reimport(parts[2], json.loads(self._body())))
                    elif path == "/api/purpose/preview":
                        self._response(200, purpose_service.preview(json.loads(self._body())))
                    elif path == "/api/purpose":
                        self._response(202, purpose_service.submit(json.loads(self._body())))
                    elif len(parts) == 4 and parts[:2] == ["api", "purpose"] and parts[3] == "verify":
                        if json.loads(self._body()) != {}: raise InputError("核对不接受额外参数")
                        self._response(200, purpose_service.verify(parts[2]))
                    elif len(parts) == 5 and parts[:3] == ["api", "purpose", "examples"] and parts[4] == "import":
                        if json.loads(self._body()) != {}: raise InputError("示例导入不接受额外参数")
                        self._response(202, purpose_service.import_example(parts[3]))
                    elif path == "/api/selection/source":
                        self._response(200, selection_service.inspect(json.loads(self._body())))
                    elif path == "/api/selection/preview":
                        self._response(200, selection_service.preview(json.loads(self._body()))[0])
                    elif path == "/api/selections":
                        self._response(201, selection_service.save(json.loads(self._body())))
                    elif len(parts) == 4 and parts[:2] == ["api", "selections"] and parts[3] == "replay":
                        if json.loads(self._body()) != {}:
                            raise InputError("复算不接受额外参数")
                        self._response(200, selection_service.replay(parts[2]))
                    elif path == "/api/runs":
                        self._response(202, service.submit(json.loads(self._body())))
                    elif path == "/api/batches/preview":
                        self._response(200, service.inspect_batch(json.loads(self._body())))
                    elif path == "/api/batches":
                        self._response(202, service.submit_batch(json.loads(self._body())))
                    elif len(parts) == 4 and parts[:2] == ["api", "examples"] and parts[3] == "import":
                        if json.loads(self._body()) != {}:
                            raise InputError("示例导入不接受自定义参数")
                        self._response(202, service.import_example(parts[2]))
                    elif path == "/api/capacity":
                        self._response(200, service.inspect_capacity(json.loads(self._body())))
                    elif len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "detect":
                        if hasattr(service, "detect_file"):
                            uploaded = self._file_body()
                            try:
                                self._response(200, service.detect_file(parts[2], uploaded))
                            finally:
                                uploaded.unlink(missing_ok=True)
                        else:
                            self._response(200, service.detect_upload(parts[2], self._body()))
                    else:
                        self._response(404, {"error": "接口不存在"})
            except FileNotFoundError:
                self._response(404, {"error": "记录或运行产物不存在"})
            except RequestError as e:
                self._response(e.status, {"error": str(e)})
            except (InputError, ValueError, UnicodeDecodeError) as e:
                self._response(400, {"error": str(e)})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:
                self._response(500, {"error": "服务内部错误，请检查本地运行记录"})

    class LocalServer(ThreadingHTTPServer):
        def server_close(self):
            super().server_close()
            purpose_service.close()
    try:
        return LocalServer(("127.0.0.1", port), Handler)
    except Exception:
        purpose_service.close()
        raise
