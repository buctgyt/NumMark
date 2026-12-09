"""Bounded-memory CSV import and immutable numeric cache for the web workspace."""
from __future__ import annotations

import csv
import hashlib
import itertools
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .service import InputError

CHUNK_ROWS = 4096
FOREST_COLUMNS = ["Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
                  "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
                  "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm", "Horizontal_Distance_To_Fire_Points",
                  *[f"Wilderness_Area{i}" for i in range(1, 5)],
                  *[f"Soil_Type{i}" for i in range(1, 41)], "Cover_Type"]


@dataclass(frozen=True)
class Limits:
    max_bytes: int = 256 * 1024 * 1024
    max_rows: int = 1_000_000
    max_columns: int = 128
    max_cells: int = 64_000_000

    def json(self):
        return asdict(self)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def options(body):
    if not isinstance(body, dict):
        raise InputError("解析选项必须为对象")
    result = {"header": body.get("header", "yes"), "encoding": body.get("encoding", "utf-8-sig"),
              "delimiter": body.get("delimiter", ","), "preset": body.get("preset", "")}
    if result["header"] not in ("yes", "no"):
        raise InputError("请选择首行是否为表头")
    if result["encoding"] not in ("utf-8-sig", "gb18030"):
        raise InputError("当前支持 UTF-8 与 GB18030 编码")
    if result["delimiter"] not in (",", ";", "\t"):
        raise InputError("请选择逗号、分号或制表符分隔")
    if result["preset"] not in ("", "forest"):
        raise InputError("未知字段预设")
    return result


def import_warnings(opts, preview, fields):
    """Suggest, never silently remove a possible header from the user's data."""
    if opts.get("header") != "no" or not preview:
        return []
    suspicious = 0
    for value, field in zip(preview[0], fields):
        try:
            float(value)
        except ValueError:
            suspicious += bool(value.strip() and field["non_numeric"] == 1 and field["minimum"] is not None)
    if suspicious >= max(1, len(fields) // 2):
        return [{"code": "possible_header", "message": "首行疑似列名，但当前按无表头导入；这会使数值列被识别为文本。请将首行设置为表头，再点击重新解析，无需重新上传。"}]
    return []


def batches(reader):
    while batch := list(itertools.islice(reader, CHUNK_ROWS)):
        yield batch


def parse_file(source: Path, directory: Path, opts: dict, limits: Limits, progress=lambda n: None):
    """Keep source bytes and canonical text separate; cache numbers on disk, not lists."""
    opts = options(opts)
    size = source.stat().st_size
    if not 0 < size <= limits.max_bytes:
        raise InputError(f"文件为空或超过 {limits.max_bytes // 1024 // 1024} MiB 上限")
    count, preview = 0, []
    try:
        with source.open(encoding=opts["encoding"], newline="") as f, \
                (directory / "input.csv").open("w", encoding="utf-8", newline="") as out, \
                (directory / "numeric.bin").open("wb") as binary:
            reader = csv.reader(f, delimiter=opts["delimiter"], strict=True)
            first = next(reader)
            headers = first if opts["header"] == "yes" else (
                FOREST_COLUMNS.copy() if opts["preset"] == "forest" else
                [f"Column_{i + 1}" for i in range(len(first))])
            if len(headers) != len(first):
                raise InputError("森林无表头预设需要 55 列（54 个特征和最后一列标签）")
            if not headers or len(headers) > limits.max_columns or len(set(headers)) != len(headers):
                raise InputError(f"表头为空、重复或超过 {limits.max_columns} 列")
            if any(not h.strip() or len(h) > 128 or "\x00" in h for h in headers):
                raise InputError("列名不能为空、含空字符或超过 128 字符")
            stats = [{"name": h, "missing": 0, "non_numeric": 0, "nonfinite": 0,
                      "minimum": None, "maximum": None, "integer": True} for h in headers]
            samples = [set() for _ in headers]
            writer = csv.writer(out)
            writer.writerow(headers)
            data = reader if opts["header"] == "yes" else itertools.chain([first], reader)
            for rows in batches(data):
                for offset, row in enumerate(rows):
                    if len(row) != len(headers):
                        raise InputError(f"数据第 {count + offset + 1} 行有 {len(row)} 列，应为 {len(headers)} 列")
                    if any(len(x) > 4096 or "\x00" in x for x in row):
                        raise InputError(f"数据第 {count + offset + 1} 行含空字符或单元格超过 4096 字符")
                count += len(rows)
                if count > limits.max_rows or count * len(headers) > limits.max_cells:
                    raise InputError(f"超过容量限制：最多 {limits.max_rows:,} 行、{limits.max_cells:,} 个单元格")
                if len(preview) < 5:
                    preview.extend(rows[:5 - len(preview)])
                numeric = np.empty((len(rows), len(headers)), dtype=np.float64)
                for j, stat in enumerate(stats):
                    col = [row[j] for row in rows]
                    if len(samples[j]) <= 32:
                        samples[j].update(col[:])
                        if len(samples[j]) > 32:
                            samples[j] = set(sorted(samples[j])[:33])
                    try:
                        values = np.asarray(col, dtype=np.float64)
                    except ValueError:
                        values = np.empty(len(col))
                        for i, value in enumerate(col):
                            try:
                                values[i] = float(value)
                            except ValueError:
                                values[i] = np.nan
                                stat["missing" if not value.strip() else "non_numeric"] += 1
                                continue
                            if not math.isfinite(values[i]):
                                stat["nonfinite"] += 1
                    else:
                        stat["nonfinite"] += int((~np.isfinite(values)).sum())
                    finite = values[np.isfinite(values)]
                    if len(finite):
                        lo, hi = float(finite.min()), float(finite.max())
                        stat["minimum"] = lo if stat["minimum"] is None else min(lo, stat["minimum"])
                        stat["maximum"] = hi if stat["maximum"] is None else max(hi, stat["maximum"])
                        stat["integer"] &= bool(np.equal(finite, np.rint(finite)).all())
                    numeric[:, j] = values
                numeric.tofile(binary)
                writer.writerows(rows)
                progress(min(99, int(100 * f.buffer.tell() / size)))
    except (UnicodeError, csv.Error, StopIteration) as e:
        raise InputError("CSV 无法解析，请检查所选编码、分隔符、引号和表头设置") from e
    if not count:
        raise InputError("CSV 没有数据行")
    for j, stat in enumerate(stats):
        stat["kind"] = ("integer" if stat["integer"] else "number") if (
            stat["minimum"] is not None and not stat["non_numeric"] and not stat["nonfinite"]) else "text"
        stat["binary"] = stat["kind"] == "integer" and stat["minimum"] >= 0 and stat["maximum"] <= 1
        stat["examples"] = sorted(samples[j])[:5]
    return {"rows": count, "columns": headers, "fields": stats, "preview": preview,
            "warnings": import_warnings(opts, preview, stats),
            "source_bytes": size, "source_sha256": file_hash(source),
            "sha256": file_hash(directory / "input.csv"), "numeric_sha256": file_hash(directory / "numeric.bin"),
            "import_options": opts, "representation": "UTF-8 comma CSV with header; cell text preserved",
            "unknown_category_counts": {}, "has_labels": False}


def matrix(directory, info):
    return np.memmap(Path(directory) / "numeric.bin", mode="r", dtype=np.float64,
                     shape=(info["rows"], len(info["columns"])))


def read_column(path, column, rows, headers):
    values = np.empty(rows)
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f, strict=True)
            actual = next(reader)
            if actual != headers:
                raise InputError("核验文件表头或列顺序与该运行不一致；请使用系统导出的 CSV")
            j, n = headers.index(column), 0
            for row in reader:
                if n >= rows or len(row) != len(headers):
                    raise InputError("核验文件行数或列数与该运行不一致")
                values[n] = float(row[j])
                n += 1
            if n != rows or not np.isfinite(values).all():
                raise InputError("核验文件行数不一致或水印列含无效数值")
    except (ValueError, csv.Error, UnicodeError, StopIteration) as e:
        if isinstance(e, InputError):
            raise
        raise InputError("核验 CSV 无法解析，请保留导出文件的 UTF-8 编码、行列及数值格式") from e
    return values
