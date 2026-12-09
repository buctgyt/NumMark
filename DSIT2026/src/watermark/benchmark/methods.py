"""Five explicit wrappers. Detectors never receive the expected message."""
from __future__ import annotations

import hashlib
import hmac
import json

import numpy as np

from .common import Incompatible, legacy

METHODS = {
    "AK": {"literature_id": "N01", "function": "presence", "original_access": False,
           "identity": "AK-table-keyed-LSB-adaptation-v1", "parameters": {"gamma", "xi", "quantum"}},
    "QIM": {"literature_id": "N02", "function": "message", "original_access": False,
            "identity": "existing-ScalarMethod-QIM-64bit-CRC16-repeat3", "parameters": {"strength"}},
    "HGW": {"literature_id": "N09", "function": "message", "original_access": False,
            "identity": "existing-HGW-OISST-restricted", "parameters": {"quantum", "profile"}},
    "TabularMark": {"literature_id": "N15", "function": "presence", "original_access": True,
                    "identity": "existing-TabularMark-numeric-Original-aligned", "parameters": {"p", "nw", "k"}},
    "TAB-DRW": {"literature_id": "N18", "function": "presence", "original_access": False,
                "identity": "TAB-DRW-variable-width-numeric-adaptation-v1", "parameters": {"fraction", "attenuation"}},
}


class Method:
    def __init__(self, name, parameters, dataset, payload_bytes):
        if name not in METHODS:
            raise Incompatible(f"Adapter not connected: {name}")
        self.name, self.p = name, dict(parameters)
        self.capability = METHODS[name]
        unknown = set(parameters) - self.capability["parameters"]
        if unknown:
            raise ValueError(f"Unknown {name} parameters: {sorted(unknown)}")
        # This context contains identities only, never original values/labels.
        self.rows = dataset.metadata["row_ids"].astype(str)
        self.columns = dataset.metadata["column_ids"].astype(str)
        self.context = str(dataset.config["id"])
        self.shape = dataset.values.shape
        self._spectral_cache = {}
        self.information_bits = 0 if self.capability["function"] == "presence" else 8 * payload_bytes
        if name == "QIM":
            if payload_bytes != 8 or dataset.values.size < 240:
                raise Incompatible("Existing QIM requires 64 information bits and >=240 numeric cells")
            if not np.isfinite(self.p["strength"]) or self.p["strength"] <= 0:
                raise ValueError("QIM strength must be positive and finite")
        elif name == "AK":
            if not 1 <= self.p.get("xi", 1) <= 15 or self.p.get("gamma", 1) < 1:
                raise ValueError("Invalid AK xi/gamma")
            self._integers(dataset.values)
        elif name == "HGW":
            if dataset.config.get("domain") != "sst":
                raise Incompatible("Existing HGW implementation is restricted to packed SST [-500,4000]")
            if not payload_bytes or self.p.get("profile", "B") not in ("A", "B"):
                raise ValueError("HGW needs a byte-aligned message and profile A/B")
            q = self._integers(dataset.values)
            if q.min() < -500 or q.max() > 4000:
                raise Incompatible("HGW packed values outside implementation range")
        elif name == "TabularMark":
            if not np.isfinite(self.p["p"]) or self.p["p"] <= 0:
                raise ValueError("TabularMark p must be positive and finite")
            legacy("tabularmark_v3").schedule(dataset.values.size, self.p["nw"], b"0" * 32,
                                              self.context, self.p.get("k", 500))
        elif name == "TAB-DRW":
            if self.shape[0] < 4 or self.shape[1] < 5:
                raise Incompatible("Variable-width TAB-DRW requires >=4 rows and >=5 ordered attributes")
            if not 0 < self.p.get("fraction", .1) <= 1 or not 0 < self.p.get("attenuation", .1) <= 1:
                raise ValueError("TAB-DRW fraction and attenuation must be in (0,1]")

    def _integers(self, x):
        scale = np.asarray(self.p["quantum"], float)
        if np.any(scale <= 0) or not np.isfinite(scale).all():
            raise ValueError("Positive finite quantum required")
        values = x / scale
        if np.max(np.abs(values)) >= 2 ** 52:
            raise Incompatible("Packed integers exceed exact float64 precision")
        if not np.allclose(values, np.rint(values), rtol=0, atol=1e-6):
            raise Incompatible("Integer method needs declared quantum; no implicit input rounding")
        return np.rint(values).astype(np.int64)

    def _ak_cells(self, key):
        for i, row in enumerate(self.rows):
            msg = json.dumps([self.context, row], ensure_ascii=False).encode()
            digest = hmac.new(key, b"AK-table-v1/record/" + msg, hashlib.sha256).digest()
            if int.from_bytes(digest[:8], "big") % self.p.get("gamma", 1):
                continue
            j = int.from_bytes(digest[8:16], "big") % len(self.columns)
            field = hmac.new(key, b"AK-table-v1/field/" + msg + b"/" + self.columns[j].encode(),
                             hashlib.sha256).digest()
            yield i, j, field[0] % self.p.get("xi", 1), field[1] & 1

    def embed(self, x, key, payload):
        if self.name == "AK":
            q = self._integers(x)
            count = 0
            for i, j, bit, expected in self._ak_cells(key):
                q[i, j] = (int(q[i, j]) & ~(1 << bit)) | (expected << bit)
                count += 1
            if not count:
                raise Incompatible("AK selected no records")
            return q * np.asarray(self.p["quantum"]), {}, {"selected_records": count}
        if self.name == "QIM":
            cls = legacy("owb.methods").ScalarMethod
            return cls("QIM").embed(x, payload, key, self.p), {}, {"coded_bits": 240}
        if self.name == "HGW":
            mod = legacy("watermark.hgw_adapter.core")
            q = self._integers(x)
            y, side, diag = mod.embed(q.ravel(), np.arange(q.size), payload, key,
                                      profile=self.p.get("profile", "B"))
            # Legacy metadata's scale_celsius is descriptive. Register the
            # actual quantum used by this invocation separately.
            side["benchmark_quantum"] = float(self.p["quantum"])
            return y.reshape(x.shape) * self.p["quantum"], side, diag
        if self.name == "TabularMark":
            y = legacy("tabularmark_v3").embed(x, self.p["p"], self.p["nw"], key,
                                               self.context, self.p.get("k", 500))
            return y, {}, {"key_cells": self.p["nw"]}
        mod = legacy("watermark.literature_v9")
        y = x.copy()
        diagnostics = []
        for start, stop in self._blocks():
            k = hashlib.sha256(key + str(start).encode()).digest()
            block = x[:, start:stop]
            pattern = mod.spectral_pattern(mod.power_fit(block)[0], k)
            y[:, start:stop], n = mod.spectral_transform(
                block, pattern, self.p.get("fraction", .1), self.p.get("attenuation", .1))
            diagnostics.append({"start": start, "stop": stop, "modified_coefficients": n})
        return y, {}, {"blocks": diagnostics, "adaptation": "5..52 attributes per block; tail <5 unchanged"}

    def _blocks(self):
        for start in range(0, self.shape[1], 52):
            stop = min(start + 52, self.shape[1])
            if stop - start >= 5:
                yield start, stop

    def detect(self, x, key, side, original=None):
        if original is not None and not self.capability["original_access"]:
            raise ValueError("Blind detector cannot receive Original")
        if self.name == "AK":
            q = self._integers(x)
            hits = total = 0
            for i, j, bit, expected in self._ak_cells(key):
                hits += ((int(q[i, j]) >> bit) & 1) == expected
                total += 1
            return {"score": (hits - total / 2) / np.sqrt(total / 4) if total else -1.,
                    "samples": total, "matches": hits, "valid": total > 0}
        if self.name == "QIM":
            r = legacy("owb.methods").ScalarMethod("QIM").detect(x, key, self.p)
            return {"bits": r["decoded_frame_bits"][:64], "coded_bits": r["coded_bits"],
                    "crc": r["crc_pass"], "valid": True}
        if self.name == "HGW":
            q = self._integers(x)
            r = legacy("watermark.hgw_adapter.core").extract(q.ravel(), np.arange(q.size), side, key)
            return {"bits": [-1 if b is None else b for b in r["bits"]], "valid": True}
        if self.name == "TabularMark":
            if original is None:
                raise ValueError("TabularMark requires aligned Original")
            r = legacy("tabularmark_v3").detect(original, x, self.p["p"], self.p["nw"], key,
                                                self.context, self.p.get("k", 500))
            return {"score": r["z"], "samples": r["key_cells"], "valid": True}
        mod = legacy("watermark.literature_v9")
        hits = total = 0
        digest = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        if digest not in self._spectral_cache:
            prepared = []
            for start, stop in self._blocks():
                z = mod.power_fit(x[:, start:stop])[0]
                prepared.append((start, z, np.fft.fft(z, axis=1).imag))
            self._spectral_cache[digest] = prepared
        for start, z, imag in self._spectral_cache[digest]:
            k = hashlib.sha256(key + str(start).encode()).digest()
            pattern = mod.spectral_pattern(z, k)
            v = imag[:, 1:pattern.shape[1] + 1]
            hits += int(np.count_nonzero((v != 0) & ((v > 0) == pattern)))
            total += v.size
        return {"score": hits / total, "samples": total, "valid": True}


def evaluate_claim(decoded, payload):
    """Evaluator-only claim comparison; never passed into a decoder."""
    if "bits" not in decoded:
        return dict(decoded, claim_valid=bool(decoded.get("valid", True)))
    expected = np.unpackbits(np.frombuffer(payload, np.uint8))
    bits = np.asarray(decoded["bits"])
    if bits.shape != expected.shape:
        raise ValueError("Decoded message length does not match declared message")
    accuracy = float(np.mean(bits == expected))
    return dict(decoded, score=accuracy, message_ber=1 - accuracy,
                erased_bits=int(np.count_nonzero(bits < 0)),
                payload_match=bool(np.array_equal(bits, expected)),
                claim_valid=bool(np.array_equal(bits, expected) and decoded.get("crc", True)))
