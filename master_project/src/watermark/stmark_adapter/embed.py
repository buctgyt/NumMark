"""ST-Mark embedding contract adapter; delegates to pinned phase code."""
from __future__ import annotations
import numpy as np
from ._phase import load_modules


def embed(input_data, config: dict, key=None):
    """Embed using the pinned ``qim_embed`` implementation.

    ``input_data`` is a mapping with ``data``, ``lon``, ``lat``, and ``mask``.
    ``config`` supplies the registered carrier points, Pa/Pb, payload bits and
    delta. ``key`` is accepted for the uniform adapter signature; native ST-Mark
    uses the registered mark/reference side information rather than a secret key.
    """
    del key
    emb, _ = load_modules(config)
    data = np.asarray(input_data["data"])
    host_mask = np.asarray(input_data["mask"], dtype=bool)
    if host_mask.shape != data.shape[-2:]:
        raise ValueError("ST-Mark host mask must match spatial data shape")
    points = config["carrier_points"]
    for point in points:
        indices = tuple(point["indices"])
        if len(indices) != 2 or not bool(host_mask[indices]):
            raise ValueError("ST-Mark carrier point falls outside locked ocean mask")
    pa, pb = np.asarray(config["pa"], dtype=float), np.asarray(config["pb"], dtype=float)
    payload_bits = np.asarray(config["payload_bits"], dtype=np.uint8)
    delta = float(config["delta"])
    output_csv = str(config.get("embedding_log", "stmark_embedding.csv"))
    watermarked = emb.qim_embed(
        data, np.asarray(input_data["lon"]), np.asarray(input_data["lat"]),
        None, points, pa, pb, payload_bits, delta, output_csv,
    )
    metadata = {
        "adapter": "stmark_adapter_v1.24.2",
        "phase_source": "SciWaterBench/reproduction_phase1/stmark_phase1.py",
        "phase_commit": config["phase_commit"],
        "delta": delta,
        "payload_length": int(len(payload_bits)),
        "pa": pa.tolist(),
        "pb": pb.tolist(),
        "threshold_source": config["threshold_source"],
        "key_identifier": config.get("key_identifier", "native-reference-claim"),
    }
    return watermarked, metadata
