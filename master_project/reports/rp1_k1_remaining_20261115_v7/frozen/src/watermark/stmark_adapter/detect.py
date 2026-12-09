"""ST-Mark extraction/detection contract adapter; delegates to pinned phase code."""
from __future__ import annotations
from pathlib import Path
import tempfile
import numpy as np
from netCDF4 import Dataset
from ._phase import load_modules


def extract(candidate, metadata: dict, config: dict):
    """Run the pinned ``qim_extract`` through the phase extraction wrapper."""
    _, ext = load_modules(config)
    path = str(Path(candidate))
    label = config.get("label", "stmark_adapter")
    bits = config.get("payload_length", metadata.get("payload_length"))
    # The pinned native phase consumes ascending-latitude grids. The
    # benchmark artifact is stored in canonical descending-latitude PK order;
    # this temporary view changes only coordinate serialization, never the
    # native carrier, voting, or score logic.
    with tempfile.TemporaryDirectory(prefix="stmark_native_view_") as td:
        native_path = Path(td) / "candidate.nc"
        with Dataset(path) as src:
            data = np.asarray(src.variables["sst"][:])
            lat_name = "latitude" if "latitude" in src.variables else "lat"
            lon_name = "longitude" if "longitude" in src.variables else "lon"
            lat = np.asarray(src.variables[lat_name][:])
            lon = np.asarray(src.variables[lon_name][:])
            time = np.asarray(src.variables["time"][:]) if "time" in src.variables else np.arange(data.shape[0])
        if config.get("coordinate_mapping", "").startswith("canonical_descending") and np.all(np.diff(lat) < 0):
            data, lat = data[:, ::-1, :], lat[::-1]
        with Dataset(native_path, "w", format="NETCDF4_CLASSIC") as dst:
            dst.createDimension("time", data.shape[0]); dst.createDimension("lat", data.shape[1]); dst.createDimension("lon", data.shape[2])
            dst.createVariable("time", "f8", ("time",))[:] = time
            dst.createVariable("latitude", "f8", ("lat",))[:] = lat
            dst.createVariable("longitude", "f8", ("lon",))[:] = lon
            dst.createVariable("sst", "f8", ("time", "lat", "lon"), fill_value=np.nan)[:] = data
        return np.asarray(
            __import__("SciWaterBench.reproduction_phase1.stmark_phase1", fromlist=["extract"]).extract(
                ext, str(native_path), metadata["pa"], metadata["pb"], float(metadata["delta"]), int(bits), label,
            ), dtype=np.uint8,
        )


def detect(candidate, key, metadata_or_config):
    """Extract and score against the registered claim, preserving native meaning."""
    del key
    config = metadata_or_config
    bits = extract(candidate, config, config)
    phase = __import__("SciWaterBench.reproduction_phase1.stmark_phase1", fromlist=["score"])
    truth = np.asarray(config["payload_bits"], dtype=np.uint8)
    return {"bits": bits.tolist(), **phase.score(bits, truth)}
