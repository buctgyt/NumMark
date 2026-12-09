"""NetCDF writer preserving coordinates while storing V2 SST in float64."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import netCDF4
import numpy as np


def _copy_attrs(source: Any, destination: Any, excluded: set[str] | None = None) -> None:
    excluded = excluded or set()
    for name in source.ncattrs():
        if name not in excluded and name != "_FillValue":
            destination.setncattr(name, source.getncattr(name))


def write_v2_candidate(source_path: str | Path, destination_path: str | Path,
                       ocean_indices: np.ndarray, watermarked_ocean: np.ndarray,
                       sst_name: str = "sst", compression_level: int = 4) -> None:
    destination = Path(destination_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    excluded = {
        "scale_factor", "add_offset", "missing_value", "valid_range",
        "unpacked_valid_range", "actual_range", "precision",
        "least_significant_digit",
    }
    with netCDF4.Dataset(source_path) as source, netCDF4.Dataset(
        destination, "w", format="NETCDF4_CLASSIC"
    ) as output:
        _copy_attrs(source, output)
        for name, dimension in source.dimensions.items():
            output.createDimension(name, None if dimension.isunlimited() else len(dimension))
        for name, variable in source.variables.items():
            if name == sst_name:
                out = output.createVariable(
                    name, "f8", variable.dimensions, fill_value=np.float64(np.nan),
                    zlib=True, complevel=compression_level, shuffle=True,
                    chunksizes=(1, len(source.dimensions["lat"]), len(source.dimensions["lon"])),
                )
                _copy_attrs(variable, out, excluded)
                out.setncattr("valid_min", np.float64(-5.0))
                out.setncattr("valid_max", np.float64(40.0))
                n_space = variable.shape[1] * variable.shape[2]
                for time_index in range(variable.shape[0]):
                    full = np.asarray(variable[time_index], dtype=np.float64).reshape(n_space)
                    full[ocean_indices] = watermarked_ocean[:, time_index]
                    out[time_index] = full.reshape(variable.shape[1:])
            else:
                fill = variable.getncattr("_FillValue") if "_FillValue" in variable.ncattrs() else None
                kwargs = {"zlib": True, "complevel": compression_level, "shuffle": True} if variable.ndim >= 2 else {}
                out = output.createVariable(name, variable.dtype, variable.dimensions, fill_value=fill, **kwargs)
                _copy_attrs(variable, out)
                variable.set_auto_maskandscale(False)
                out.set_auto_maskandscale(False)
                out[:] = variable[:]
