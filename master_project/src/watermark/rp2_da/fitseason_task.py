"""Fit-only teachers and task quadratic forms for RP2-A.

This module is deliberately separate from the historical full-Train RP2
implementation.  It accepts only the frozen RP1 Original fit matrix and the
fit-only Option-A basis.  The teacher files contain a native float32 state for
the training recurrence and a frozen float64 copy for the analytic tangent
recurrence used by the objective.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import scipy.linalg as la


ROOT = Path("/home/gaoyutao/OISSTv2")
FIT_STOP = 1253
N = 44_219
K = 300
R = 100
TARGET = K - R
TEACHER_SEEDS = (90, 91, 92, 93, 94)
EPOCHS = 300
SOURCE_SHA256 = "84c6f30113765d867aaf6af1a6f05d6e551c235a56bbfdc0c4b6719ed53677d5"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


@dataclass(frozen=True)
class FitOnlyInputs:
    """Arrays needed by teacher fitting and tangent propagation."""

    basis_dir: Path
    source_path: Path
    x_fit: np.ndarray
    u: np.ndarray
    sigma: np.ndarray
    v_fit: np.ndarray
    sensors: np.ndarray
    b_pseudoinverse: np.ndarray
    z_kernel: np.ndarray
    sensor_observations: np.ndarray
    kernel_targets: np.ndarray
    input_mean: np.ndarray
    input_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray
    manifest_sha256: str

    @property
    def m(self) -> int:
        return int(self.x_fit.shape[1])


def _require_finite(name: str, value: np.ndarray) -> None:
    if value.dtype != np.float64 or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite float64")


def validate_fit_only_basis(
    basis_dir: Path,
    source_path: Path,
    *,
    expected_source_sha256: str = SOURCE_SHA256,
) -> FitOnlyInputs:
    """Load and validate the fit-only contract, failing closed on leakage.

    CPQR is intentionally recomputed from ``U[:, :100].T``: this is the
    canonical RP1 S-DEIM rule.  A previous prototype selected pivots from all
    300 modes, so accepting only the recomputed rule prevents a silent change
    in the sensor map.
    """
    basis_dir, source_path = Path(basis_dir), Path(source_path)
    for path in (basis_dir, source_path):
        if any(part.is_symlink() for part in (path, *path.parents)):
            raise ValueError("Symlinked fit-only dependencies are forbidden")
    basis_dir, source_path = basis_dir.resolve(), source_path.resolve()
    manifest_path = basis_dir / "fit_only_basis_manifest.json"
    if not manifest_path.is_file() or not source_path.is_file():
        raise FileNotFoundError("fit-only basis manifest or Original train matrix is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "FIT_ONLY_BASIS_READY" or manifest.get("test_access") is not False:
        raise ValueError("fit-only basis is not ready or declares Test access")
    if manifest.get("fit_indices") != [0, FIT_STOP]:
        raise ValueError("fit-only basis scope is not [0,1253)")
    if sha256(source_path) != expected_source_sha256:
        raise ValueError("Original train_anomalies source hash does not match the frozen RP1 source")
    source_record = manifest.get("source_files", {}).get("train_anomalies.npy", {})
    if source_record.get("sha256") != expected_source_sha256:
        raise ValueError("basis manifest is not bound to the frozen Original fit matrix")

    def load(name: str) -> np.ndarray:
        path = basis_dir / f"{name}.npy"
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(path)
        record = manifest.get("files", {}).get(f"{name}.npy", {})
        if sha256(path) != record.get("sha256"):
            raise ValueError(f"basis file hash mismatch: {name}.npy")
        value = np.load(path, allow_pickle=False)
        return np.asarray(value)

    x = np.load(source_path, mmap_mode="r", allow_pickle=False)
    if x.shape != (N, FIT_STOP) or x.dtype != np.float64:
        raise ValueError(f"Original train_anomalies must have shape ({N},{FIT_STOP}) float64")
    u = load("U300")
    sigma = load("Sigma300")
    v = load("V_fit")
    sensors = load("sensor_indices")
    if not np.issubdtype(sensors.dtype, np.integer):
        raise ValueError("sensor indices must be integers")
    sensors = sensors.astype(np.int64, copy=False)
    bp = load("B_pseudoinverse")
    z = load("Z")
    sensor_obs = load("train_sensor_observations")
    targets = load("train_kernel_targets")
    input_mean, input_std = load("input_mean"), load("input_std")
    target_mean, target_std = load("target_mean"), load("target_std")
    if u.shape != (N, K) or sigma.shape != (K,) or v.shape != (FIT_STOP, K):
        raise ValueError("fit POD dimensions are inconsistent")
    for name, value in (("U300", u), ("Sigma300", sigma), ("V_fit", v),
                        ("B_pseudoinverse", bp), ("Z", z), ("sensor_observations", sensor_obs),
                        ("kernel_targets", targets), ("input_mean", input_mean),
                        ("input_std", input_std), ("target_mean", target_mean),
                        ("target_std", target_std)):
        _require_finite(name, value)
    if bp.shape != (K, R) or z.shape != (K, TARGET):
        raise ValueError("kernel map dimensions are inconsistent")
    if sensors.shape != (R,) or np.unique(sensors).size != R or np.any((sensors < 0) | (sensors >= N)):
        raise ValueError("sensor map must contain 100 distinct valid rows")
    if sensor_obs.shape != (R, FIT_STOP) or targets.shape != (TARGET, FIT_STOP):
        raise ValueError("teacher training arrays have unexpected dimensions")
    if input_mean.shape != (R,) or input_std.shape != (R,) or target_mean.shape != (TARGET,) or target_std.shape != (TARGET,):
        raise ValueError("normalizer dimensions are inconsistent")
    if np.any(input_std <= 0) or np.any(target_std <= 0):
        raise ValueError("normalizer standard deviations must be positive")
    if la.norm(u.T @ u - np.eye(K), ord=2) > 2e-8:
        raise ValueError("U300 is not orthonormal")
    if la.norm(v.T @ v - np.eye(K), ord=2) > 2e-8:
        raise ValueError("V_fit is not orthonormal")

    # Canonical RP1 sensor placement: only the first r POD modes enter CPQR.
    _, _, pivots = la.qr(u[:, :R].T, mode="economic", pivoting=True, check_finite=True)
    expected_sensors = np.asarray(pivots[:R], dtype=np.int64)
    if not np.array_equal(sensors, expected_sensors):
        raise ValueError("CPQR mismatch: basis was not built from U300[:, :100].T")
    if not np.array_equal(sensor_obs, np.asarray(x[sensors])):
        raise ValueError("sensor observations do not equal the Original fit matrix")
    b = u[sensors]
    if not np.allclose(bp, la.pinv(b), rtol=1e-10, atol=1e-10):
        raise ValueError("B pseudoinverse is inconsistent with the sensor map")
    if max(la.norm(b @ z, 2), la.norm(z.T @ z - np.eye(TARGET), 2)) > 1e-10:
        raise ValueError("Z does not form an orthonormal kernel of the sensor map")
    coefficients = u.T @ np.asarray(x)
    if not np.allclose(targets, z.T @ coefficients, rtol=0, atol=2e-10):
        raise ValueError("kernel targets are not derived from the fit-only POD coefficients")
    # Check the coupled triplet without constructing another full SST field.
    # Native RP1 GESDD signs are intentionally retained by the revised basis.
    triplet_error = la.norm(coefficients - sigma[:, None] * v.T, "fro") / la.norm(sigma)
    if not np.isfinite(triplet_error) or triplet_error > 1e-10:
        raise ValueError("fit POD triplet is inconsistent")
    for values, mean, std in ((sensor_obs, input_mean, input_std), (targets, target_mean, target_std)):
        expected_std = values.std(axis=1, ddof=1)
        replace = (~np.isfinite(expected_std)) | (expected_std <= np.finfo(np.float64).eps)
        expected_std[replace] = 1.
        if not (np.allclose(mean, values.mean(axis=1), rtol=0, atol=1e-12)
                and np.allclose(std, expected_std, rtol=1e-12, atol=1e-12)):
            raise ValueError("normalization does not use the complete fit period with ddof=1")
    return FitOnlyInputs(
        basis_dir, source_path, np.asarray(x), u, sigma, v, sensors, bp, z,
        sensor_obs, targets, input_mean, input_std, target_mean, target_std,
        sha256(manifest_path),
    )


def _seed_everything(seed: int, torch: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_teacher(
    inputs: FitOnlyInputs,
    seed: int,
    output_dir: Path,
    *,
    device: str = "cuda:0",
    epochs: int = EPOCHS,
    verbose_every: int = 50,
) -> dict[str, Any]:
    """Fit one registered teacher; production execution requires CUDA."""
    if seed not in TEACHER_SEEDS:
        raise ValueError(f"unregistered teacher seed {seed}")
    if epochs != EPOCHS:
        raise ValueError("RP2-A production teacher fitting requires exactly 300 epochs")
    if not str(device).startswith("cuda"):
        raise RuntimeError("RP2-A teacher fitting has no CPU production fallback")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG to :4096:8 or :16:8 before initializing CUDA")
    import torch
    from downstream.sdeim_python.src.sdeim.lstm import KernelLSTM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; teacher training is blocked")
    checkpoint = Path(output_dir) / f"teacher_{seed}.pt"
    if checkpoint.exists():
        raise FileExistsError(f"Refusing to overwrite an existing frozen teacher: {checkpoint}")
    _seed_everything(seed, torch)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(device)
    model = KernelLSTM(R, K, TARGET).to(device=dev, dtype=torch.float32)
    weights, biases = [], []
    for name, parameter in model.named_parameters():
        (biases if "bias" in name else weights).append(parameter)
    optimizer = torch.optim.Adam([
        {"params": weights, "weight_decay": 1e-4}, {"params": biases, "weight_decay": 0.0},
    ], lr=.01, betas=(.9, .999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=.1)
    x_norm = (inputs.sensor_observations - inputs.input_mean[:, None]) / inputs.input_std[:, None]
    y_norm = (inputs.kernel_targets - inputs.target_mean[:, None]) / inputs.target_std[:, None]
    x_t = torch.from_numpy(x_norm.T.astype(np.float32, copy=False))[None].to(dev)
    y_t = torch.from_numpy(y_norm.T.astype(np.float32, copy=False))[None].to(dev)
    losses, rates = [], []
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        prediction, _ = model(x_t, None)
        loss = torch.nn.functional.mse_loss(prediction, y_t, reduction="mean")
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"teacher {seed} produced nonfinite loss")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        rates.append(float(optimizer.param_groups[0]["lr"]))
        scheduler.step()
        if verbose_every and (epoch == 0 or (epoch + 1) % verbose_every == 0):
            print(f"teacher={seed} epoch={epoch + 1}/{epochs} loss={losses[-1]:.9g}", flush=True)
    model.eval().requires_grad_(False)
    native = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    analysis = {name: value.to(dtype=torch.float64) for name, value in native.items()}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / f"teacher_{seed}.pt"
    metadata: dict[str, Any] = {
        "teacher_id": f"teacher_{seed}", "seed": seed, "seed_role": "fixed_teacher",
        "scope": [0, FIT_STOP], "fit_indices": [0, FIT_STOP], "epochs": epochs, "architecture": [R, K, TARGET],
        "optimizer": "Adam", "learning_rate": .01, "weight_decay_weights_only": 1e-4,
        "drop_period": 50, "drop_factor": .1, "recurrent_initialization": "zeros_each_full_sequence",
        "training_dtype": "float32", "frozen_analysis_dtype": "float64", "frozen": True,
        "requires_grad": False, "training_mode_after_fit": False, "watermarked_retraining": False,
        "test_access": False, "basis_manifest_sha256": inputs.manifest_sha256,
        "source_train_anomalies_sha256": sha256(inputs.source_path), "native_device": str(dev),
        "training_losses": losses, "learning_rates": rates, "JVP_computed": False,
        "runtime": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version(), "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                    "device_name": torch.cuda.get_device_name(dev), "deterministic_algorithms": True,
                    "matmul_allow_tf32": False, "cudnn_allow_tf32": False},
    }
    with checkpoint.open("xb") as handle:
        torch.save({"native_state_dict": native, "frozen_float64_state_dict": analysis, "metadata": metadata}, handle)
    metadata["checkpoint"] = checkpoint.name
    metadata["checkpoint_sha256"] = sha256(checkpoint)
    return metadata


def prepare_teachers(
    basis_dir: Path,
    source_path: Path,
    output_dir: Path,
    *,
    seeds: tuple[int, ...] = TEACHER_SEEDS,
    device: str = "cuda:0",
    check_only: bool = False,
    epochs: int = EPOCHS,
    verbose_every: int = 50,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Validate provenance and optionally train the five fixed teachers."""
    if not seeds or len(set(seeds)) != len(seeds) or any(seed not in TEACHER_SEEDS for seed in seeds):
        raise ValueError("seeds must be a nonempty unique subset of registered teacher seeds")
    if epochs != EPOCHS:
        raise ValueError("RP2-A production teacher fitting requires exactly 300 epochs")
    inputs = validate_fit_only_basis(basis_dir, source_path)
    report: dict[str, Any] = {
        "status": "FIT_ONLY_TEACHER_INPUTS_VALIDATED" if check_only else "IN_PROGRESS",
        "fit_indices": [0, FIT_STOP], "test_access": False, "seeds": list(seeds),
        "basis_manifest_sha256": inputs.manifest_sha256,
        "source_train_anomalies_sha256": sha256(inputs.source_path), "teacher_count": 0,
        "production_device": device, "cpu_fallback": False,
    }
    if check_only:
        return report
    rows = []
    for seed in seeds:
        rows.append(train_teacher(inputs, seed, output_dir, device=device, epochs=epochs, verbose_every=verbose_every))
        report.update(teacher_count=len(rows), teachers=rows)
        if progress:
            progress(report)
    complete = tuple(seeds) == TEACHER_SEEDS and len(rows) == len(TEACHER_SEEDS)
    report.update(status="FIT_ONLY_TEACHERS_READY" if complete else "FIT_ONLY_TEACHERS_PARTIAL")
    return report


def task_grams(
    prep: Path | FitOnlyInputs,
    sensor_response: np.ndarray,
    inverse_energy_factor: np.ndarray,
    *,
    teacher_dir: Path | None = None,
    device: str = "cuda:0",
    progress: Callable[[Mapping[str, Any]], None] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compute dimension-general Y/Q and *per-teacher* J quadratic forms.

    ``sensor_response`` is ``(r, M_fit, d)`` and maps coefficient directions to
    sensor perturbations.  The physical functional includes the direct
    ``B^+ Δ_sensor`` term and the denormalized kernel output passed through the
    exact POD metric ``U.T @ U``.  No teacher average is used for ``G_J``:
    the return value has shape ``(5,d,d)`` so an epigraph solver can enforce
    the worst teacher explicitly.
    """
    import torch
    from downstream.sdeim_python.src.sdeim.lstm import KernelLSTM

    inputs = prep if isinstance(prep, FitOnlyInputs) else validate_fit_only_basis(
        Path(prep), ROOT / "results/rp1_confirmation_v2/sdeim/original/train_anomalies.npy")
    teacher_dir = Path(teacher_dir) if teacher_dir is not None else inputs.basis_dir
    response = np.asarray(sensor_response)
    inverse = np.asarray(inverse_energy_factor)
    if response.dtype != np.float64 or response.shape[0] != R or response.shape[1] != inputs.m:
        raise ValueError(f"sensor_response must be float64 with shape ({R},{inputs.m},d)")
    d = response.shape[2]
    if inverse.shape != (d, d) or inverse.dtype != np.float64:
        raise ValueError("inverse energy factor must be a float64 d-by-d matrix")
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("RP2-A task Gram production requires CUDA")
    dev = torch.device(device)
    tensor = lambda value: torch.as_tensor(value, dtype=torch.float64, device=dev)
    H = tensor(response) @ tensor(inverse)
    H = H.permute(1, 0, 2).contiguous()  # M,r,d
    std = tensor(inputs.input_std)
    normalized_H = H / std[None, :, None]
    inp = (tensor(inputs.sensor_observations.T) - tensor(inputs.input_mean)) / std
    gy = torch.einsum("mrd,mre->de", normalized_H, normalized_H) / (R * inputs.m)
    U = tensor(inputs.u)
    metric = tensor(inputs.b_pseudoinverse).T @ (U.T @ U) @ tensor(inputs.b_pseudoinverse)
    xenergy = float(np.einsum("ij,ij->", inputs.x_fit, inputs.x_fit))
    gq = torch.einsum("mri,rs,msj->ij", H, metric, H) / xenergy
    all_gj = []
    reports = []
    for seed in TEACHER_SEEDS:
        saved = torch.load(teacher_dir / f"teacher_{seed}.pt", map_location="cpu", weights_only=True)
        meta = saved.get("metadata", {})
        if not (meta.get("frozen") is True and meta.get("scope") == [0, FIT_STOP]
                and meta.get("seed") == seed and meta.get("test_access") is False
                and meta.get("basis_manifest_sha256") == inputs.manifest_sha256):
            raise ValueError(f"teacher_{seed} provenance does not match fit-only basis")
        state = {k: value.to(device=dev, dtype=torch.float64) for k, value in saved["frozen_float64_state_dict"].items()}
        model = KernelLSTM(R, K, TARGET).to(device=dev, dtype=torch.float64)
        model.load_state_dict(state)
        model.eval().requires_grad_(False)
        wi, wh = state["lstm.weight_ih_l0"], state["lstm.weight_hh_l0"]
        bias = state["lstm.bias_ih_l0"] + state["lstm.bias_hh_l0"]
        fc, fcb = state["fc.weight"], state["fc.bias"]
        hidden = torch.zeros(K, dtype=torch.float64, device=dev)
        cell = torch.zeros_like(hidden)
        dh = torch.zeros((K, d), dtype=torch.float64, device=dev)
        dc = torch.zeros_like(dh)
        gj = torch.zeros((d, d), dtype=torch.float64, device=dev)
        probe = torch.arange(d, dtype=torch.float64, device=dev) % 13 - 6
        probe = probe / torch.linalg.vector_norm(probe)
        probe_input = torch.einsum("mrd,d->mr", normalized_H, probe)
        primal = torch.empty((inputs.m, TARGET), dtype=torch.float64, device=dev)
        probe_jvp = torch.empty_like(primal)
        input_base = inp @ wi.T + bias
        # The complete physical perturbation functional is evaluated for every
        # week before summing the outer products; B+ and denormalized Z are both
        # included in physical_coeff.
        for t in range(inputs.m):
            pre = input_base[t] + wh @ hidden
            i, f, g, o = pre.chunk(4)
            i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
            di, df, dg, do = (wi @ normalized_H[t] + wh @ dh).chunk(4, dim=0)
            di = (i * (1 - i))[:, None] * di
            df = (f * (1 - f))[:, None] * df
            dg = (1 - g * g)[:, None] * dg
            do = (o * (1 - o))[:, None] * do
            dc = f[:, None] * dc + cell[:, None] * df + g[:, None] * di + i[:, None] * dg
            cell = f * cell + i * g
            tc = cell.tanh()
            dh = tc[:, None] * do + (o * (1 - tc * tc))[:, None] * dc
            hidden = o * tc
            dout = fc @ dh
            primal[t] = fc @ hidden + fcb
            probe_jvp[t] = dout @ probe
            physical_coeff = tensor(inputs.b_pseudoinverse) @ H[t] + tensor(inputs.z_kernel) @ (tensor(inputs.target_std)[:, None] * dout)
            gj = gj + physical_coeff.T @ (tensor(U.T @ U) @ physical_coeff)
        gj = gj / xenergy
        with torch.no_grad(), torch.backends.cudnn.flags(enabled=False):
            reference = model(inp[None])[0][0]
            eps = 1e-4
            plus = model((inp + eps * probe_input)[None])[0][0]
            minus = model((inp - eps * probe_input)[None])[0][0]
        forward_error = float(torch.max(torch.abs(primal - reference)).detach().cpu())
        finite_diff = (plus - minus) / (2 * eps)
        jvp_error = float((torch.linalg.vector_norm(finite_diff - probe_jvp)
                           / torch.linalg.vector_norm(probe_jvp)).detach().cpu())
        if forward_error > 1e-10 or jvp_error > 2e-4:
            raise ValueError(f"teacher {seed} analytic recurrence/JVP validation failed")
        all_gj.append(((gj + gj.T) / 2).detach().cpu().numpy())
        report = {"teacher_seed": seed, "gram_trace": float(torch.trace(gj).detach().cpu()),
                  "dtype": "float64", "physical_functional": "Bplus_sensor_plus_Z_denormalized_LSTM_output",
                  "teacher_average": False, "fit_scope": [0, FIT_STOP],
                  "forward_max_absolute_error": forward_error,
                  "JVP_central_difference_relative_error": jvp_error,
                  "JVP_method": "analytic LSTM tangent recurrence; finite difference validation only"}
        reports.append(report)
        if progress:
            progress(report)
        del model
    grams = {"Y": ((gy + gy.T) / 2).detach().cpu().numpy(),
             "Q": ((gq + gq.T) / 2).detach().cpu().numpy(),
             "J": np.stack(all_gj, axis=0)}
    return grams, {"status": "PASS", "teacher_seeds": list(TEACHER_SEEDS),
                   "teacher_average": False, "fit_scope": [0, FIT_STOP],
                   "x_fit_energy": xenergy, "dimensions": {"M": inputs.m, "d": d}}


__all__ = ["FitOnlyInputs", "validate_fit_only_basis", "prepare_teachers", "train_teacher", "task_grams", "TEACHER_SEEDS"]
