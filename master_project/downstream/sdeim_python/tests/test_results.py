import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


BASE = Path(__file__).resolve().parents[1]
ARTIFACT = BASE / "artifacts/original"
RESULTS = BASE / "results"


def test_cpqr_sensors_exactly_match_official_matlab():
    sensors = np.load(ARTIFACT / "cpqr_sensor_indices.npy")
    official = loadmat(
        BASE / "official_matlab/SST_SDEIM_Data_Code/test_inputs.mat",
        variable_names=["p"],
    )["p"].reshape(-1)[:100].astype(np.int64) - 1
    assert np.array_equal(sensors, official)


def test_actual_optimal_not_worse_than_learned_sdeim():
    linear = json.loads((RESULTS / "linear_baselines.json").read_text())
    rc = json.loads((RESULTS / "rc_baseline.json").read_text())
    lstm = json.loads((RESULTS / "lstm_baseline.json").read_text())
    optimal = linear["optimal_sdeim"]["mean_relative_error"]
    assert optimal <= rc["metrics"]["mean_relative_error"]
    assert optimal <= lstm["metrics"]["mean_relative_error"]


def test_lstm_sequence_contract_and_training_length():
    result = json.loads((RESULTS / "lstm_baseline.json").read_text())
    assert result["input_size"] == 100
    assert result["hidden_size"] == 300
    assert result["output_size"] == 200
    assert result["epochs"] == 300
    assert len(result["training_loss"]) == 300
    assert result["burn_in_weeks"] == 50
    assert result["input_std_replaced_count"] == 0
    assert result["target_std_replaced_count"] == 0

