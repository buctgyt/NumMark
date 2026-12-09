"""PyTorch sequence-to-sequence counterpart of the official MATLAB LSTM."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class Normalization:
    mean: np.ndarray
    std: np.ndarray
    replaced_std_count: int


def fit_normalization(features_by_time: np.ndarray, ddof: int = 1) -> Normalization:
    values = np.asarray(features_by_time, dtype=np.float64)
    mean = values.mean(axis=1)
    std = values.std(axis=1, ddof=ddof)
    threshold = np.finfo(np.float64).eps
    replace = (~np.isfinite(std)) | (std <= threshold)
    std = std.copy()
    std[replace] = 1.0
    return Normalization(mean, std, int(replace.sum()))


def normalize(values: np.ndarray, statistics: Normalization) -> np.ndarray:
    return (np.asarray(values) - statistics.mean[:, None]) / statistics.std[:, None]


def denormalize(values: np.ndarray, statistics: Normalization) -> np.ndarray:
    return np.asarray(values) * statistics.std[:, None] + statistics.mean[:, None]


class KernelLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        self.reset_matlab_style_parameters()

    def reset_matlab_style_parameters(self) -> None:
        # MATLAB defaults: Glorot-normal input weights, one full orthogonal
        # recurrent matrix, unit forget-gate bias, Glorot-normal FC weights.
        nn.init.xavier_normal_(self.lstm.weight_ih_l0)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)
        nn.init.zeros_(self.lstm.bias_ih_l0)
        nn.init.zeros_(self.lstm.bias_hh_l0)
        hidden = self.lstm.hidden_size
        with torch.no_grad():
            self.lstm.bias_ih_l0[hidden:2 * hidden].fill_(1.0)
        nn.init.xavier_normal_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, inputs: torch.Tensor, state=None):
        sequence, state = self.lstm(inputs, state)
        return self.fc(sequence), state


def train_lstm_sequence(
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    hidden_size: int,
    epochs: int,
    learning_rate: float,
    drop_period: int,
    drop_factor: float,
    weight_decay: float,
    seed: int,
    threads: int = 32,
    verbose_every: int = 10,
):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = KernelLSTM(train_inputs.shape[0], hidden_size, train_targets.shape[0]).to("cpu")
    weight_parameters = []
    bias_parameters = []
    for name, parameter in model.named_parameters():
        (bias_parameters if "bias" in name else weight_parameters).append(parameter)
    optimizer = torch.optim.Adam(
        [
            {"params": weight_parameters, "weight_decay": weight_decay},
            {"params": bias_parameters, "weight_decay": 0.0},
        ],
        lr=learning_rate, betas=(0.9, 0.999), eps=1e-8,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=drop_period, gamma=drop_factor)
    criterion = nn.MSELoss(reduction="mean")
    x = torch.from_numpy(train_inputs.T.astype(np.float32, copy=False))[None, :, :]
    y = torch.from_numpy(train_targets.T.astype(np.float32, copy=False))[None, :, :]
    losses: list[float] = []
    learning_rates: list[float] = []
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        prediction, _ = model(x)
        loss = criterion(prediction, y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        learning_rates.append(float(optimizer.param_groups[0]["lr"]))
        scheduler.step()
        if verbose_every and ((epoch + 1) % verbose_every == 0 or epoch == 0):
            print(f"epoch={epoch + 1}/{epochs} loss={losses[-1]:.9g} lr={learning_rates[-1]:.9g}", flush=True)
    return model, losses, learning_rates


@torch.no_grad()
def predict_with_burn_in(model: KernelLSTM, burn_in_inputs: np.ndarray,
                         test_inputs: np.ndarray) -> np.ndarray:
    model.eval()
    combined = np.concatenate((burn_in_inputs, test_inputs), axis=1)
    x = torch.from_numpy(combined.T.astype(np.float32, copy=False))[None, :, :]
    prediction, _ = model(x)
    test = prediction[0, burn_in_inputs.shape[1]:, :].cpu().numpy().T
    return test
