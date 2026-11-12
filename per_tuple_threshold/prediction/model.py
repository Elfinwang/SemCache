"""The threshold network g_theta: phi(d) -> t(d) in (0, 1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class TrainingConfig:
    hidden_dim: int = 32
    epochs: int = 400
    learning_rate: float = 0.001
    weight_decay: float = 1e-2
    seed: int = 0
    early_stopping: bool = False
    patience: int = 100
    min_epochs: int = 200
    min_delta: float = 1e-5
    validation_fraction: float = .2


class ThresholdNet(nn.Module):
    """One-hidden-layer MLP with a sigmoid output."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(features)).squeeze(-1)


class ThresholdPredictor:
    """Standardises features, fits g_theta with MSE, predicts clipped thresholds."""

    def __init__(self, input_dim: int, config: TrainingConfig = TrainingConfig()):
        self.input_dim = input_dim
        self.config = config
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.model: ThresholdNet | None = None
        self.metadata: dict = {}

    def _scale(self, features: np.ndarray) -> torch.Tensor:
        return torch.tensor((features - self.mean) / self.std, dtype=torch.float32)

    def fit(self, features: np.ndarray, thresholds: np.ndarray) -> list[float]:
        """Train from scratch and return the per-epoch loss."""
        if self.config.early_stopping:
            return self._fit_with_validation(features, thresholds)
        self.mean = features.mean(axis=0)
        self.std = np.maximum(features.std(axis=0), 1e-6)
        torch.manual_seed(self.config.seed)
        self.model = ThresholdNet(self.input_dim, self.config.hidden_dim)
        inputs = self._scale(features)
        target = torch.tensor(thresholds, dtype=torch.float32)
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        loss_fn = nn.MSELoss()
        history: list[float] = []
        self.model.train()
        for _ in range(self.config.epochs):
            optimizer.zero_grad()
            loss = loss_fn(self.model(inputs), target)
            loss.backward()
            optimizer.step()
            history.append(float(loss.item()))
        return history

    def _fit_with_validation(self, features, thresholds):
        """Select epoch on inner calibration holdout, refit ALL calibration rows.

        Neither external validation nor test tuples participate. Refit uses
        the fixed selected epoch count; it is not another convergence claim.
        """
        n = len(features)
        if n < 10 or not 0 < self.config.validation_fraction < .5:
            raise ValueError("Need >=10 calibration rows and an inner holdout in (0,.5)")
        order = np.random.default_rng(self.config.seed).permutation(n)
        cut = max(2, round(n*self.config.validation_fraction))
        valid_ids, train_ids = order[:cut], order[cut:]
        self.mean = features[train_ids].mean(axis=0)
        self.std = np.maximum(features[train_ids].std(axis=0), 1e-6)
        x, y = self._scale(features), torch.tensor(thresholds, dtype=torch.float32)
        torch.manual_seed(self.config.seed)
        self.model = ThresholdNet(self.input_dim, self.config.hidden_dim)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate,
                                     weight_decay=self.config.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5,
            patience=max(10, self.config.patience//3))
        best, best_epoch, stale = float("inf"), 0, 0
        history, val_history, rates, converged = [], [], [], False
        for epoch in range(self.config.epochs):
            self.model.train()
            rates.append(optimizer.param_groups[0]["lr"])
            optimizer.zero_grad()
            loss = (self.model(x[train_ids])-y[train_ids]).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite MLP loss")
            loss.backward()
            optimizer.step()
            self.model.eval()
            with torch.no_grad():
                val = float((self.model(x[valid_ids])-y[valid_ids]).square().mean())
            history.append(float(loss.detach()))
            val_history.append(val)
            scheduler.step(val)
            if val < best-self.config.min_delta:
                best, best_epoch, stale = val, epoch+1, 0
            else:
                stale += 1
            if epoch+1 >= self.config.min_epochs and stale >= self.config.patience:
                converged = True
                break
        audit = dict(converged=converged, stop_reason="validation_plateau" if converged else "epoch_budget_exhausted",
                     best_epoch=best_epoch, selection_epochs=len(history), validation_mse=val_history,
                     training_mse=history, learning_rates=rates, inner_train_rows=len(train_ids), inner_validation_rows=len(valid_ids),
                     refit_rows=n, refit_epochs=best_epoch, protocol="inner_calibration_selection_then_full_refit")
        self.metadata["convergence"] = audit
        if not converged:
            raise RuntimeError("MLP did not reach validation plateau; do not publish evaluation as converged")
        # Fresh training on the entire shared calibration pool makes the data
        # budget equal to per-query. Epoch selection never reads test labels.
        self.mean = features.mean(axis=0)
        self.std = np.maximum(features.std(axis=0), 1e-6)
        torch.manual_seed(self.config.seed)
        self.model = ThresholdNet(self.input_dim, self.config.hidden_dim)
        inputs = self._scale(features)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate,
                                     weight_decay=self.config.weight_decay)
        for epoch in range(best_epoch):
            self.model.train()
            for group in optimizer.param_groups:
                group["lr"] = rates[epoch]
            optimizer.zero_grad()
            loss = (self.model(inputs)-y).square().mean()
            loss.backward()
            optimizer.step()
        return history

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("ThresholdPredictor.fit must be called before predict.")
        self.model.eval()
        with torch.no_grad():
            predicted = self.model(self._scale(features)).numpy()
        return np.clip(predicted, 0.0, 1.0)

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        """Persist weights and preprocessing together for reproducible inference."""
        if self.model is None:
            raise RuntimeError("Fit the predictor before saving it.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                format_version=1,
                input_dim=self.input_dim,
                config=asdict(self.config),
                state_dict=self.model.state_dict(),
                mean=torch.from_numpy(self.mean.copy()),
                std=torch.from_numpy(self.std.copy()),
                metadata={**self.metadata, **(metadata or {})},
            ),
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "ThresholdPredictor":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["format_version"] != 1:
            raise ValueError("Unsupported threshold predictor checkpoint version")
        result = cls(payload["input_dim"], TrainingConfig(**payload["config"]))
        result.mean = payload["mean"].numpy().copy()
        result.std = payload["std"].numpy().copy()
        result.model = ThresholdNet(result.input_dim, result.config.hidden_dim)
        result.model.load_state_dict(payload["state_dict"])
        result.model.eval()
        result.metadata = payload["metadata"]
        return result
