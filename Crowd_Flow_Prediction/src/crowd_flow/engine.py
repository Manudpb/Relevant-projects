"""Training and evaluation loops for the MOMENT forecasting head."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class Metrics:
    """Forecast error on the test set."""

    rmse: float
    mae: float

    def __str__(self) -> str:
        return f"RMSE {self.rmse:.4f} | MAE {self.mae:.4f}"


def _as_model_input(batch: torch.Tensor) -> torch.Tensor:
    """``(batch, time, channels)`` -> ``(batch, channels, time)``."""
    return batch.permute(0, 2, 1)


def train(
    model,
    loader: DataLoader,
    device: torch.device,
    criterion: torch.nn.Module,
    epochs: int = 1,
    learning_rate: float = 1e-4,
    use_amp: bool = True,
) -> list[float]:
    """Fine-tune the forecasting head; returns the mean loss per epoch."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    amp_enabled = use_amp and device.type == "cuda"

    epoch_losses: list[float] = []
    for epoch in range(epochs):
        model.train()
        batch_losses: list[float] = []

        for batch_index, (context, target, mask) in enumerate(loader):
            context = context.float().to(device)
            target = target.float().to(device)
            mask = mask.to(device)

            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                output = model(x_enc=_as_model_input(context), input_mask=mask)

            loss = criterion(output.forecast, _as_model_input(target))

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            batch_losses.append(loss.item())
            if batch_index % 10 == 0:
                logger.info(
                    "epoch %d/%d batch %d/%d loss %.4f",
                    epoch + 1,
                    epochs,
                    batch_index + 1,
                    len(loader),
                    loss.item(),
                )

        mean_loss = float(np.mean(batch_losses))
        epoch_losses.append(mean_loss)
        logger.info("epoch %d/%d mean loss %.4f", epoch + 1, epochs, mean_loss)

    return epoch_losses


@torch.no_grad()
def predict(
    model, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Run the model over ``loader``; returns ``(targets, predictions)``.

    Both arrays are ``(n_windows, channels, horizon)``.
    """
    model = model.to(device).eval()
    all_targets, all_predictions = [], []

    for context, target, mask in loader:
        context = context.float().to(device)
        target = _as_model_input(target.float().to(device))

        output = model(x_enc=_as_model_input(context), input_mask=mask.to(device))

        all_targets.append(target.cpu().numpy())
        all_predictions.append(output.forecast.detach().cpu().numpy())

    return np.concatenate(all_targets, axis=0), np.concatenate(all_predictions, axis=0)


def compute_metrics(targets: np.ndarray, predictions: np.ndarray) -> Metrics:
    """RMSE and MAE, the metrics the ST-ResNet paper reports."""
    errors = predictions.astype(np.float64) - targets.astype(np.float64)
    return Metrics(
        rmse=float(np.sqrt(np.mean(errors**2))),
        mae=float(np.mean(np.abs(errors))),
    )


def evaluate(model, loader: DataLoader, device: torch.device) -> tuple[Metrics, np.ndarray, np.ndarray]:
    """Predict over the test loader and score it."""
    targets, predictions = predict(model, loader, device)
    metrics = compute_metrics(targets, predictions)
    logger.info("Test %s", metrics)
    return metrics, targets, predictions
