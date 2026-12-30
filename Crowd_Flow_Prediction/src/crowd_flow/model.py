"""The MOMENT forecasting model.

MOMENT-1-large is used in forecasting mode with the encoder and patch embedder
frozen: only the linear forecasting head is trained. That is the whole point of
the comparison against ST-ResNet -- a few epochs of head-only training on a
general time-series foundation model, with no weather, holiday or spatial
features, versus a domain-specific architecture trained from scratch.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

MODEL_NAME = "AutonLab/MOMENT-1-large"

#: MOMENT standardises every input series to this many timesteps.
CONTEXT_LENGTH = 512


def build_moment(
    forecast_horizon: int = 48,
    head_dropout: float = 0.1,
    freeze_encoder: bool = True,
    freeze_embedder: bool = True,
    model_name: str = MODEL_NAME,
):
    """Load the pretrained MOMENT pipeline in forecasting mode.

    Imported lazily so the rest of the package (data preparation, plotting) can
    be used without the ``momentfm`` dependency installed.
    """
    from momentfm import MOMENTPipeline

    model = MOMENTPipeline.from_pretrained(
        model_name,
        model_kwargs={
            "task_name": "forecasting",
            "forecast_horizon": forecast_horizon,
            "head_dropout": head_dropout,
            "weight_decay": 0,
            "freeze_encoder": freeze_encoder,
            "freeze_embedder": freeze_embedder,
            # The linear forecasting head is the only trainable part.
            "freeze_head": False,
        },
    )
    model.init()
    logger.info(
        "Loaded %s with forecast horizon %d (encoder frozen: %s)",
        model_name,
        forecast_horizon,
        freeze_encoder,
    )
    return model


def pick_device(prefer_cuda: bool = True) -> torch.device:
    """Return the CUDA device when available, otherwise the CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
