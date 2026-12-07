from __future__ import annotations

import torch
from torch import Tensor, nn


DOSE_TRANSFORM_LOG10 = "log10"
DOSE_TRANSFORM_ENCODER = "encoder"


def normalize_dose_transform(dose_transform: str) -> str:
    """Normalize supported dose-transform names to their canonical values.

    Dataset classes provide ``log10(Dose[mg/kg])`` as a one-dimensional
    tensor. ``log10`` keeps that tensor unchanged, whereas ``encoder`` passes
    it through a trainable MLP.
    """

    normalized = str(dose_transform).strip().lower().replace("-", "_")
    aliases = {
        "log10": DOSE_TRANSFORM_LOG10,
        "lgdose": DOSE_TRANSFORM_LOG10,
        "identity": DOSE_TRANSFORM_LOG10,
        "encoder": DOSE_TRANSFORM_ENCODER,
        "dose_encoder": DOSE_TRANSFORM_ENCODER,
        "doseencoder": DOSE_TRANSFORM_ENCODER,
    }
    if normalized not in aliases:
        raise ValueError(
            "dose_transform must be one of {'log10', 'encoder'}, "
            f"got {dose_transform!r}."
        )
    return aliases[normalized]


class DoseEncoder(nn.Module):
    """Encode a scalar log10-dose into a learned nonlinear representation."""

    def __init__(
        self,
        embedding_dim: int = 16,
        hidden_dim: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive.")
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive.")

        self.embedding_dim = embedding_dim
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, dose: Tensor) -> Tensor:
        return self.net(_validate_dose_tensor(dose))


class DoseTransform(nn.Module):
    """Select either direct log10-dose input or a trainable DoseEncoder."""

    def __init__(
        self,
        mode: str = DOSE_TRANSFORM_LOG10,
        embedding_dim: int = 16,
        hidden_dim: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.mode = normalize_dose_transform(mode)
        self.output_dim = get_dose_feature_dim(self.mode, embedding_dim)
        self.transform = (
            nn.Identity()
            if self.mode == DOSE_TRANSFORM_LOG10
            else DoseEncoder(
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
        )

    def forward(self, dose: Tensor) -> Tensor:
        return self.transform(_validate_dose_tensor(dose))


def get_dose_feature_dim(dose_transform: str, embedding_dim: int = 16) -> int:
    mode = normalize_dose_transform(dose_transform)
    if embedding_dim < 1:
        raise ValueError("embedding_dim must be positive.")
    return 1 if mode == DOSE_TRANSFORM_LOG10 else embedding_dim


def _validate_dose_tensor(dose: Tensor) -> Tensor:
    if not torch.is_tensor(dose):
        raise TypeError(f"dose must be a torch.Tensor, got {type(dose).__name__}.")
    if dose.ndim == 1:
        dose = dose.unsqueeze(-1)
    if dose.ndim != 2 or dose.size(-1) != 1:
        raise ValueError(
            "dose must have shape [batch_size, 1] and contain log10-dose "
            f"values, got {tuple(dose.shape)}."
        )
    return dose
