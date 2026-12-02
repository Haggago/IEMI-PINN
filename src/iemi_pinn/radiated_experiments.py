"""Isolated model variants for controlled radiated-PINN ablations."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .field_to_line import C0
from .radiated_pinn import (
    FEATURE_COUNT,
    FEATURE_INPUT_SCALES,
    FREQUENCY_SCALE_HZ,
    LENGTH_SCALE_M,
)


ENCODING_VARIANTS = {
    "fourier_frequency": ("frequency",),
    "fourier_spatial": ("spatial",),
    "multiscale": ("frequency", "spatial"),
    "zscore": (),
    "siren": (),
}


class ExperimentRadiatedWirePINN(nn.Module):
    """Same four-channel output with one explicit input/architecture variant."""

    def __init__(
        self,
        variant: str,
        training_features: np.ndarray,
        width: int = 64,
        hidden_layers: int = 4,
    ):
        super().__init__()
        if variant not in ENCODING_VARIANTS:
            raise ValueError(f"Unknown model variant: {variant}")
        if width < 1 or hidden_layers < 1:
            raise ValueError("width and hidden_layers must be positive")
        self.variant = variant
        self.register_buffer(
            "input_scales", torch.tensor(FEATURE_INPUT_SCALES)
        )
        scaled_train = np.asarray(training_features) / np.asarray(
            FEATURE_INPUT_SCALES
        )
        if variant == "zscore":
            feature_mean = scaled_train.mean(axis=0)
            feature_std = scaled_train.std(axis=0)
            feature_std = np.maximum(feature_std, 1e-6)
        else:
            feature_mean = np.zeros(FEATURE_COUNT, dtype=np.float32)
            feature_std = np.ones(FEATURE_COUNT, dtype=np.float32)
        self.register_buffer(
            "feature_mean", torch.as_tensor(feature_mean, dtype=torch.float32)
        )
        self.register_buffer(
            "feature_std", torch.as_tensor(feature_std, dtype=torch.float32)
        )

        encoded_dimensions = 20
        if variant == "fourier_frequency":
            encoded_dimensions += 8
        elif variant == "fourier_spatial":
            encoded_dimensions += 8
        elif variant == "multiscale":
            encoded_dimensions += 16

        sine_network = variant == "siren"
        self.sine_frequency = 30.0 if sine_network else 1.0
        self.hidden = nn.ModuleList()
        input_dimensions = encoded_dimensions
        for _ in range(hidden_layers):
            layer = nn.Linear(input_dimensions, width)
            if sine_network:
                self._initialize_siren_layer(layer, first=not self.hidden)
            self.hidden.append(layer)
            input_dimensions = width
        self.output = nn.Linear(input_dimensions, 4)
        if sine_network:
            self._initialize_siren_layer(self.output, first=False)

    def _initialize_siren_layer(
        self, layer: nn.Linear, first: bool
    ) -> None:
        bound = (
            1.0 / layer.in_features
            if first
            else np.sqrt(6.0 / layer.in_features) / self.sine_frequency
        )
        nn.init.uniform_(layer.weight, -bound, bound)
        nn.init.uniform_(layer.bias, -bound, bound)

    def _features(self, features: torch.Tensor) -> torch.Tensor:
        scaled = features / self.input_scales
        scaled = (scaled - self.feature_mean) / self.feature_std
        position = features[:, 0]
        frequency = features[:, 1]
        line_phase = (
            2.0
            * torch.pi
            * (frequency * FREQUENCY_SCALE_HZ)
            * (features[:, 15] * LENGTH_SCALE_M)
            * position
            / C0
        )
        source_phase = features[:, 2] * line_phase
        phase = torch.stack(
            (
                torch.sin(line_phase),
                torch.cos(line_phase),
                torch.sin(source_phase),
                torch.cos(source_phase),
            ),
            dim=1,
        )
        encoded = [scaled, phase]
        if self.variant in {"fourier_frequency", "multiscale"}:
            frequency_features = []
            for band in (1.0, 2.0, 4.0, 8.0):
                angle = 2.0 * torch.pi * band * frequency
                frequency_features.extend((torch.sin(angle), torch.cos(angle)))
            encoded.append(torch.stack(frequency_features, dim=1))
        if self.variant in {"fourier_spatial", "multiscale"}:
            spatial_features = []
            for band in (1.0, 2.0, 4.0, 8.0):
                angle = 2.0 * torch.pi * band * position
                spatial_features.extend((torch.sin(angle), torch.cos(angle)))
            encoded.append(torch.stack(spatial_features, dim=1))
        return torch.cat(encoded, dim=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != FEATURE_COUNT:
            raise ValueError(f"features must have shape (n, {FEATURE_COUNT})")
        values = self._features(features)
        if self.variant == "siren":
            for layer in self.hidden:
                values = torch.sin(self.sine_frequency * layer(values))
        else:
            for layer in self.hidden:
                values = torch.tanh(layer(values))
        return self.output(values)
