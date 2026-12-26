"""PyTorch module implementations loaded only when a torch model is requested."""

from __future__ import annotations

from typing import Any

from torch import nn


class MLP(nn.Module):
    """A configurable feed-forward classifier."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 2,
        hidden_dims: tuple[int, ...] | list[int] = (64, 32),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_dim < 1 or num_classes < 1:
            raise ValueError("input_dim and num_classes must be positive")
        layers: list[Any] = []
        previous = input_dim
        for width in hidden_dims:
            if width < 1:
                raise ValueError("hidden layer sizes must be positive")
            layers.extend((nn.Linear(previous, width), nn.ReLU()))
            if dropout:
                layers.append(nn.Dropout(dropout))
            previous = width
        layers.append(nn.Linear(previous, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: Any) -> Any:
        return self.network(inputs)


class CNN(nn.Module):
    """A small convolutional classifier with adaptive spatial pooling."""

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 1,
        hidden_channels: tuple[int, ...] | list[int] = (16, 32),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_classes < 1 or in_channels < 1:
            raise ValueError("num_classes and in_channels must be positive")
        channels = list(hidden_channels) or [16]
        blocks: list[Any] = []
        previous = in_channels
        for width in channels:
            if width < 1:
                raise ValueError("convolutional channel sizes must be positive")
            blocks.extend(
                (
                    nn.Conv2d(previous, width, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(kernel_size=2),
                )
            )
            previous = width
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(previous, num_classes),
        )

    def forward(self, inputs: Any) -> Any:
        return self.classifier(self.pool(self.features(inputs)))


__all__ = ["CNN", "MLP"]
