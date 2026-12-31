"""Small, from-scratch CNN used by both Vigil experiments."""

from __future__ import annotations

import torch
from torch import nn


IMAGE_SIZE = 128
CLASS_NAMES = ["cat", "chicken", "cow", "dog", "elephant", "horse", "sheep", "squirrel"]
UNKNOWN_NAMES = ["butterfly", "spider"]


class VigilCNN(nn.Module):
    """Four compact convolution stages with global average pooling."""

    def __init__(self, classes: int = len(CLASS_NAMES)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(96, classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images).flatten(1))


def preprocess_image(image):
    """Center-crop and resize one PIL image to the model's fixed 128 square."""
    from PIL import Image, ImageOps
    import numpy as np

    image = ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BICUBIC)
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())
    return (tensor - 0.5) / 0.5
