from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_resnet18(
    num_classes: int,
    pretrained: bool = True,
) -> nn.Module:
    """
    ResNet18 transfer learning: replace final FC layer.
    """
    if pretrained:
        weights = models.ResNet18_Weights.DEFAULT
    else:
        weights = None

    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model

