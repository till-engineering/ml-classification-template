"""
EfficientNet-B0 model definition (PyTorch).

Uses ImageNet pre-trained weights. The backbone is fully frozen initially;
only the last two feature blocks and the classification head are fine-tuned.
This partial unfreezing preserves low-level features while adapting the
higher-level representations to the production defect domain.

Run training : python -m models.EfficientNet_B0.train
Run evaluation: python -m models.EfficientNet_B0.eval
"""

import torch.nn as nn
from torchvision import models

from .config import Config

config = Config()


def build_model() -> nn.Module:
    """
    Build and return the EfficientNet-B0 transfer-learning model.

    Architecture (torchvision):
        EfficientNet-B0 backbone (ImageNet weights)
          └─ features[0..6]  — frozen
          └─ features[7..8]  — trainable (last two blocks)
          └─ classifier
               └─ Dropout(0.3) + Linear(1280 → 2)  — custom head, trainable

    Returns:
        nn.Module ready for training / inference.
    """
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

    # Freeze the entire backbone first
    for param in model.parameters():
        param.requires_grad = False

    # Replace the ImageNet head with a binary classification head
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=config.DROPOUT_RATE),
        nn.Linear(in_features, config.NUM_CLASSES),
    )

    # Unfreeze the last two feature blocks so they adapt to the new domain
    for param in model.features[-2:].parameters():
        param.requires_grad = True

    # Always train the new classifier head
    for param in model.classifier.parameters():
        param.requires_grad = True

    return model
