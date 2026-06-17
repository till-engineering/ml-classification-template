"""
ShuffleNetV2 x1.0 model definition (PyTorch).

Uses ImageNet pre-trained weights. The backbone is frozen and only the
last stage (stage4), the final conv layer (conv5), and a new classification
head are fine-tuned. This yields a compact model that achieves competitive
accuracy with very low inference latency.

Run training : python -m models.ShuffleNetV2.train
Run evaluation: python -m models.ShuffleNetV2.eval
"""

import torch.nn as nn
from torchvision import models

from .config import Config

config = Config()


def build_model() -> nn.Module:
    """
    Build and return the ShuffleNetV2 x1.0 transfer-learning model.

    Architecture (torchvision):
        ShuffleNetV2 x1.0 backbone (ImageNet weights)
          └─ conv1 + maxpool + stage2 + stage3  — frozen
          └─ stage4 + conv5                     — trainable
          └─ fc: Linear(1024 → 2)               — custom head, trainable

    Returns:
        nn.Module ready for training / inference.
    """
    model = models.shufflenet_v2_x1_0(
        weights=models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1
    )

    # Freeze the entire backbone first
    for param in model.parameters():
        param.requires_grad = False

    # Replace the ImageNet classification head with a binary head
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(config.DROPOUT_RATE),
        nn.Linear(in_features, config.NUM_CLASSES),
    )

    # Unfreeze the last feature stage and the final conv for domain adaptation
    for param in model.conv5.parameters():
        param.requires_grad = True

    for param in model.stage4.parameters():
        param.requires_grad = True

    # Always train the new classification head
    for param in model.fc.parameters():
        param.requires_grad = True

    return model
