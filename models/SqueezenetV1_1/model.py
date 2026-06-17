"""
SqueezeNet v1.1 model definition (PyTorch).

Uses ImageNet pre-trained weights. The backbone is frozen and only the
last two Fire modules plus a new Conv2d classifier head are fine-tuned.

SqueezeNet's classifier is a 1×1 Conv2d followed by AdaptiveAvgPool,
so the custom head replaces the Conv2d directly (no Linear layer needed).

Run training : python -m models.SqueezenetV1_1.train
Run evaluation: python -m models.SqueezenetV1_1.eval
"""

import torch.nn as nn
from torchvision import models

from .config import Config

config = Config()


def build_model() -> nn.Module:
    """
    Build and return the SqueezeNet v1.1 transfer-learning model.

    Architecture (torchvision):
        SqueezeNet v1.1 backbone (ImageNet weights)
          └─ features[0..9]   — frozen
          └─ features[10..12] — trainable (last two Fire modules + final conv)
          └─ classifier
               └─ Conv2d(512 → 2, kernel=1)  — custom head, trainable
               └─ ReLU + AdaptiveAvgPool (unchanged)

    Returns:
        nn.Module ready for training / inference.
    """
    model = models.squeezenet1_1(weights=models.SqueezeNet1_1_Weights.IMAGENET1K_V1)

    # Freeze the entire backbone first
    for param in model.parameters():
        param.requires_grad = False

    # Replace the 1×1 conv in the classifier head (ImageNet: 1000 classes → 2)
    in_channels = model.classifier[1].in_channels
    model.classifier[1] = nn.Conv2d(in_channels, config.NUM_CLASSES, kernel_size=1)
    model.num_classes   = config.NUM_CLASSES

    # Unfreeze the last two Fire modules for domain adaptation
    for param in model.features[-2:].parameters():
        param.requires_grad = True

    # Always train the new classification head
    for param in model.classifier.parameters():
        param.requires_grad = True

    return model
