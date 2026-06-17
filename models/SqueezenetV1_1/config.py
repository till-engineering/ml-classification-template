"""
Hyperparameter configuration for SqueezeNet v1.1.

SqueezeNet v1.1 achieves AlexNet-level accuracy with 50x fewer parameters.
It uses "Fire modules" (squeeze + expand convolutions) to keep the model
footprint minimal, making it ideal for resource-constrained deployment.

Run training : python -m models.SqueezenetV1_1.train
Run evaluation: python -m models.SqueezenetV1_1.eval
"""

from dataclasses import dataclass


@dataclass
class Config:
    MODEL_NAME: str = "SqueezeNet_v1_1"

    IMG_SIZE: tuple = (224, 224)
    BATCH_SIZE: int = 32
    EPOCHS: int = 20
    LR: float = 5e-5

    NUM_CLASSES: int = 2
    # SqueezeNet uses a Conv2d as its final classifier — dropout is applied
    # before it separately in the original architecture, so no extra layer needed
    DROPOUT_RATE: float = 0.0

    # Dataset paths — relative to the project root
    TRAIN_DIR: str = "data/Dataset/train"
    VAL_DIR:   str = "data/Dataset/validation"
    TEST_DIR:  str = "data/Dataset/test"

    # Where to write per-epoch weight checkpoints
    WEIGHTS_PATH: str = r"results/SqueezenetV1_1/V01"
    # Which checkpoint to load for evaluation / benchmark
    LOADED_WEIGHTS_FOR_EVALUATION: str = r"epoch_10.pth"

    # Benchmark settings
    WARMUP_RUNS: int = 10
    BENCHMARK_RUNS: int = 200
    GPUS: int = 4        # informational — used only for tracking
    GPU_MEMORY: int = 2  # GB — informational
