"""
Hyperparameter configuration for ShuffleNetV2 x1.0.

ShuffleNetV2 is an extremely efficient architecture designed for mobile
inference. It uses channel splitting and shuffling instead of group
convolutions to achieve a favourable accuracy-latency trade-off.

Run training : python -m models.ShuffleNetV2.train
Run evaluation: python -m models.ShuffleNetV2.eval
"""

from dataclasses import dataclass


@dataclass
class Config:
    MODEL_NAME: str = "ShuffleNetV2"

    IMG_SIZE: tuple = (224, 224)
    BATCH_SIZE: int = 32
    EPOCHS: int = 20
    LR: float = 5e-5

    NUM_CLASSES: int = 2
    DROPOUT_RATE: float = 0.3

    # Dataset paths — relative to the project root
    TRAIN_DIR: str = "data/Dataset_simplified/train"
    VAL_DIR:   str = "data/Dataset_simplified/validation"
    TEST_DIR:  str = "data/Dataset_simplified/test"

    # Where to write per-epoch weight checkpoints
    WEIGHTS_PATH: str = r"results/ShuffleNetV2/V01"
    # Which checkpoint to load for evaluation / benchmark
    LOADED_WEIGHTS_FOR_EVALUATION: str = r"epoch_15.pth"

    # Benchmark settings
    WARMUP_RUNS: int = 10
    BENCHMARK_RUNS: int = 200
    GPUS: int = 4        # informational — used only for tracking
    GPU_MEMORY: int = 2  # GB — informational
