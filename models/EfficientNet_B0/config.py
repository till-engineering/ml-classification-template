"""
Hyperparameter configuration for EfficientNet-B0.

EfficientNet-B0 is pre-trained on ImageNet. The backbone is frozen and only
the last two feature blocks plus a new classification head are trained,
which allows efficient fine-tuning with limited training data.

Run training : python -m models.EfficientNet_B0.train
Run evaluation: python -m models.EfficientNet_B0.eval
"""

from dataclasses import dataclass


@dataclass
class Config:
    MODEL_NAME: str = "EfficientNetB0"

    IMG_SIZE: tuple = (224, 224)
    BATCH_SIZE: int = 32
    EPOCHS: int = 20
    LR: float = 5e-5

    NUM_CLASSES: int = 2
    DROPOUT_RATE: float = 0.3

    # CosineAnnealingLR period matches the total number of epochs
    SCHEDULER_T_MAX: int = 20

    # Dataset paths — relative to the project root
    TRAIN_DIR: str = "data/Dataset_simplified/train"
    VAL_DIR:   str = "data/Dataset_simplified/validation"
    TEST_DIR:  str = "data/Dataset_simplified/test"

    # Where to write per-epoch weight checkpoints
    WEIGHTS_PATH: str = r"results/EfficientNet_B0/V01_simp"
    # Which checkpoint to load for evaluation / benchmark
    LOADED_WEIGHTS_FOR_EVALUATION: str = r"epoch_15.pth"

    # Benchmark settings
    WARMUP_RUNS: int = 10
    BENCHMARK_RUNS: int = 200
    GPUS: int = 4        # informational — used only for tracking
    GPU_MEMORY: int = 2  # GB — informational
