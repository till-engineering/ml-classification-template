"""
Training history tracker.

Records per-epoch metrics during training and exports them to Excel
for later analysis and visualisation.
"""

import numpy as np
import pandas as pd

from dataclasses import asdict
from pathlib import Path
from typing import Optional


class TrainingTracker:
    """
    Accumulates training metrics epoch by epoch and saves them to Excel.

    The resulting Excel file contains two sheets:
    - ``Model_Parameters``: The full config used for this run.
    - ``Training_History``: Loss, accuracy and learning rate per epoch.

    Usage (TensorFlow / Keras):
        tracker = TrainingTracker(config)
        tracker.set_model_parameters()

        class TrackerCallback(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                tracker.log_epoch(
                    train_loss=logs["loss"], train_acc=logs["accuracy"],
                    val_loss=logs["val_loss"], val_acc=logs["val_accuracy"],
                    lr=float(keras.backend.get_value(self.model.optimizer.learning_rate))
                )

    Usage (PyTorch):
        tracker = TrainingTracker(config)
        tracker.set_model_parameters()

        for epoch in range(config.EPOCHS):
            # ... training loop ...
            tracker.log_epoch(train_loss, train_acc, val_loss, val_acc, lr)

        tracker.save_to_excel(Path(config.WEIGHTS_PATH))
    """

    def __init__(self, config=None):
        self.config = config

        self.model_parameters: Optional[dict] = None

        # Per-epoch history lists — appended to by log_epoch()
        self.train_losses: list[float] = []
        self.train_accs:   list[float] = []
        self.val_losses:   list[float] = []
        self.val_accs:     list[float] = []
        self.learning_rates: list[float] = []

        self.history_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def set_model_parameters(self, params_object=None) -> dict:
        """
        Store hyperparameters for the Excel export.

        Args:
            params_object: A dataclass config instance. If None, a minimal
                           set of fields is extracted from self.config.
        """
        if params_object is None:
            self.model_parameters = {
                "NUM_CLASSES": self.config.NUM_CLASSES,
                "IMG_SIZE":    self.config.IMG_SIZE,
                "LR":          self.config.LR,
                "BATCH_SIZE":  self.config.BATCH_SIZE,
                "EPOCHS":      self.config.EPOCHS,
            }
        else:
            self.model_parameters = asdict(params_object)
        return self.model_parameters

    # ------------------------------------------------------------------
    # Per-epoch update
    # ------------------------------------------------------------------

    def log_epoch(
        self,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
        lr: Optional[float] = None,
    ) -> None:
        """Append one epoch's metrics to the internal history."""
        self.train_losses.append(train_loss)
        self.train_accs.append(train_acc)
        self.val_losses.append(val_loss)
        self.val_accs.append(val_acc)
        if lr is not None:
            self.learning_rates.append(lr)

    # ------------------------------------------------------------------
    # Build / export
    # ------------------------------------------------------------------

    def build_dataframe(self) -> pd.DataFrame:
        """Assemble the per-epoch history into a DataFrame."""
        epochs = list(range(1, len(self.train_losses) + 1))

        self.history_df = pd.DataFrame({
            "epoch":      epochs,
            "train_loss": self.train_losses,
            "train_acc":  self.train_accs,
            "val_loss":   self.val_losses,
            "val_acc":    self.val_accs,
        })

        if len(self.learning_rates) == len(epochs):
            self.history_df["learning_rate"] = self.learning_rates

        return self.history_df

    def save_to_excel(
        self,
        folder_path: Path,
        file_name: Optional[str] = None,
    ) -> None:
        """
        Save training history to ``<folder_path>/<model_name>_training_history.xlsx``.

        Args:
            folder_path: Directory where the file will be written (created if missing).
            file_name:   Override the auto-generated file name.
        """
        self.build_dataframe()

        if file_name is None:
            model_name = getattr(self.config, "MODEL_NAME", "model")
            file_name = f"{model_name}_training_history.xlsx"

        folder_path = Path(folder_path)
        folder_path.mkdir(parents=True, exist_ok=True)
        excel_path = folder_path / file_name

        df_params = pd.DataFrame(
            list(self.model_parameters.items()),
            columns=["Parameter", "Value"],
        )

        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            df_params.to_excel(writer, sheet_name="Model_Parameters", index=False)
            self.history_df.to_excel(writer, sheet_name="Training_History", index=False)

        print(f"[OK] Training log saved: {excel_path}")

    # ------------------------------------------------------------------
    # Quick-access helpers
    # ------------------------------------------------------------------

    def get_best_val_loss(self) -> Optional[float]:
        """Return the lowest recorded validation loss."""
        return float(np.min(self.val_losses)) if self.val_losses else None

    def get_best_val_acc(self) -> Optional[float]:
        """Return the highest recorded validation accuracy."""
        return float(np.max(self.val_accs)) if self.val_accs else None
