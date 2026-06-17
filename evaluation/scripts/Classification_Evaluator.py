"""
Binary classification evaluator.

Accepts softmax predictions (N x 2) and integer labels, then computes
a full set of metrics and generates publication-ready plots.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from dataclasses import asdict
from pathlib import Path
from typing import Optional

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
)


class ClassificationEvaluation:
    """
    Evaluation suite for binary image classification models.

    Usage:
        evaluator = ClassificationEvaluation(config=config)
        evaluator.set_model_parameters(config)
        evaluator.set_predictions(labels=y_true, predictions=y_prob, names=file_names)
        evaluator.calc_all_metrics()
        evaluator.plot_roc_curve()
        evaluator.save_metrics_excel(output_folder)
    """

    def __init__(self, config=None):
        self.config = config

        self.model_parameters: Optional[dict] = None

        # Raw data
        self.labels: Optional[np.ndarray] = None
        self.predictions: Optional[np.ndarray] = None     # shape (N, 2) softmax
        self.predicted_classes: Optional[np.ndarray] = None
        self.scores: Optional[np.ndarray] = None          # P(class=1) per sample

        # Per-sample dataframe (used for Excel export)
        self.sample_df: Optional[pd.DataFrame] = None

        # Scalar metrics
        self.accuracy: Optional[float] = None
        self.precision: Optional[float] = None
        self.recall: Optional[float] = None
        self.f1: Optional[float] = None
        self.roc_auc: Optional[float] = None
        self.auprc: Optional[float] = None
        self.gini: Optional[float] = None
        self.log_loss: Optional[float] = None

        # Structured results
        self.confusion_matrix: Optional[np.ndarray] = None
        self.classification_report: Optional[dict] = None
        self.roc_curve_data: Optional[tuple] = None   # (fpr, tpr, thresholds)
        self.pr_curve_data: Optional[tuple] = None    # (precision, recall, thresholds)

        # Dataset statistics
        self.total_number: Optional[int] = None
        self.class_distribution: Optional[dict] = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def set_model_parameters(self, params_object=None) -> dict:
        """
        Store model hyperparameters for later export.

        Args:
            params_object: A dataclass config instance. If None, only
                           NUM_CLASSES is stored from self.config.
        """
        if params_object is None:
            self.model_parameters = {"NUM_CLASSES": self.config.NUM_CLASSES}
        else:
            self.model_parameters = asdict(params_object)
        return self.model_parameters

    def set_predictions(
        self,
        labels: np.ndarray,
        predictions: np.ndarray,
        names: Optional[list] = None,
    ) -> None:
        """
        Store ground-truth labels and model output probabilities.

        Args:
            labels:      Integer class labels (0 = normal, 1 = defect).
            predictions: Softmax outputs, shape (N, 2).
            names:       Optional list of image file names for traceability.
        """
        self.labels = np.asarray(labels)
        self.predictions = np.asarray(predictions, dtype=float)

        # Predicted class is the argmax of the softmax output
        self.predicted_classes = np.argmax(self.predictions, axis=1)
        # Anomaly score: probability assigned to the defect class
        self.scores = self.predictions[:, 1]

        self.sample_df = pd.DataFrame({
            "Name":            names if names is not None else [None] * len(labels),
            "Label":           self.labels,
            "Predicted_Class": self.predicted_classes,
            "Score":           self.scores,
        })

        self.total_number = len(self.labels)
        unique, counts = np.unique(self.labels, return_counts=True)
        self.class_distribution = {int(k): int(v) for k, v in zip(unique, counts)}

    # ------------------------------------------------------------------
    # Individual metric calculations
    # ------------------------------------------------------------------

    def calc_accuracy(self) -> float:
        self.accuracy = accuracy_score(self.labels, self.predicted_classes)
        return self.accuracy

    def calc_precision(self) -> float:
        self.precision = precision_score(self.labels, self.predicted_classes)
        return self.precision

    def calc_recall(self) -> float:
        self.recall = recall_score(self.labels, self.predicted_classes)
        return self.recall

    def calc_f1(self) -> float:
        self.f1 = f1_score(self.labels, self.predicted_classes)
        return self.f1

    def calc_roc_auc(self) -> float:
        self.roc_auc = roc_auc_score(self.labels, self.scores)
        return self.roc_auc

    def calc_auprc(self) -> float:
        self.auprc = average_precision_score(self.labels, self.scores)
        return self.auprc

    def calc_confusion_matrix(self) -> np.ndarray:
        self.confusion_matrix = confusion_matrix(self.labels, self.predicted_classes)
        return self.confusion_matrix

    def calc_gini(self) -> float:
        """Gini coefficient = 2 * AUC - 1 (measures discriminative power)."""
        if self.roc_auc is None:
            self.calc_roc_auc()
        self.gini = 2 * self.roc_auc - 1
        return self.gini

    def calc_log_loss(self) -> float:
        self.log_loss = log_loss(self.labels, self.predictions)
        return self.log_loss

    def calc_classification_report(self) -> dict:
        self.classification_report = classification_report(
            self.labels,
            self.predicted_classes,
            output_dict=True,
        )
        return self.classification_report

    def compute_roc_curve(self) -> tuple:
        fpr, tpr, thresholds = roc_curve(self.labels, self.scores)
        self.roc_curve_data = (fpr, tpr, thresholds)
        return self.roc_curve_data

    def compute_pr_curve(self) -> tuple:
        precision, recall, thresholds = precision_recall_curve(self.labels, self.scores)
        self.pr_curve_data = (precision, recall, thresholds)
        return self.pr_curve_data

    def calc_all_metrics(self) -> None:
        """Compute every metric in a defined order."""
        for fn in [
            self.calc_accuracy,
            self.calc_precision,
            self.calc_recall,
            self.calc_f1,
            self.calc_roc_auc,
            self.calc_auprc,
            self.calc_confusion_matrix,
            self.calc_classification_report,
            self.compute_roc_curve,
            self.compute_pr_curve,
            self.calc_gini,
            self.calc_log_loss,
        ]:
            fn()

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def plot_roc_curve(self) -> None:
        """Plot the Receiver Operating Characteristic curve."""
        if self.roc_curve_data is None:
            self.compute_roc_curve()
        if self.roc_auc is None:
            self.calc_roc_auc()

        fpr, tpr, _ = self.roc_curve_data

        plt.figure(figsize=(6, 6))
        plt.plot(fpr, tpr, label=f"AUC = {self.roc_auc:.4f}")
        plt.plot([0, 1], [0, 1], "--", color="gray", label="Random")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def plot_pr_curve(self) -> None:
        """Plot the Precision-Recall curve."""
        if self.pr_curve_data is None:
            self.compute_pr_curve()

        precision, recall, _ = self.pr_curve_data

        plt.figure(figsize=(6, 6))
        plt.plot(recall, precision)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def plot_score_distribution(self, bins: int = 30) -> None:
        """Plot the predicted defect-score distribution split by true class."""
        normal = self.scores[self.labels == 0]
        defect = self.scores[self.labels == 1]

        plt.figure(figsize=(8, 5))
        plt.hist(normal, bins=bins, alpha=0.6, label="Normal (0)", color="steelblue")
        plt.hist(defect, bins=bins, alpha=0.6, label="Defect (1)", color="tomato")
        plt.xlabel("Defect Score P(class=1)")
        plt.ylabel("Count")
        plt.title("Score Distribution by Class")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def save_metrics_excel(
        self,
        folder_path: Path,
        file_name: Optional[str] = None,
    ) -> None:
        """
        Save all metrics, confusion matrix, ROC data, and per-sample predictions
        to a multi-sheet Excel file.

        The file name encodes the key metrics for easy lookup:
        ``<ModelName>_<WeightsFile>_<DatasetFolder>_AUC_<auc>_F1_<f1>.xlsx``
        """
        self.calc_all_metrics()

        if file_name is None:
            folder_name = Path(self.config.VAL_DIR).name
            weight_name = Path(self.config.LOADED_WEIGHTS_FOR_EVALUATION).name
            file_name = (
                f"{self.config.MODEL_NAME}_{weight_name}"
                f"_{folder_name}_AUC_{self.roc_auc:.3f}_F1_{self.f1:.3f}.xlsx"
            )

        folder_path = Path(folder_path)
        folder_path.mkdir(parents=True, exist_ok=True)
        excel_path = folder_path / file_name

        df_metrics = pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1",
                        "ROC-AUC", "AUPRC", "Gini", "Log-Loss"],
            "Value":  [self.accuracy, self.precision, self.recall, self.f1,
                        self.roc_auc, self.auprc, self.gini, self.log_loss],
        })

        df_confusion = pd.DataFrame(
            self.confusion_matrix,
            columns=["Pred Normal", "Pred Defect"],
            index=["True Normal", "True Defect"],
        )

        fpr, tpr, thresholds = self.roc_curve_data
        df_roc = pd.DataFrame({"FPR": fpr, "TPR": tpr, "Threshold": thresholds})

        df_params = pd.DataFrame(
            list(self.model_parameters.items()),
            columns=["Parameter", "Value"],
        )

        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            df_params.to_excel(writer, sheet_name="Model_Parameters", index=False)
            df_metrics.to_excel(writer, sheet_name="Metrics", index=False)
            df_confusion.to_excel(writer, sheet_name="Confusion_Matrix")
            df_roc.to_excel(writer, sheet_name="ROC_Curve", index=False)
            self.sample_df.to_excel(writer, sheet_name="Predictions", index=False)

        print(f"[OK] Excel saved: {excel_path}")
