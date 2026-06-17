"""
Anomaly detection evaluator (one-class / unsupervised setting).

Unlike Classification_Evaluator, this evaluator receives raw anomaly *scores*
(one array for normal samples, one for abnormal samples) rather than softmax
probabilities.  It is suited for models that output a single reconstruction
error or distance metric rather than a class probability.

Note: The current CNN pipeline uses Classification_Evaluator. This module is
provided as a reference implementation for future one-class / autoencoder work.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path
from typing import Optional

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    f1_score,
)


class AnomalyEvaluation:
    """
    Evaluation suite for anomaly-detection models (one-class setting).

    Scores are expected such that *higher* values indicate a higher likelihood
    of being an anomaly (defective sample).

    Usage:
        evaluator = AnomalyEvaluation()
        evaluator.set_model_parameters({"model_name": "MyAutoEncoder", ...})
        evaluator.set_model_scores(scores_normal, scores_abnormal)
        evaluator.calc_all_metrics()
        evaluator.plot_roc_curve()
        evaluator.save_metrics_excel(output_folder)
    """

    def __init__(self):
        self.model_parameters: Optional[dict] = None

        # Input score arrays
        self.model_scores_normal:   Optional[np.ndarray] = None
        self.model_scores_abnormal: Optional[np.ndarray] = None
        self.model_scores: Optional[np.ndarray] = None  # concatenated
        self.true_scores:  Optional[np.ndarray] = None  # 0=normal, 1=abnormal

        # Dataset statistics
        self.total_number:    Optional[int] = None
        self.normal_number:   Optional[int] = None
        self.abnormal_number: Optional[int] = None

        # Computed metrics
        self.roc_auc_score:           Optional[float] = None
        self.average_precision_score: Optional[float] = None
        self.f1:                      Optional[float] = None
        self.roc_curve_data:          Optional[tuple] = None
        self.dynamic_thresholds:      Optional[tuple] = None
        self.thresholds:              Optional[tuple] = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def set_model_parameters(self, params: Optional[dict] = None) -> dict:
        """
        Store model metadata for later export.

        Args:
            params: Arbitrary key-value dict (e.g. model name, architecture).
        """
        self.model_parameters = params or {}
        return self.model_parameters

    def set_model_scores(
        self,
        model_score_normal: np.ndarray,
        model_score_abnormal: np.ndarray,
    ) -> None:
        """
        Provide anomaly scores for the two classes.

        Args:
            model_score_normal:   Scores for known-good (normal) samples.
            model_score_abnormal: Scores for known-defective (anomalous) samples.
        """
        if len(model_score_normal) != len(model_score_abnormal):
            print(
                f"[WARNING] Unequal class sizes: "
                f"{len(model_score_normal)} normal vs "
                f"{len(model_score_abnormal)} abnormal"
            )

        self.model_scores_normal   = np.asarray(model_score_normal, dtype=float)
        self.model_scores_abnormal = np.asarray(model_score_abnormal, dtype=float)

        # Concatenate into single arrays for sklearn metric functions
        self.model_scores = np.concatenate([self.model_scores_normal, self.model_scores_abnormal])
        self.true_scores  = np.concatenate([
            np.zeros(len(self.model_scores_normal)),
            np.ones(len(self.model_scores_abnormal)),
        ])

        self.normal_number   = len(model_score_normal)
        self.abnormal_number = len(model_score_abnormal)
        self.total_number    = self.normal_number + self.abnormal_number

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def auroc(self) -> float:
        """Area under the ROC curve."""
        self.roc_auc_score = roc_auc_score(self.true_scores, self.model_scores)
        return self.roc_auc_score

    def auprc(self) -> float:
        """Area under the Precision-Recall curve (Average Precision)."""
        self.average_precision_score = average_precision_score(
            self.true_scores, self.model_scores
        )
        return self.average_precision_score

    def best_f1(self) -> float:
        """Best achievable F1 score across all possible thresholds."""
        precision, recall, _ = precision_recall_curve(self.true_scores, self.model_scores)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-12)
        self.f1 = float(np.max(f1_scores))
        return self.f1

    def compute_roc_curve(self) -> tuple:
        """Compute ROC curve points (fpr, tpr)."""
        fpr, tpr, _ = roc_curve(self.true_scores, self.model_scores)
        self.roc_curve_data = (fpr, tpr)
        return fpr, tpr

    def compute_dynamic_thresholds(self) -> tuple:
        """
        Compute empirical CDF of scores for each class.

        Returns sorted scores and their cumulative fraction for both classes,
        which can be used to visualise how a threshold choice trades off
        normal vs. abnormal recall.
        """
        scores_normal_sorted   = np.sort(self.model_scores_normal)
        scores_abnormal_sorted = np.sort(self.model_scores_abnormal)

        cdf_normal   = np.arange(1, len(scores_normal_sorted) + 1)   / len(scores_normal_sorted)
        cdf_abnormal = np.arange(1, len(scores_abnormal_sorted) + 1) / len(scores_abnormal_sorted)

        self.dynamic_thresholds = (
            scores_normal_sorted, cdf_normal,
            scores_abnormal_sorted, cdf_abnormal,
        )
        return self.dynamic_thresholds

    def compute_threshold(self, fpr_levels: np.ndarray) -> tuple:
        """
        For each target False-Positive-Rate, find the threshold on the abnormal
        score distribution and report what fraction of normal samples falls below it.

        Args:
            fpr_levels: Array of FPR targets, e.g. [0.0, 0.01, 0.05, 0.1].

        Returns:
            (tpr_at_fpr, fpr_levels): TPR values paired with the requested FPRs.
        """
        normal_sorted   = np.sort(self.model_scores_normal)
        abnormal_sorted = np.sort(self.model_scores_abnormal)
        n_abnormal = len(abnormal_sorted)
        n_normal   = len(normal_sorted)

        correct_normals = []
        for fpr in fpr_levels:
            idx = int(np.floor(fpr * n_abnormal))
            idx = max(0, min(idx, n_abnormal - 1))
            threshold = abnormal_sorted[idx]
            correct_normals.append(np.sum(normal_sorted < threshold))

        self.thresholds = np.array(correct_normals) / n_normal, fpr_levels
        return self.thresholds

    def calc_all_metrics(
        self, fpr_levels: np.ndarray = np.array([0.0, 0.01, 0.05, 0.1])
    ) -> None:
        """Compute all metrics that have not yet been calculated."""
        pending = {
            "roc_auc_score":           self.auroc,
            "average_precision_score": self.auprc,
            "f1":                      self.best_f1,
            "roc_curve_data":          self.compute_roc_curve,
            "dynamic_thresholds":      self.compute_dynamic_thresholds,
            "thresholds":              lambda: self.compute_threshold(fpr_levels),
        }
        for attr, method in pending.items():
            if getattr(self, attr) is None:
                method()

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def plot_dynamic_thresholds(self) -> None:
        """Scatter-plot the empirical CDF of scores for both classes."""
        n_s, cdf_n, ab_s, cdf_ab = self.compute_dynamic_thresholds()

        plt.figure(figsize=(8, 5))
        plt.scatter(n_s,  cdf_n,  color="green", label="Normal",   s=1)
        plt.scatter(ab_s, cdf_ab, color="red",   label="Abnormal", s=1)
        plt.xlabel("Score Threshold")
        plt.ylabel("Cumulative Fraction")
        plt.title("Empirical CDF of Anomaly Scores")
        plt.legend()
        plt.grid(True)
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.show()

    def plot_score_distribution(self, bins: int = 30, normalize: bool = True) -> None:
        """Plot anomaly score distribution split by class."""
        if self.model_scores_normal is None:
            raise RuntimeError("Call set_model_scores() first.")

        plt.figure(figsize=(8, 5))
        plt.hist(self.model_scores_normal,   bins=bins, color="green", alpha=0.6,
                 label="Normal (0)", density=normalize)
        plt.hist(self.model_scores_abnormal, bins=bins, color="red",   alpha=0.6,
                 label="Anomaly (1)", density=normalize)
        plt.xlabel("Anomaly Score")
        plt.ylabel("Density" if normalize else "Count")
        plt.title("Anomaly Score Distribution by Class")
        plt.legend()
        plt.grid(True)
        if normalize:
            plt.ylim(0, 1)
        plt.tight_layout()
        plt.show()

    def plot_roc_curve(self) -> None:
        """Plot the ROC curve."""
        if self.roc_curve_data is None:
            self.compute_roc_curve()
        if self.roc_auc_score is None:
            self.auroc()

        fpr, tpr = self.roc_curve_data
        plt.figure(figsize=(6, 6))
        plt.plot(fpr, tpr, linewidth=2,
                 label=f"AUC = {self.roc_auc_score:.3f}")
        plt.plot([0, 1], [0, 1], "k--", label="Random")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def save_metrics_excel(self, folder_path: Path) -> None:
        """
        Save all computed metrics and raw scores to a single Excel file.

        The file name encodes AUROC and the TPR at 0 % FPR for quick lookup.
        """
        self.calc_all_metrics()

        model_name = self.model_parameters.get("model_name", "model")
        tpr_at_0fpr = float(self.thresholds[0][0])
        file_name = (
            f"{model_name}_AUROC{self.roc_auc_score:.3f}"
            f"_0FPR{tpr_at_0fpr:.2f}.xlsx"
        )
        excel_path = Path(folder_path) / file_name

        # ---- Model parameters & summary ----
        df_params = pd.DataFrame(
            list(self.model_parameters.items()), columns=["A", "B"]
        )
        df_summary = pd.DataFrame({
            "A": ["AUROC", "AUPRC", "Best F1"],
            "B": [self.roc_auc_score, self.average_precision_score, self.f1],
        })
        df_counts = pd.DataFrame({
            "A": ["Total", "Normal", "Abnormal"],
            "B": [self.total_number, self.normal_number, self.abnormal_number],
        })
        df_threshold = pd.DataFrame({
            "A": list(self.thresholds[0]),
            "B": list(self.thresholds[1]),
        })

        # ---- Raw scores ----
        df_scores_normal   = pd.Series(self.model_scores_normal,   name="D")
        df_scores_abnormal = pd.Series(self.model_scores_abnormal, name="E")

        # ---- Empirical CDFs ----
        n_s, cdf_n, ab_s, cdf_ab = self.dynamic_thresholds
        df_cdf_normal   = pd.DataFrame({"G": n_s,  "H": cdf_n})
        df_cdf_abnormal = pd.DataFrame({"I": ab_s, "J": cdf_ab})

        # ---- ROC curve ----
        fpr, tpr = self.roc_curve_data
        df_roc = pd.DataFrame({"K": fpr, "L": tpr})

        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            df_params.to_excel(writer, sheet_name="Summary",
                               startrow=0, startcol=0, index=False, header=False)
            df_counts.to_excel(writer, sheet_name="Summary",
                               startrow=len(df_params) + 1, startcol=0, index=False, header=False)
            df_threshold.to_excel(writer, sheet_name="Summary",
                                  startrow=len(df_params) + len(df_counts) + 2,
                                  startcol=0, index=False, header=False)
            df_summary.to_excel(writer, sheet_name="Summary",
                                startrow=len(df_params) + len(df_counts) + len(df_threshold) + 3,
                                startcol=0, index=False, header=False)
            df_scores_normal.to_excel(writer, sheet_name="Summary",
                                      startrow=0, startcol=3, index=False, header=True)
            df_scores_abnormal.to_excel(writer, sheet_name="Summary",
                                        startrow=0, startcol=4, index=False, header=True)
            df_cdf_normal.to_excel(writer, sheet_name="Summary",
                                   startrow=0, startcol=6, index=False, header=True)
            df_cdf_abnormal.to_excel(writer, sheet_name="Summary",
                                     startrow=0, startcol=8, index=False, header=True)
            df_roc.to_excel(writer, sheet_name="Summary",
                            startrow=0, startcol=10, index=False, header=True)

        print(f"[OK] Excel saved: {excel_path}")
