"""
Evaluation script for SqueezeNet v1.1.

Loads a saved checkpoint, runs inference on the test set, computes
classification metrics, generates plots, and exports results to Excel.

Run: python -m models.SqueezenetV1_1.eval
"""

import numpy as np
import torch

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from .model import build_model
from .config import Config
from evaluation.scripts.Classification_Evaluator import ClassificationEvaluation

config = Config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================
# MODEL LOAD
# =========================================================
model = build_model().to(device)
model.load_state_dict(
    torch.load(
        Path(config.WEIGHTS_PATH) / config.LOADED_WEIGHTS_FOR_EVALUATION,
        map_location=device,
    )
)
model.eval()
print("Model loaded.")

# =========================================================
# DATA
# =========================================================
test_transforms = transforms.Compose([
    transforms.Resize(config.IMG_SIZE),
    transforms.ToTensor(),
])

# Use the dedicated test split, not the validation split
test_dataset = datasets.ImageFolder(root=config.TEST_DIR, transform=test_transforms)
test_loader  = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

# =========================================================
# INFERENCE
# =========================================================
labels      = []
predictions = []

with torch.no_grad():
    for images, y in test_loader:
        outputs = model(images.to(device))
        probs   = torch.softmax(outputs, dim=1)  # convert logits to probabilities
        labels.extend(y.numpy())
        predictions.extend(probs.cpu().numpy())

# Collect file names in dataset order (no shuffle)
names = [Path(p).name for p, _ in test_dataset.samples]

# =========================================================
# EVALUATION
# =========================================================
labels      = np.array(labels)
predictions = np.array(predictions)

evaluator = ClassificationEvaluation(config=config)
evaluator.set_model_parameters(config)
evaluator.set_predictions(labels=labels, predictions=predictions, names=names)
evaluator.calc_all_metrics()

print(f"Accuracy : {evaluator.accuracy:.4f}")
print(f"Precision: {evaluator.precision:.4f}")
print(f"Recall   : {evaluator.recall:.4f}")
print(f"F1       : {evaluator.f1:.4f}")
print(f"ROC-AUC  : {evaluator.roc_auc:.4f}")
print(f"Gini     : {evaluator.gini:.4f}")
print(f"Log-Loss : {evaluator.log_loss:.4f}")

# =========================================================
# PLOTS + EXPORT
# =========================================================
evaluator.plot_roc_curve()
evaluator.plot_pr_curve()
evaluator.plot_score_distribution()

evaluator.save_metrics_excel(Path(config.WEIGHTS_PATH) / "excel_files")
