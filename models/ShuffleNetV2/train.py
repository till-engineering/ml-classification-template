"""
Training script for ShuffleNetV2 x1.0.

Fine-tunes the last stage and classification head on the production dataset.
Light data augmentation (flips, small rotation) improves generalisation.

Run: python -m models.ShuffleNetV2.train
"""

import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from .model import build_model
from .config import Config
from evaluation.scripts.Training_Tracker import TrainingTracker

config = Config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

tracker = TrainingTracker(config)
tracker.set_model_parameters()

# =========================================================
# DATA
# =========================================================
# Training augmentation: random flips and small rotation to prevent overfitting
train_transforms = transforms.Compose([
    transforms.Resize(config.IMG_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=5),
    transforms.ToTensor(),
])

val_transforms = transforms.Compose([
    transforms.Resize(config.IMG_SIZE),
    transforms.ToTensor(),
])

train_dataset = datasets.ImageFolder(root=config.TRAIN_DIR, transform=train_transforms)
val_dataset   = datasets.ImageFolder(root=config.VAL_DIR,   transform=val_transforms)

train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=config.BATCH_SIZE, shuffle=False)

# =========================================================
# MODEL
# =========================================================
model     = build_model().to(device)
criterion = nn.CrossEntropyLoss()

# Only optimise the parameters that require gradients (unfrozen layers)
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=config.LR,
)

# Cosine schedule decays LR smoothly over all epochs
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS)

# =========================================================
# TRAINING LOOP
# =========================================================
print("Training ShuffleNetV2 started...")

for epoch in range(config.EPOCHS):

    # ---- Train ----
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.EPOCHS}"):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs      = model(images)
        loss         = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        preds         = outputs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += labels.size(0)

    train_loss = running_loss / len(train_loader)
    train_acc  = correct / total

    # ---- Validate ----
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs   = model(images)
            val_loss += criterion(outputs, labels).item()

            preds        = outputs.argmax(dim=1)
            val_correct += (preds == labels).sum().item()
            val_total   += labels.size(0)

    val_loss /= len(val_loader)
    val_acc   = val_correct / val_total

    print(
        f"[ShuffleNetV2] Epoch {epoch + 1}/{config.EPOCHS} | "
        f"Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
        f"Val Loss={val_loss:.4f} Acc={val_acc:.4f}"
    )

    tracker.log_epoch(
        train_loss=train_loss,
        train_acc=train_acc,
        val_loss=val_loss,
        val_acc=val_acc,
        lr=optimizer.param_groups[0]["lr"],
    )

    scheduler.step()

    # ---- Checkpoint ----
    Path(config.WEIGHTS_PATH).mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), Path(config.WEIGHTS_PATH) / f"epoch_{epoch + 1}.pth")

# =========================================================
# SAVE TRAINING HISTORY
# =========================================================
tracker.save_to_excel(folder_path=Path(config.WEIGHTS_PATH))
print("Training finished.")
