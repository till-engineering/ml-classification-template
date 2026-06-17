# CNN Training & Evaluation Pipeline

**A modular pipeline for binary image classification — plug in any PyTorch model and get training curves, evaluation metrics, and CPU benchmark results out of the box.**

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-containerised-2496ED?logo=docker&logoColor=white)

---

## The Use Case

Ball screw spindles convert rotational into linear motion in CNC machines and other manufacturing equipment. Over time, rhythmic friction between the ball bearings and the spindle surface causes tiny material fragments to break off — a failure mode called **pitting**. Once it starts, accuracy degrades fast.

<p align="center">
  <img src="assets/plots/example_of_dataset.png" width="480" alt="Example spindle images — normal vs. pitting"/>
  <br/>
  <em>Camera images of ball screw spindles: intact surface (top) vs. pitting damage (bottom)</em>
</p>

The goal was to detect pitting from camera images alone — no vibration sensors, no GPU, running directly on a **Raspberry Pi 5** (2 GB RAM, CPU only). This required both high classification accuracy and low inference latency, which made it a good testbed for comparing lightweight architectures in a constrained environment.

---

## What the Pipeline Does

Each model in `models/` follows the same interface. Running any of the three entry points produces structured, reproducible output:

| Script | What it produces |
|---|---|
| `train.py` | Per-epoch weight checkpoints + `training_history.xlsx` |
| `eval.py` | ROC curve, confusion matrix, PR curve + metrics Excel report |
| `eval_benchmark.py` | Latency statistics (mean, p95, p99) + CPU/RAM usage → Excel |

A shared `generate_plots.py` reads all result files and renders the comparison plots below.

---

## Adding a New Model

The structure is designed so that adding a model means filling in four files — the pipeline handles the rest.

```
models/YourModel/
├── config.py          # paths, hyperparameters, benchmark settings
├── model.py           # model definition + head replacement
├── train.py           # training loop (calls Training_Tracker)
├── eval.py            # evaluation (calls Classification_Evaluator)
└── eval_benchmark.py  # latency benchmark (calls Benchmark_Logger)
```

Copy an existing model folder as a starting point, swap out the backbone in `model.py`, update `config.py`, and run:

```bash
python -m models.YourModel.train
python -m models.YourModel.eval
python -m models.YourModel.eval_benchmark
```

---

## Example Results

Three pre-trained architectures were used to validate the pipeline on the pitting dataset. All use ImageNet weights with a frozen backbone — only the classification head and the last feature stage are fine-tuned.

| Model | ROC-AUC | F1 Score | Params |
|---|---|---|---|
| EfficientNet-B0 | 0.998 | 0.987 | ~5.3 M |
| ShuffleNetV2 x1.0 | **1.000** | **0.997** | ~2.3 M |
| SqueezeNet v1.1 | 0.999 | 0.991 | ~1.2 M |

<details>
<summary>Architecture Details</summary>

**EfficientNet-B0** — Compound-scaled architecture balancing depth, width and resolution. The last two feature blocks are unfrozen for domain adaptation.

**ShuffleNetV2 x1.0** — Channel-splitting and shuffling instead of group convolutions. Extremely fast on CPU due to the memory-access-friendly architecture. Last stage (`stage4 + conv5`) is fine-tuned.

**SqueezeNet v1.1** — Fire modules (squeeze + expand) reduce the parameter count to under 1.3 M while maintaining competitive accuracy. The final 1 × 1 Conv classifier is replaced with a 2-class head.

</details>

### Training Curves

**Validation Accuracy over Epochs**

![Validation Accuracy Progression](assets/plots/val_accuracy_progression.png)

**Training & Validation Accuracy**

![Training Accuracy](assets/plots/training_accuracy.png)

**Training & Validation Loss**

![Training Loss](assets/plots/training_loss.png)

**Model Comparison — ROC-AUC and F1**

![Model Comparison](assets/plots/model_comparison.png)

> Run `python generate_plots.py` to regenerate all plots from the result Excel files.

---

## Project Structure

```
Anomalie_Classification/
│
├── models/                         # One sub-package per architecture
│   ├── EfficientNet_B0/
│   │   ├── config.py               # Hyperparameters + paths
│   │   ├── model.py                # Network definition
│   │   ├── train.py                # Training loop
│   │   ├── eval.py                 # Evaluation + metrics export
│   │   └── eval_benchmark.py       # CPU latency benchmark
│   ├── ShuffleNetV2/               # same structure
│   └── SqueezenetV1_1/             # same structure
│
├── evaluation/
│   └── scripts/
│       ├── Classification_Evaluator.py   # ROC-AUC, F1, confusion matrix, PR curve
│       ├── Training_Tracker.py           # Per-epoch history → Excel
│       ├── Benchmark_Logger.py           # Latency + CPU/RAM metrics → Excel
│       └── Anomalie_Evaluator.py         # One-class / anomaly detection variant
│
├── data/
│   └── data_preparation_scripts/   # Preprocessing notebooks & scripts
│
├── results/                        # Per-model checkpoints & Excel reports
│   ├── EfficientNet_B0/V01_simp/
│   ├── ShuffleNetV2/V01/
│   └── SqueezenetV1_1/V01/
│
├── assets/plots/                   # Generated README plots
│
├── generate_plots.py               # Renders comparison plots from result files
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Setup & Installation

### Local

```bash
# 1. Clone the repository
git clone <repo-url>
cd Anomalie_Classification

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Dataset

The pipeline expects images split into class subfolders:

```
data/
└── Dataset/
    ├── train/
    │   ├── normal/
    │   └── defect/
    ├── validation/
    │   ├── normal/
    │   └── defect/
    └── test/
        ├── normal/
        └── defect/
```

Update `TRAIN_DIR`, `VAL_DIR`, and `TEST_DIR` in each model's `config.py` to point to your dataset.

---

## How to Run

All scripts run as Python modules from the project root so that the shared `evaluation/` package is on the import path.

```bash
# Training
python -m models.EfficientNet_B0.train
python -m models.ShuffleNetV2.train
python -m models.SqueezenetV1_1.train

# Evaluation (metrics + Excel export)
python -m models.EfficientNet_B0.eval
python -m models.ShuffleNetV2.eval
python -m models.SqueezenetV1_1.eval

# CPU inference benchmark
python -m models.EfficientNet_B0.eval_benchmark
python -m models.ShuffleNetV2.eval_benchmark
python -m models.SqueezenetV1_1.eval_benchmark

# Regenerate README plots
python generate_plots.py
```

---

## Docker — Reproducible CPU Benchmark

The Docker setup enforces fixed CPU and memory limits to simulate edge hardware (4 cores, 2 GB RAM, no GPU) — making benchmark results reproducible regardless of host machine.

```bash
# Build the image
docker compose build

# Run the container interactively
docker compose run benchmark

# Inside the container: run a benchmark
python -m models.EfficientNet_B0.eval_benchmark

# Or with explicit resource limits
docker run --rm \
  --cpus="4.0" \
  --memory="2g" \
  -e CUDA_VISIBLE_DEVICES="-1" \
  -v "${PWD}:/app" \
  -w /app \
  anomalie_classification-benchmark \
  python -m models.ShuffleNetV2.eval_benchmark
```

---

## Technologies

- **Deep Learning:** PyTorch, torchvision
- **Evaluation:** scikit-learn (AUC, F1, confusion matrix, PR curve)
- **Reporting:** pandas, openpyxl (multi-sheet Excel export)
- **Benchmarking:** psutil (CPU + RAM monitoring), threading, Docker
- **Visualisation:** matplotlib
