# Model Cheat Sheet

All commands are run from the **project root** (`Anomalie_Classification/`).

## Train

```bash
python -m models.EfficientNet_B0.train
python -m models.ShuffleNetV2.train
python -m models.SqueezenetV1_1.train
```

## Evaluate

```bash
python -m models.EfficientNet_B0.eval
python -m models.ShuffleNetV2.eval
python -m models.SqueezenetV1_1.eval
```

## CPU Benchmark

```bash
python -m models.EfficientNet_B0.eval_benchmark
python -m models.ShuffleNetV2.eval_benchmark
python -m models.SqueezenetV1_1.eval_benchmark
```

## Docker Benchmark (controlled CPU + RAM limits)

```bash
docker compose build
docker compose run benchmark

# Inside the container:
python -m models.ShuffleNetV2.eval_benchmark
```
