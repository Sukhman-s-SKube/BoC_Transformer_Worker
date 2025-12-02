# BoC Policy Decision Classifier (GPU XGBoost Worker)

* Disclaimer * This part of the project (The whole model trainer) is VIBE CODED! The main
project was to show off the infrastructure and data engineering skill required to build a concept such as this.

Celery worker that trains, evaluates, stores, and serves an XGBoost-based classifier predicting whether the Bank of Canada (BoC) will cut, hold, or raise its policy rate. Training runs on GPU-accelerated XGBoost (`tree_method=gpu_hist`, `predictor=gpu_predictor`); inference is always forced to CPU so the resulting boosters can run on any cluster node without GPU access.

---

## Overview

- **Source data**: ClickHouse table `${CH_DB}.${CH_TABLE}` populated by Dagster (`assemble_macro_daily_row`).
- **Model**: `xgboost.XGBClassifier` trained on engineered statistics from trailing 90-day macro windows; labels are derived from future policy rate deltas with configurable tolerance.
- **GPU/CPU split**: training leverages the local GPU if available; prediction/evaluation explicitly switch the booster to the CPU predictor.
- **Artifacts**: pickled payloads containing the raw booster bytes plus metadata (feature stats, class weights, early-stopping history).

## Requirements

- Python 3.9+
- CUDA-enabled GPU (optional for training; inference does not require CUDA).
- Dependencies: see `requirements.txt` (`xgboost`, `scikit-learn`, `clickhouse-connect`, etc.).

## Configure

Environment variables (see `.env` sample):

- `CH_*` for ClickHouse connection.
- `WRITE_EVAL_METRICS` (`true`/`false`): append evaluation results to ClickHouse.
- `EVAL_METRICS_TABLE`: ClickHouse table name for evaluation rows (defaults to `boc_model_eval_rows`).
- `S3_BUCKET`, `MODELS_BUCKET`, `AWS_*` for artifact storage.
- `MODEL_RELOAD_URL`, `MODEL_RELOAD_TIMEOUT` (seconds) to trigger a webhook (default `http://10.0.0.251/api/serve/reload`) after every successful model upload so the web server can pull the latest booster.
- `RATE_MOVE_TOL`, `FEATURE_COLUMNS`, `BASE_FEATURE_NAMES`, `RECENCY_HALF_LIFE_DAYS` for label/feature tweaks.
- `XGB_TREE_METHOD` (default `gpu_hist`) and `XGB_TRAIN_PREDICTOR` (default `gpu_predictor`) override training behaviour.

## Run

```bash
pip install -r requirements.txt
celery -A trainer_worker.app worker -l INFO --concurrency=1 -Q training,inference,evaluation,celery
```

- Windows: add `-P solo`.

## Tasks

- `trainer.train_xgb_from_io`: loads ClickHouse windows, engineers features, applies GPU-accelerated training with class and recency weighting, stores booster in S3, and pings the reload webhook once the upload succeeds.
- `trainer.predict_xgb_from_io`: loads booster, switches to CPU predictor, scores the latest window, returns probabilities, drift stats, and sample outputs.
- `trainer.eval_xgb_from_io`: evaluates boosters across a date range with CPU inference, reporting accuracy, balanced accuracy, macro F1, log-loss, drift stats, and per-date metrics for every evaluated window.

## Artifact Format

```json
{
  "booster": <bytes>,
  "meta": {
    "arch": "XGBoostClassifier",
    "seq_len": 90,
    "horizon": 30,
    "engineered_feature_names": [...],
    "class_labels": ["cut", "hold", "raise"],
    "label_tolerance": 0.0125,
    "train_metrics": {...},
    "val_metrics": {...},
    "baseline_metrics": {...},
    "class_weights": {...},
    "train_class_distribution": {...},
    "feature_stats": {
      "mean": [...], "std": [...], "min": [...], "max": [...],
      "clip_min": [...], "clip_max": [...]
    },
    "best_iteration": <int>,
    "evals_result": {
      "validation_0": {"logloss": [...], ...},
      "validation_1": {"logloss": [...], ...}
    },
    "dates": {"train_start": "YYYY-MM-DD", ...},
    "created_utc": "YYYYMMDDTHHMMSSZ"
  }
}
```

`best_iteration` is honoured in prediction/evaluation; if absent we fall back to the latest trees.

## Smoke Tests

Use environment variables to run quick checks:

```bash
# Inspect available windows
SMOKE_ACTION=check python trainer_worker.py

# Kick off training via Celery
SMOKE_ACTION=train python trainer_worker.py

# Run prediction for a specific date
SMOKE_ACTION=predict SMOKE_MODEL_KEY="boc_policy_classifier/xgb_latest.pkl" SMOKE_DATE=2025-01-08 python trainer_worker.py
```

## Notes

- Evaluation responses include a ``per_date`` array with a row per evaluation window; surface these in dashboards or persist them to ClickHouse if desired.
- When `WRITE_EVAL_METRICS=true`, the worker creates (if needed) the ClickHouse table and appends one summary row plus a row per evaluation window after each evaluation run.
- Inference always uses the CPU predictor (`booster.set_param({'predictor': 'cpu_predictor'})`).
- Ensure the CUDA toolkit and compatible XGBoost build are installed if you intend to train on GPU.
- Retrain models after changing feature sets, tolerance, window sizes, or tree parameters.
