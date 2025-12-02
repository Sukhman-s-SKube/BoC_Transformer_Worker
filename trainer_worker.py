
# trainer_worker.py
import os
import math
import pickle
import logging
from typing import Optional, Dict, Tuple, List
from datetime import datetime, timezone, date, timedelta

from dateutil.relativedelta import relativedelta
from dotenv import load_dotenv

import boto3
import numpy as np
import pandas as pd
import requests
from celery import Celery
from kombu import Queue

import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, confusion_matrix
from clickhouse_connect import get_client

# -------------------- env & logging --------------------
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("trainer")

# -------------------- Celery --------------------
BROKER_URL = os.getenv("REDIS_BROKER_URL")
BACKEND_URL = os.getenv("CELERY_BACKEND_URL", "rpc://")

app = Celery("trainer", broker=BROKER_URL, backend=BACKEND_URL)
app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json", "pickle"],
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_time_limit=3600,
    task_soft_time_limit=3300,
    broker_connection_retry_on_startup=True,
    task_default_queue=os.getenv("CELERY_DEFAULT_QUEUE", "celery"),
    task_default_exchange="celery",
    task_default_routing_key="celery",
    task_queues=(
        Queue("training"),
        Queue("inference"),
        Queue("evaluation"),
        Queue("celery"),
    ),
    task_routes={
        "trainer.train_xgb_from_io": {"queue": "training"},
        "trainer.predict_xgb_from_io": {"queue": "inference"},
        "trainer.eval_xgb_from_io": {"queue": "evaluation"},
    },
)

# -------------------- S3/MinIO --------------------
AWS_ENDPOINT_URL = os.getenv("AWS_ENDPOINT_URL")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET_DEFAULT = os.getenv("S3_BUCKET", "dagster")
MODELS_BUCKET_DEFAULT = os.getenv("MODELS_BUCKET", "models")
_MODEL_RELOAD_URL_DEFAULT = "http://10.0.0.251/api/serve/reload"
_MODEL_RELOAD_URL_RAW = os.getenv("MODEL_RELOAD_URL")
if _MODEL_RELOAD_URL_RAW is None:
    MODEL_RELOAD_URL = _MODEL_RELOAD_URL_DEFAULT
else:
    MODEL_RELOAD_URL = _MODEL_RELOAD_URL_RAW.strip()
if not MODEL_RELOAD_URL:
    MODEL_RELOAD_URL = None
_MODEL_RELOAD_TIMEOUT_RAW = os.getenv("MODEL_RELOAD_TIMEOUT")
try:
    MODEL_RELOAD_TIMEOUT = float(_MODEL_RELOAD_TIMEOUT_RAW) if _MODEL_RELOAD_TIMEOUT_RAW else 5.0
except ValueError:
    log.warning(
        "Invalid MODEL_RELOAD_TIMEOUT=%r; defaulting to 5 seconds.",
        _MODEL_RELOAD_TIMEOUT_RAW,
    )
    MODEL_RELOAD_TIMEOUT = 5.0

S3 = boto3.client(
    "s3",
    endpoint_url=AWS_ENDPOINT_URL,
    region_name=AWS_REGION,
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
)


def _s3_put_bytes(bucket: str, key: str, blob: bytes) -> None:
    S3.put_object(Bucket=bucket, Key=key, Body=blob)


def _notify_model_reload(model_bucket: str, model_key: str) -> None:
    if not MODEL_RELOAD_URL:
        log.debug("MODEL_RELOAD_URL not configured; skipping reload notification.")
        return
    payload = {"model_bucket": model_bucket, "model_key": model_key}
    try:
        response = requests.post(MODEL_RELOAD_URL, json=payload, timeout=MODEL_RELOAD_TIMEOUT)
        response.raise_for_status()
        log.info("Requested model reload via %s (status=%d)", MODEL_RELOAD_URL, response.status_code)
    except requests.RequestException as exc:
        log.warning("Failed to trigger model reload via %s: %s", MODEL_RELOAD_URL, exc)


# -------------------- ClickHouse configuration --------------------
CH_HOST = os.getenv("CH_HOST", "localhost")
CH_PORT = int(os.getenv("CH_PORT", "9000"))
CH_USER = os.getenv("CH_USER") or None
CH_PASS = os.getenv("CH_PASS") or None
CH_DB = os.getenv("CH_DB", "default")
CH_TABLE = os.getenv("CH_TABLE", "macro_daily")
CH_SECURE = os.getenv("CH_SECURE", "false").strip().lower() in {"1", "true", "yes"}

_DEFAULT_FEATURE_LIST = "rate,cpi,y2,y5,y10,spread_2_10,oil,unemploy"
FEATURE_COLUMNS = [c.strip() for c in os.getenv("FEATURE_COLUMNS", _DEFAULT_FEATURE_LIST).split(",") if c.strip()]
_DEFAULT_BASE_FEATURE_NAMES = [c.strip() for c in os.getenv("BASE_FEATURE_NAMES", ",".join(FEATURE_COLUMNS)).split(",") if c.strip()]

START_DATE = date(2015, 1, 1) + relativedelta(days=97)

CLASS_LABELS = ["cut", "hold", "raise"]
CLASS_TO_ID = {label: idx for idx, label in enumerate(CLASS_LABELS)}
DEFAULT_RATE_MOVE_TOL = float(os.getenv("RATE_MOVE_TOL", "0.0125"))
DEFAULT_TREE_METHOD = os.getenv("XGB_TREE_METHOD", "gpu_hist")
DEFAULT_TRAIN_PREDICTOR = os.getenv("XGB_TRAIN_PREDICTOR", "gpu_predictor")


# -------------------- helpers --------------------

def first_of_three_months_ago_today_toronto() -> date:
    now_local = datetime.now().astimezone()
    three_ago = (now_local - relativedelta(months=3)).date()
    return three_ago.replace(day=1)


def _get_clickhouse_client():
    return get_client(
        host=CH_HOST,
        port=CH_PORT,
        username=CH_USER,
        password=CH_PASS,
        database=CH_DB,
        secure=CH_SECURE,
    )


def _fetch_macro_dataframe(start: Optional[date], end: Optional[date], horizon: int) -> pd.DataFrame:
    client = _get_clickhouse_client()
    try:
        params: Dict[str, str] = {}
        conds: List[str] = []
        if start:
            conds.append("toDate(`date`) >= %(start)s")
            params["start"] = start.isoformat()
        fetch_end = end + timedelta(days=horizon) if end else None
        if fetch_end:
            conds.append("toDate(`date`) <= %(end)s")
            params["end"] = fetch_end.isoformat()
        column_clause = ", ".join(f"`{c}`" for c in FEATURE_COLUMNS)
        where_clause = f" WHERE {' AND '.join(conds)}" if conds else ""
        query = f"SELECT toDate(`date`) AS d, {column_clause} FROM {CH_TABLE}{where_clause} ORDER BY d ASC"
        df = client.query_df(query, parameters=params)
    finally:
        client.close()
    if df.empty:
        return df
    df = df.rename(columns={"d": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df.sort_values("date").drop_duplicates("date")
    df = df.set_index("date")
    full_range = pd.date_range(df.index.min(), df.index.max(), freq="D")
    df = df.reindex(full_range)
    df = df.sort_index()
    df = df.ffill().bfill()
    df = df.astype(np.float64)
    if df.isna().any().any():
        missing = df.columns[df.isna().any()].tolist()
        log.warning("NaNs remain in ClickHouse dataset after fill for columns %s; filling with zeros.", missing)
        df = df.fillna(0.0)
    df.index.name = "date"
    return df


def _create_windows(
    df: pd.DataFrame,
    seq_len: int,
    horizon: int,
    start_bound: Optional[date],
    end_bound: Optional[date],
    require_future: bool,
) -> Tuple[np.ndarray, Optional[np.ndarray], List[date]]:
    if df.empty:
        return np.zeros((0, seq_len, len(FEATURE_COLUMNS)), dtype=np.float32), None, []
    arr = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32, copy=True)
    dates = df.index.to_pydatetime()
    n = arr.shape[0]
    max_end = n - (horizon if require_future else 0)
    windows: List[np.ndarray] = []
    labels: List[float] = []
    window_dates: List[date] = []
    for end_idx in range(seq_len - 1, max_end):
        window_date = dates[end_idx].date()
        if start_bound and window_date < start_bound:
            continue
        if end_bound and window_date > end_bound:
            continue
        window = arr[end_idx - seq_len + 1 : end_idx + 1, :]
        if not np.isfinite(window).all():
            continue
        if require_future:
            future_idx = end_idx + horizon
            if future_idx >= n:
                break
            future_rate = arr[future_idx, 0]
            if not np.isfinite(future_rate):
                continue
            labels.append(float(future_rate))
        windows.append(window)
        window_dates.append(window_date)
    if not windows:
        empty = np.zeros((0, seq_len, arr.shape[1]), dtype=np.float32)
        if require_future:
            return empty, np.zeros((0,), dtype=np.float32), []
        return empty, None, []
    X = np.stack(windows, axis=0)
    if require_future:
        Y = np.array(labels, dtype=np.float32)
        return X, Y, window_dates
    return X, None, window_dates


def _latest_available_window_date() -> date:
    client = _get_clickhouse_client()
    try:
        df = client.query_df(f"SELECT toDate(max(`date`)) AS d FROM {CH_TABLE}")
    finally:
        client.close()
    if df.empty or df.iloc[0]["d"] is None:
        raise RuntimeError("ClickHouse table returned no rows; cannot determine latest date.")
    return pd.to_datetime(df.iloc[0]["d"]).date()


def _normalize_base_feature_names(feature_count: int, prefer: Optional[List[str]] = None) -> List[str]:
    if prefer and len(prefer) == feature_count:
        return list(prefer)
    if prefer and len(prefer) != feature_count:
        log.warning(
            "BASE_FEATURE_NAMES has %d entries but dataset has %d features; using generic names.",
            len(prefer),
            feature_count,
        )
    return [f"f{i:02d}" for i in range(feature_count)]


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or val == "":
        return default
    try:
        return float(val)
    except ValueError:
        log.warning("Invalid value for %s=%r; using default %.4f", name, val, default)
        return default


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or val == "":
        return default
    try:
        return int(val)
    except ValueError:
        log.warning("Invalid value for %s=%r; using default %d", name, val, default)
        return default


def _env_truthy(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _choose_label_tolerance(deltas: np.ndarray, default_tol: float) -> float:
    moves = np.sort(np.unique(np.abs(deltas[np.abs(deltas) > 1e-6])))
    if moves.size == 0:
        return float(default_tol)
    candidate = float(moves[0]) / 2.0
    lower = default_tol / 4.0
    upper = default_tol * 10.0
    return float(np.clip(candidate, lower, upper))


def _build_feature_matrix(X: np.ndarray, base_names: List[str]) -> Tuple[np.ndarray, List[str]]:
    if X.ndim != 3:
        raise ValueError(f"Expected X with ndim=3, got shape {getattr(X, 'shape', None)}")
    B, T, F = X.shape
    names = _normalize_base_feature_names(F, base_names)
    arr = X.astype(np.float64, copy=False)
    idx = np.arange(T, dtype=np.float64)
    centered = idx - np.mean(idx)
    denom = float(np.sum(centered ** 2)) or 1.0
    last = arr[:, -1, :]
    first = arr[:, 0, :]
    prev = arr[:, -2, :] if T > 1 else last
    mean_full = np.mean(arr, axis=1)
    std_full = np.std(arr, axis=1)
    min_full = np.min(arr, axis=1)
    max_full = np.max(arr, axis=1)
    slope_full = np.tensordot(arr, centered, axes=([1], [0])) / denom
    rng_full = max_full - min_full
    window7 = arr[:, -min(7, T):, :]
    window30 = arr[:, -min(30, T):, :]
    mean7 = np.mean(window7, axis=1)
    std7 = np.std(window7, axis=1)
    mean30 = np.mean(window30, axis=1)
    std30 = np.std(window30, axis=1)
    rng7 = np.max(window7, axis=1) - np.min(window7, axis=1)
    rng30 = np.max(window30, axis=1) - np.min(window30, axis=1)
    eps = 1e-6
    features: List[np.ndarray] = []
    feature_names: List[str] = []

    def push(name: str, value: np.ndarray) -> None:
        features.append(value.reshape(B, 1))
        feature_names.append(name)

    for i, base in enumerate(names):
        push(f"{base}_last", last[:, i])
        push(f"{base}_mean90", mean_full[:, i])
        push(f"{base}_std90", std_full[:, i])
        push(f"{base}_min90", min_full[:, i])
        push(f"{base}_max90", max_full[:, i])
        push(f"{base}_range90", rng_full[:, i])
        push(f"{base}_slope", slope_full[:, i])
        push(f"{base}_delta_last_first", last[:, i] - first[:, i])
        push(f"{base}_delta_last_prev", last[:, i] - prev[:, i])
        push(f"{base}_zscore_last", (last[:, i] - mean_full[:, i]) / (std_full[:, i] + eps))
        push(f"{base}_mean7", mean7[:, i])
        push(f"{base}_std7", std7[:, i])
        push(f"{base}_mean30", mean30[:, i])
        push(f"{base}_std30", std30[:, i])
        push(f"{base}_range7", rng7[:, i])
        push(f"{base}_range30", rng30[:, i])
        push(f"{base}_mom7", last[:, i] - mean7[:, i])
        push(f"{base}_mom30", last[:, i] - mean30[:, i])
        push(f"{base}_trend_ratio", slope_full[:, i] / (np.abs(mean_full[:, i]) + eps))
        push(f"{base}_vol_ratio", std7[:, i] / (std30[:, i] + eps))
    if names:
        rate_last = last[:, 0]
        rate_mean = mean_full[:, 0]
        rate_slope = slope_full[:, 0]
        for i, base in enumerate(names[1:], start=1):
            push(f"rate_minus_{base}_last", rate_last - last[:, i])
            push(f"rate_minus_{base}_mean", rate_mean - mean_full[:, i])
            push(f"rate_slope_minus_{base}", rate_slope - slope_full[:, i])

    mat = np.concatenate(features, axis=1).astype(np.float32, copy=False)
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    return mat, feature_names


def _make_labels(y_future: np.ndarray, last_rate: np.ndarray, tol: float) -> Tuple[np.ndarray, np.ndarray]:
    delta = (y_future - last_rate).astype(np.float32, copy=False)
    labels = np.full(delta.shape, CLASS_TO_ID["hold"], dtype=np.int64)
    labels[delta > tol] = CLASS_TO_ID["raise"]
    labels[delta < -tol] = CLASS_TO_ID["cut"]
    return labels, delta


def _compute_class_weights(labels: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    counts = np.bincount(labels, minlength=len(CLASS_LABELS)).astype(np.int64)
    total = counts.sum()
    weights = np.ones(len(CLASS_LABELS), dtype=np.float32)
    for idx, cnt in enumerate(counts):
        if cnt > 0:
            weights[idx] = total / (len(CLASS_LABELS) * float(cnt))
    if float(np.mean(weights)) != 0.0:
        weights = weights / np.mean(weights)
    class_counts = {CLASS_LABELS[i]: int(counts[i]) for i in range(len(CLASS_LABELS))}
    return weights, class_counts


def _classification_metrics(y_true: np.ndarray, proba: np.ndarray) -> Dict[str, object]:
    if y_true.size == 0 or proba.size == 0:
        return {
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "f1_macro": float("nan"),
            "log_loss": float("nan"),
            "per_class_f1": {label: float("nan") for label in CLASS_LABELS},
            "confusion_matrix": [[0 for _ in CLASS_LABELS] for _ in CLASS_LABELS],
        }

    y_true = y_true.astype(np.int64, copy=False)
    y_pred = np.argmax(proba, axis=1)
    labels = list(range(len(CLASS_LABELS)))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    accuracy = float(accuracy_score(y_true, y_pred))
    balanced = float(balanced_accuracy_score(y_true, y_pred))

    try:
        f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    except ValueError:
        f1_macro = float("nan")

    try:
        ll = float(log_loss(y_true, proba, labels=labels))
    except ValueError:
        ll = float("nan")

    try:
        per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
        per_class_f1 = {CLASS_LABELS[i]: float(per_class[i]) for i in range(len(per_class))}
    except ValueError:
        per_class_f1 = {label: float("nan") for label in CLASS_LABELS}

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "f1_macro": f1_macro,
        "log_loss": ll,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.astype(int).tolist(),
    }


def _baseline_metrics(y_true: np.ndarray) -> Dict[str, object]:
    if y_true.size == 0:
        return _classification_metrics(y_true, np.zeros((0, len(CLASS_LABELS)), dtype=np.float32))
    proba = np.zeros((y_true.shape[0], len(CLASS_LABELS)), dtype=np.float32)
    proba[:, CLASS_TO_ID["hold"]] = 1.0
    return _classification_metrics(y_true, proba)


def _maybe_write_eval_metrics(
    *,
    model_bucket: str,
    model_key: str,
    seq_len: int,
    horizon: int,
    start: date,
    end: date,
    n_dates: int,
    n_samples: int,
    metrics: Dict[str, object],
    pred_distribution: Dict[str, int],
    drift_stats: Optional[Dict[str, float]],
    per_date: List[Dict[str, object]],
    label_tolerance: float,
) -> None:
    if not _env_truthy("WRITE_EVAL_METRICS", False):
        return
    table = os.getenv("EVAL_METRICS_TABLE", "boc_model_eval_rows")
    if not table:
        return
    client = _get_clickhouse_client()
    try:
        client.command(f"""
        CREATE TABLE IF NOT EXISTS {table} (
            ts DateTime,
            model_bucket String,
            model_key String,
            seq_len UInt16,
            horizon UInt16,
            window_date Date,
            dataset_type LowCardinality(String),
            n UInt32,
            accuracy Float64,
            balanced_accuracy Float64,
            f1_macro Float64,
            log_loss Nullable(Float64),
            label_tolerance Float64,
            drift_mean Nullable(Float64),
            drift_max Nullable(Float64),
            predicted_distribution Map(String, UInt32)
        ) ENGINE = MergeTree
        ORDER BY (model_key, ts, window_date, dataset_type)
        """)

        ts = datetime.now(timezone.utc).replace(microsecond=0)
        summary_row = [
            ts,
            model_bucket,
            model_key,
            int(seq_len),
            int(horizon),
            end,
            "summary",
            int(n_samples),
            float(metrics.get("accuracy", float("nan"))),
            float(metrics.get("balanced_accuracy", float("nan"))),
            float(metrics.get("f1_macro", float("nan"))),
            float(metrics.get("log_loss", float("nan"))),
            float(label_tolerance),
            None if not drift_stats else drift_stats.get("mean"),
            None if not drift_stats else drift_stats.get("max"),
            {k: int(v) for k, v in pred_distribution.items()},
        ]
        rows = [summary_row]

        for entry in per_date:
            try:
                window_date = date.fromisoformat(entry["date"])
            except Exception:
                continue
            rows.append([
                ts,
                model_bucket,
                model_key,
                int(seq_len),
                int(horizon),
                window_date,
                "per_date",
                int(entry.get("n", 0)),
                float(entry.get("accuracy", float("nan"))),
                float(entry.get("balanced_accuracy", float("nan"))),
                float(entry.get("f1_macro", float("nan"))),
                None,
                float(label_tolerance),
                None,
                None,
                {k: int(v) for k, v in entry.get("predicted_distribution", {}).items()},
            ])

        client.insert(
            table,
            rows,
            column_names=[
                "ts",
                "model_bucket",
                "model_key",
                "seq_len",
                "horizon",
                "window_date",
                "dataset_type",
                "n",
                "accuracy",
                "balanced_accuracy",
                "f1_macro",
                "log_loss",
                "label_tolerance",
                "drift_mean",
                "drift_max",
                "predicted_distribution",
            ],
        )
    finally:
        client.close()


def load_model_from_s3(model_bucket: str, model_key: str) -> Tuple[xgb.Booster, dict]:
    obj = S3.get_object(Bucket=model_bucket, Key=model_key)
    payload = pickle.loads(obj["Body"].read())
    booster_bytes = payload.get("booster")
    if booster_bytes is None:
        raise RuntimeError("Model payload missing booster bytes. Retrain using the current pipeline.")
    booster = xgb.Booster()
    booster.load_model(bytearray(booster_bytes))
    meta = payload.get("meta", {}) or {}
    return booster, meta


def latest_model_key(model_bucket: str, model_prefix: str) -> Optional[str]:
    prefix = f"{model_prefix.rstrip('/')}/"
    cont = None
    keys: List[str] = []
    while True:
        kwargs = {"Bucket": model_bucket, "Prefix": prefix, "MaxKeys": 1000}
        if cont:
            kwargs["ContinuationToken"] = cont
        resp = S3.list_objects_v2(**kwargs)
        for obj in resp.get("Contents", []):
            if obj["Key"].endswith(".pkl"):
                keys.append(obj["Key"])
        if resp.get("IsTruncated"):
            cont = resp.get("NextContinuationToken")
        else:
            break
    if not keys:
        return None
    keys.sort()
    return keys[-1]


def _train_xgb_task(
    bucket: Optional[str] = None,
    io_prefix: str = "boc_io_manager",
    seq_len: int = 90,
    horizon: int = 30,
    cap_date: Optional[str] = None,
    start_date: Optional[str] = None,
    model_bucket: Optional[str] = None,
    model_prefix: str = "boc_policy_classifier",
    val_holdout_days: Optional[int] = None,
    recency_half_life_days: Optional[int] = None,
) -> Dict[str, object]:
    del bucket, io_prefix

    mdl_bucket = model_bucket or MODELS_BUCKET_DEFAULT

    start = START_DATE
    if start_date:
        try:
            start = max(start, date.fromisoformat(start_date))
        except ValueError:
            log.warning("Invalid start_date %r; using default %s", start_date, start)
    end = datetime.now().date() - timedelta(days=1)
    if cap_date:
        try:
            end = min(end, date.fromisoformat(cap_date))
        except ValueError:
            log.warning("Invalid cap_date %r; ignoring", cap_date)
    if end < start:
        raise ValueError(f"Cap date {end} is before start {start}")

    history_buffer_days = max(seq_len + horizon + 30, 150)
    fetch_start = start - timedelta(days=history_buffer_days)
    df = _fetch_macro_dataframe(fetch_start, end, horizon)
    if df.empty:
        raise RuntimeError("ClickHouse query returned no data for the requested range.")

    X_all, Y_all, window_dates = _create_windows(df, seq_len, horizon, start, end, require_future=True)
    if X_all.shape[0] == 0:
        raise RuntimeError("Insufficient data to assemble training windows from ClickHouse.")

    unique_dates = sorted(set(window_dates))
    n_dates = len(unique_dates)
    k = val_holdout_days if val_holdout_days is not None else max(7, int(math.ceil(0.12 * n_dates)))
    if k >= n_dates:
        k = max(1, n_dates - 1)
    val_dates = set(unique_dates[-k:]) if k > 0 else set()
    train_dates = set(unique_dates[:-k]) if k > 0 else set(unique_dates)

    train_idx = [i for i, d in enumerate(window_dates) if d in train_dates]
    val_idx = [i for i, d in enumerate(window_dates) if d in val_dates]

    if not train_idx:
        raise RuntimeError("No training samples available after applying date split.")
    if not val_idx:
        log.warning("Validation split empty; using last available window as validation sample.")
        val_idx = [train_idx[-1]]
        if len(train_idx) > 1:
            train_idx = train_idx[:-1]

    X_tr = X_all[train_idx]
    Y_tr = Y_all[train_idx]
    X_va = X_all[val_idx] if val_idx else None
    Y_va = Y_all[val_idx] if val_idx else None

    log.info("Train dataset: samples=%d, T=%d, F=%d", X_tr.shape[0], X_tr.shape[1], X_tr.shape[2])
    if X_va is not None:
        log.info("Val dataset:   samples=%d, T=%d, F=%d", X_va.shape[0], X_va.shape[1], X_va.shape[2])

    base_names = _normalize_base_feature_names(X_all.shape[2], FEATURE_COLUMNS)
    feat_tr, engineered_names = _build_feature_matrix(X_tr, base_names)
    feat_va = _build_feature_matrix(X_va, base_names)[0] if X_va is not None else None

    last_rate_tr = X_tr[:, -1, 0].astype(np.float32, copy=False)
    last_rate_va = X_va[:, -1, 0].astype(np.float32, copy=False) if X_va is not None else None

    tol = _choose_label_tolerance(Y_tr - last_rate_tr, DEFAULT_RATE_MOVE_TOL)
    y_tr_labels, rate_delta_tr = _make_labels(Y_tr, last_rate_tr, tol)
    if X_va is not None and Y_va is not None and last_rate_va is not None:
        y_va_labels, rate_delta_va = _make_labels(Y_va, last_rate_va, tol)
    else:
        y_va_labels = None
        rate_delta_va = None

    class_weights, class_counts = _compute_class_weights(y_tr_labels)

    def _recency_weights(indices: List[int]) -> Optional[np.ndarray]:
        if not recency_half_life_days or recency_half_life_days <= 0:
            return None
        weights = []
        for idx in indices:
            age = max(0, (end - window_dates[idx]).days)
            weights.append(float(0.5 ** (age / float(recency_half_life_days))))
        return np.array(weights, dtype=np.float32)

    base_train_weights = _recency_weights(train_idx)
    if base_train_weights is None:
        base_train_weights = np.ones_like(y_tr_labels, dtype=np.float32)
    train_weights = base_train_weights * class_weights[y_tr_labels]

    if y_va_labels is not None:
        base_val_weights = _recency_weights(val_idx)
        if base_val_weights is None:
            base_val_weights = np.ones_like(y_va_labels, dtype=np.float32)
        val_weights = base_val_weights * class_weights[y_va_labels]
    else:
        val_weights = None

    params = {
        "n_estimators": _env_int("XGB_N_ESTIMATORS", 1200),
        "learning_rate": _env_float("XGB_ETA", 0.03),
        "max_depth": _env_int("XGB_MAX_DEPTH", 5),
        "min_child_weight": _env_float("XGB_MIN_CHILD_WEIGHT", 2.0),
        "subsample": _env_float("XGB_SUBSAMPLE", 0.8),
        "colsample_bytree": _env_float("XGB_COLSAMPLE", 0.9),
        "gamma": _env_float("XGB_GAMMA", 0.0),
        "reg_lambda": _env_float("XGB_REG_LAMBDA", 2.0),
        "reg_alpha": _env_float("XGB_REG_ALPHA", 0.1),
    }

    model = xgb.XGBClassifier(
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        min_child_weight=params["min_child_weight"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        gamma=params["gamma"],
        reg_lambda=params["reg_lambda"],
        reg_alpha=params["reg_alpha"],
        objective="multi:softprob",
        num_class=len(CLASS_LABELS),
        tree_method=DEFAULT_TREE_METHOD,
        random_state=42,
        verbosity=0,
        n_jobs=_env_int("XGB_N_JOBS", 0) or None,
    )
    if DEFAULT_TRAIN_PREDICTOR and DEFAULT_TRAIN_PREDICTOR not in {"", "auto"}:
        try:
            model.set_params(predictor=DEFAULT_TRAIN_PREDICTOR)
        except ValueError:
            log.warning("XGBoost build does not support predictor=%s; ignoring.", DEFAULT_TRAIN_PREDICTOR)

    fit_kwargs: Dict[str, object] = {
        "sample_weight": train_weights,
        "verbose": False,
    }
    if feat_va is not None and y_va_labels is not None:
        fit_kwargs["eval_set"] = [(feat_va, y_va_labels)]

    model.fit(feat_tr, y_tr_labels, **fit_kwargs)

    booster = model.get_booster()
    best_iteration = getattr(model, "best_iteration", None)
    best_ntree_limit = getattr(model, "best_ntree_limit", None)
    evals_result = model.evals_result()

    train_proba = model.predict_proba(feat_tr)
    train_metrics = _classification_metrics(y_tr_labels, train_proba)

    if feat_va is not None and y_va_labels is not None:
        val_proba = model.predict_proba(feat_va)
        val_metrics = _classification_metrics(y_va_labels, val_proba)
    else:
        val_metrics = _classification_metrics(np.array([], dtype=np.int64), np.zeros((0, len(CLASS_LABELS)), dtype=np.float32))

    baseline_train = _baseline_metrics(y_tr_labels)
    baseline_val = _baseline_metrics(y_va_labels) if y_va_labels is not None else baseline_train

    feat_mean = np.mean(feat_tr, axis=0)
    feat_std = np.std(feat_tr, axis=0)
    feat_min = np.min(feat_tr, axis=0)
    feat_max = np.max(feat_tr, axis=0)
    clip_margin = np.maximum((feat_max - feat_min) * 0.05, 1e-4)
    clip_min = feat_min - clip_margin
    clip_max = feat_max + clip_margin

    evals_serializable = {
        k: {m: [float(x) for x in vals] for m, vals in v.items()}
        for k, v in evals_result.items()
    }

    class_weights_map = {CLASS_LABELS[i]: float(class_weights[i]) for i in range(len(CLASS_LABELS))}
    rate_delta_stats = {
        "min": float(rate_delta_tr.min()),
        "max": float(rate_delta_tr.max()),
        "mean": float(rate_delta_tr.mean()),
        "std": float(rate_delta_tr.std()),
    }

    ts = datetime.utcnow().replace(tzinfo=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    key = f"{model_prefix.rstrip('/')}/xgb_{ts}.pkl"
    payload = {
        "booster": booster.save_raw("json"),
        "meta": {
            "arch": "XGBoostClassifier",
            "seq_len": int(seq_len),
            "horizon": int(horizon),
            "num_raw_features": int(X_all.shape[2]),
            "base_feature_names": base_names,
            "engineered_feature_names": engineered_names,
            "class_labels": CLASS_LABELS,
            "label_tolerance": float(tol),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "baseline_metrics": {
                "train": baseline_train,
                "val": baseline_val,
            },
            "class_weights": class_weights_map,
            "train_class_distribution": class_counts,
            "feature_stats": {
                "mean": feat_mean.astype(float).tolist(),
                "std": feat_std.astype(float).tolist(),
                "min": feat_min.astype(float).tolist(),
                "max": feat_max.astype(float).tolist(),
                "clip_min": clip_min.astype(float).tolist(),
                "clip_max": clip_max.astype(float).tolist(),
            },
            "train_rate_delta_stats": rate_delta_stats,
            "best_iteration": None if best_iteration is None else int(best_iteration),
            "best_ntree_limit": None if best_ntree_limit is None else int(best_ntree_limit),
            "xgb_params": {k: float(v) if isinstance(v, (int, float)) else v for k, v in params.items()},
            "evals_result": evals_serializable,
            "dates": {
                "train_start": window_dates[train_idx[0]].isoformat(),
                "train_end": window_dates[train_idx[-1]].isoformat(),
                "val_start": None if not val_idx else window_dates[val_idx[0]].isoformat(),
                "val_end": None if not val_idx else window_dates[val_idx[-1]].isoformat(),
            },
            "recency_half_life_days": None if not recency_half_life_days else int(recency_half_life_days),
            "created_utc": ts,
        },
    }
    blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    _s3_put_bytes(mdl_bucket, key, blob)
    log.info("Uploaded model to s3://%s/%s", mdl_bucket, key)
    _notify_model_reload(mdl_bucket, key)

    return {
        "status": "ok",
        "n_samples": int(X_tr.shape[0] + (X_va.shape[0] if X_va is not None else 0)),
        "seq_len": int(seq_len),
        "features": int(X_all.shape[2]),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "model_bucket": mdl_bucket,
        "model_key": key,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "baseline_metrics": {
            "train": baseline_train,
            "val": baseline_val,
        },
        "class_distribution": class_counts,
        "class_weights": class_weights_map,
        "label_tolerance": float(tol),
    }


def _predict_with_booster(booster: xgb.Booster, features: np.ndarray, best_iteration: Optional[int]) -> np.ndarray:
    booster.set_param({"predictor": "cpu_predictor"})
    dmat = xgb.DMatrix(features)
    if best_iteration is not None and best_iteration >= 0:
        ntree_limit = int(best_iteration) + 1
        proba = booster.predict(dmat, ntree_limit=ntree_limit)
    else:
        proba = booster.predict(dmat)
    if proba.ndim == 1:
        proba = proba.reshape(-1, len(CLASS_LABELS))
    return proba


def _predict_xgb_task(
    bucket: Optional[str] = None,
    io_prefix: str = "boc_io_manager",
    model_bucket: Optional[str] = None,
    model_prefix: str = "boc_policy_classifier",
    model_key: Optional[str] = None,
    date_str: Optional[str] = None,
    seq_len: int = 90,
) -> Dict[str, object]:
    del bucket, io_prefix

    mdl_bucket = model_bucket or MODELS_BUCKET_DEFAULT

    key = model_key or latest_model_key(mdl_bucket, model_prefix)
    if not key:
        raise RuntimeError("No model found in models bucket/prefix.")
    booster, meta = load_model_from_s3(mdl_bucket, key)
    expected_seq_len = int(meta.get("seq_len", seq_len))
    horizon = int(meta.get("horizon", 30))
    base_names = meta.get("base_feature_names") or FEATURE_COLUMNS
    feature_stats = meta.get("feature_stats", {})
    clip_min = np.array(feature_stats.get("clip_min") or [], dtype=np.float32)
    clip_max = np.array(feature_stats.get("clip_max") or [], dtype=np.float32)
    feature_mean = np.array(feature_stats.get("mean") or [], dtype=np.float32)
    feature_std = np.array(feature_stats.get("std") or [], dtype=np.float32)
    best_iteration = meta.get("best_iteration")
    if best_iteration is not None:
        best_iteration = int(best_iteration)
    else:
        best_ntree_limit = meta.get("best_ntree_limit")
        if best_ntree_limit is not None:
            best_iteration = int(best_ntree_limit) - 1

    if date_str:
        target_date = date.fromisoformat(date_str)
    else:
        target_date = _latest_available_window_date()

    fetch_buffer_days = max(expected_seq_len + horizon + 30, 150)
    fetch_start = target_date - timedelta(days=fetch_buffer_days)
    df = _fetch_macro_dataframe(fetch_start, target_date, 0)
    if df.empty:
        raise RuntimeError("No data returned from ClickHouse for inference window.")

    X_win, _, window_dates = _create_windows(
        df, expected_seq_len, horizon, target_date, target_date, require_future=False
    )

    if X_win.shape[0] == 0:
        X_all, _, dates_all = _create_windows(df, expected_seq_len, horizon, None, target_date, require_future=False)
        if X_all.shape[0] == 0:
            raise RuntimeError(f"Insufficient history to build a {expected_seq_len}-day window ending {target_date}.")
        X_win = X_all[-1:]
        window_dates = [dates_all[-1]]
        target_date = window_dates[0]

    feats, _ = _build_feature_matrix(X_win, base_names)
    if clip_min.size == feats.shape[1]:
        feats = np.maximum(feats, clip_min)
    if clip_max.size == feats.shape[1]:
        feats = np.minimum(feats, clip_max)
    drift_score = None
    if feature_mean.size == feats.shape[1] and feature_std.size == feats.shape[1]:
        denom = np.where(feature_std == 0.0, 1.0, feature_std)
        drift_score = np.mean(np.abs(feats - feature_mean) / denom, axis=1)

    proba = _predict_with_booster(booster, feats, best_iteration)
    pred_idx = np.argmax(proba, axis=1)
    pred_labels = [CLASS_LABELS[int(i)] for i in pred_idx]
    last_rate = X_win[:, -1, 0].astype(np.float32, copy=False)

    sample = []
    for i in range(min(10, proba.shape[0])):
        sample.append({
            "label": pred_labels[i],
            "probabilities": {CLASS_LABELS[j]: float(proba[i, j]) for j in range(proba.shape[1])},
            "drift_score": None if drift_score is None else float(drift_score[i]),
            "last_rate": float(last_rate[i]),
            "window_date": window_dates[i].isoformat() if i < len(window_dates) else target_date.isoformat(),
        })

    pred_counts: Dict[str, int] = {}
    unique, counts = np.unique(pred_idx, return_counts=True)
    for idx, cnt in zip(unique, counts):
        pred_counts[CLASS_LABELS[int(idx)]] = int(cnt)

    result = {
        "status": "ok",
        "date": target_date.isoformat(),
        "n_scored": int(proba.shape[0]),
        "model_bucket": mdl_bucket,
        "model_key": key,
        "class_labels": CLASS_LABELS,
        "pred_sample_first10": sample,
        "predicted_distribution": pred_counts,
        "seq_len": int(expected_seq_len),
        "label_tolerance": float(meta.get("label_tolerance", DEFAULT_RATE_MOVE_TOL)),
    }
    if drift_score is not None and drift_score.size > 0:
        result["drift_score_mean"] = float(np.mean(drift_score))
        result["drift_score_max"] = float(np.max(drift_score))
    return result


def _eval_xgb_task(
    bucket: Optional[str] = None,
    io_prefix: str = "boc_io_manager",
    seq_len: int = 90,
    horizon: int = 30,
    cap_date: Optional[str] = None,
    start_date: Optional[str] = None,
    model_bucket: Optional[str] = None,
    model_prefix: str = "boc_policy_classifier",
    model_key: Optional[str] = None,
) -> Dict[str, object]:
    del bucket, io_prefix

    mdl_bucket = model_bucket or MODELS_BUCKET_DEFAULT

    key = model_key or latest_model_key(mdl_bucket, model_prefix)
    if not key:
        raise RuntimeError("No model found in models bucket/prefix.")
    booster, meta = load_model_from_s3(mdl_bucket, key)
    expected_seq_len = int(meta.get("seq_len", seq_len))
    expected_horizon = int(meta.get("horizon", horizon))
    base_names = meta.get("base_feature_names") or FEATURE_COLUMNS
    feature_stats = meta.get("feature_stats", {})
    clip_min = np.array(feature_stats.get("clip_min") or [], dtype=np.float32)
    clip_max = np.array(feature_stats.get("clip_max") or [], dtype=np.float32)
    feature_mean = np.array(feature_stats.get("mean") or [], dtype=np.float32)
    feature_std = np.array(feature_stats.get("std") or [], dtype=np.float32)
    best_iteration = meta.get("best_iteration")
    if best_iteration is not None:
        best_iteration = int(best_iteration)
    else:
        best_ntree_limit = meta.get("best_ntree_limit")
        if best_ntree_limit is not None:
            best_iteration = int(best_ntree_limit) - 1
    tol = float(meta.get("label_tolerance", DEFAULT_RATE_MOVE_TOL))

    start = date.fromisoformat(start_date) if start_date else START_DATE
    end = datetime.now().date() - timedelta(days=1)
    if cap_date:
        try:
            end = min(end, date.fromisoformat(cap_date))
        except ValueError:
            log.warning("Invalid cap_date %r; ignoring", cap_date)
    if end < start:
        raise ValueError(f"Cap date {end} is before start {start}")

    history_buffer_days = max(expected_seq_len + expected_horizon + 30, 150)
    fetch_start = start - timedelta(days=history_buffer_days)
    df = _fetch_macro_dataframe(fetch_start, end, expected_horizon)
    if df.empty:
        raise RuntimeError("ClickHouse query returned no data to evaluate.")

    X_all, Y_all, window_dates = _create_windows(df, expected_seq_len, expected_horizon, start, end, require_future=True)
    if X_all.shape[0] == 0:
        raise RuntimeError("No evaluation windows available for the requested range.")

    base_names = _normalize_base_feature_names(X_all.shape[2], base_names)
    feats, _ = _build_feature_matrix(X_all, base_names)
    if clip_min.size == feats.shape[1]:
        feats = np.maximum(feats, clip_min)
    if clip_max.size == feats.shape[1]:
        feats = np.minimum(feats, clip_max)

    last_rate = X_all[:, -1, 0].astype(np.float32, copy=False)
    y_labels, _ = _make_labels(Y_all, last_rate, tol)
    proba = _predict_with_booster(booster, feats, best_iteration)

    drift = None
    if feature_mean.size == feats.shape[1] and feature_std.size == feats.shape[1]:
        denom = np.where(feature_std == 0.0, 1.0, feature_std)
        drift = np.mean(np.abs(feats - feature_mean) / denom, axis=1)

    metrics_all = _classification_metrics(y_labels, proba)
    baseline_all = _baseline_metrics(y_labels)

    indices_by_date: Dict[date, List[int]] = {}
    for idx, d in enumerate(window_dates):
        indices_by_date.setdefault(d, []).append(idx)

    per_date: List[Dict[str, object]] = []
    pred_idx = np.argmax(proba, axis=1)
    for d in sorted(indices_by_date.keys()):
        idxs = indices_by_date[d]
        md = _classification_metrics(y_labels[idxs], proba[idxs])
        subset_counts = np.bincount(pred_idx[idxs], minlength=len(CLASS_LABELS))
        per_date.append({
            "date": d.isoformat(),
            "n": int(len(idxs)),
            "accuracy": md.get("accuracy"),
            "balanced_accuracy": md.get("balanced_accuracy"),
            "f1_macro": md.get("f1_macro"),
            "predicted_distribution": {CLASS_LABELS[i]: int(subset_counts[i]) for i in range(len(CLASS_LABELS))},
        })

    pred_totals = np.bincount(pred_idx, minlength=len(CLASS_LABELS)).astype(int)
    pred_distribution = {CLASS_LABELS[i]: int(pred_totals[i]) for i in range(len(CLASS_LABELS))}

    drift_stats = None
    if drift is not None:
        drift_stats = {
            "mean": float(np.mean(drift)),
            "max": float(np.max(drift)),
        }

    _maybe_write_eval_metrics(
        model_bucket=mdl_bucket,
        model_key=key,
        seq_len=expected_seq_len,
        horizon=expected_horizon,
        start=start,
        end=end,
        n_dates=len(indices_by_date),
        n_samples=int(y_labels.shape[0]),
        metrics=metrics_all,
        pred_distribution=pred_distribution,
        drift_stats=drift_stats,
        per_date=per_date,
        label_tolerance=tol,
    )

    return {
        "status": "ok",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "n_dates": int(len(indices_by_date)),
        "n_samples": int(y_labels.shape[0]),
        "model_bucket": mdl_bucket,
        "model_key": key,
        "metrics": metrics_all,
        "baseline_metrics": baseline_all,
        "predicted_distribution": pred_distribution,
        "per_date": per_date,
        "label_tolerance": float(tol),
        "drift_stats": drift_stats,
    }


# -------------------- Celery task wrappers --------------------
@app.task(name="trainer.train_xgb_from_io", autoretry_for=(Exception,), retry_backoff=True)
def train_xgb_from_io(**kwargs):
    return _train_xgb_task(**kwargs)


@app.task(name="trainer.predict_xgb_from_io", autoretry_for=(Exception,), retry_backoff=True)
def predict_xgb_from_io(**kwargs):
    return _predict_xgb_task(**kwargs)


@app.task(name="trainer.eval_xgb_from_io", autoretry_for=(Exception,), retry_backoff=True)
def eval_xgb_from_io(**kwargs):
    return _eval_xgb_task(**kwargs)


# -------------------- optional smoke CLI --------------------
if __name__ == "__main__":
    action = os.getenv("SMOKE_ACTION", "predict")
    if action == "check":
        seq_len_env = int(os.getenv("SEQ_LEN", 90))
        horizon_env = int(os.getenv("HORIZON", 30))
        cap = datetime.now().date() - timedelta(days=1)
        df = _fetch_macro_dataframe(START_DATE - timedelta(days=seq_len_env + horizon_env + 30), cap, horizon_env)
        print({
            "start": START_DATE.isoformat(),
            "end": cap.isoformat(),
            "n_rows": 0 if df.empty else int(df.shape[0]),
            "columns": list(df.columns) if not df.empty else [],
        })
    elif action == "predict":
        mk = os.getenv("SMOKE_MODEL_KEY")
        ds = os.getenv("SMOKE_DATE")
        out = _predict_xgb_task(model_key=mk, date_str=ds)
        print(out)
    elif action == "train":
        kwargs: Dict[str, object] = {}
        sd = os.getenv("START_DATE")
        if sd:
            kwargs["start_date"] = sd
        res = train_xgb_from_io.delay(**kwargs)
        print({"task_id": res.id, "kwargs": kwargs})
    elif action == "eval":
        mk = os.getenv("SMOKE_MODEL_KEY")
        kwargs = {"model_key": mk} if mk else {}
        res = eval_xgb_from_io.delay(**kwargs)
        print({"task_id": res.id})
