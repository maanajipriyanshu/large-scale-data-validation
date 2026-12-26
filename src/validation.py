"""Validation rules for synthetic sensor records.

Each rule returns a boolean Series aligned to the input DataFrame index.
"""
import numpy as np
import pandas as pd

from .data_generation import N_SENSORS, STATUSES

REQUIRED_COLUMNS = {
    "record_id",
    "sensor_id",
    "timestamp",
    "value",
    "status",
}


def _require_columns(df):
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def normalise_status(df):
    """Return a copy with status values trimmed and converted to uppercase."""
    _require_columns(df)
    out = df.copy()
    out["status"] = out["status"].astype("string").str.strip().str.upper()
    return out


def _numeric(series):
    """Convert a Series for validation without changing the source DataFrame."""
    return pd.to_numeric(series, errors="coerce")


def rejection_masks(df):
    """Return row-level validation masks in rejection-priority order.

    Exact duplicates are evaluated after status normalisation, so values such
    as ' ok ', 'ok', and 'OK' are treated consistently.
    """
    _require_columns(df)
    checked = normalise_status(df)

    # Exact duplicate rows are detected after harmless status formatting
    # differences have been normalised.
    duplicate = checked.duplicated()

    # Validate IDs numerically, but do not silently modify the source values.
    record_id_num = _numeric(checked["record_id"])
    sensor_id_num = _numeric(checked["sensor_id"])

    record_id_missing = checked["record_id"].isna()
    record_id_valid = (
        record_id_num.notna()
        & np.isfinite(record_id_num)
        & record_id_num.mod(1).eq(0)
    )
    invalid_record_id = ~record_id_missing & ~record_id_valid

    sensor_id_missing = checked["sensor_id"].isna()
    sensor_id_valid = (
        sensor_id_num.notna()
        & np.isfinite(sensor_id_num)
        & sensor_id_num.mod(1).eq(0)
        & sensor_id_num.between(1, N_SENSORS)
    )
    invalid_sensor_id = ~sensor_id_missing & ~sensor_id_valid

    # Repeated valid IDs with different record contents are conflicts.
    conflicting = pd.Series(False, index=checked.index, dtype=bool)
    eligible_ids = record_id_num.loc[
        ~duplicate & record_id_valid
    ]
    conflicting.loc[eligible_ids.index] = eligible_ids.duplicated(keep=False)

    timestamp_missing = checked["timestamp"].isna()
    parsed_timestamp = pd.to_datetime(
    checked["timestamp"],
    errors="coerce",
    format="mixed"
)
    invalid_timestamp = ~timestamp_missing & parsed_timestamp.isna()

    value_num = _numeric(checked["value"])
    value_missing = checked["value"].isna()
    value_finite = value_num.notna() & np.isfinite(value_num)
    invalid_value = ~value_missing & ~value_finite
    non_positive_value = value_finite & value_num.le(0)

    return {
        "exact_duplicate": duplicate.astype(bool),
        "missing_record_id": record_id_missing.astype(bool),
        "invalid_record_id": invalid_record_id.astype(bool),
        "conflicting_record_id": conflicting.astype(bool),
        "missing_sensor_id": sensor_id_missing.astype(bool),
        "invalid_sensor_id": invalid_sensor_id.astype(bool),
        "missing_timestamp": timestamp_missing.astype(bool),
        "invalid_timestamp": invalid_timestamp.astype(bool),
        "invalid_status": (~checked["status"].isin(STATUSES)).astype(bool),
        "missing_value": value_missing.astype(bool),
        "invalid_value": invalid_value.astype(bool),
        "non_positive_value": non_positive_value.astype(bool),
    }


def quality_report(df):
    """Return counts for every rule; one row may violate multiple rules."""
    masks = rejection_masks(df)
    return {name: int(mask.sum()) for name, mask in masks.items()}
