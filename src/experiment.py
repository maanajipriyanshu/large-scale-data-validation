"""Controlled experiment comparing sensor anomaly-detection rules.

The data are synthetic. Each sensor has its own baseline and noise level.
The experiment compares a fixed rule, a global robust Z-score, and a
per-sensor robust Z-score against the known injected error labels.
"""
from math import erfc, sqrt

import numpy as np
import pandas as pd

ERROR_TYPES = ["sign_flip", "times_ten", "spike"]
REQUIRED_COLUMNS = {"sensor_id", "value", "error"}


def make_data(
    seed,
    n_rows=200_000,
    n_sensors=500,
    error_rate=0.01,
    spike_size=5.0,
):
    """Generate sensor readings with known injected errors.

    Each of the three error types is assigned to approximately
    `error_rate` of all rows. The total injected-error fraction is therefore
    approximately `3 * error_rate`.

    `spike_size` is the magnitude of a spike in units of that sensor's
    generated standard deviation.
    """
    if not isinstance(n_rows, (int, np.integer)) or isinstance(n_rows, bool) or n_rows <= 0:
        raise ValueError("n_rows must be a positive integer.")
    if not isinstance(n_sensors, (int, np.integer)) or isinstance(n_sensors, bool) or n_sensors <= 0:
        raise ValueError("n_sensors must be a positive integer.")
    if not np.isfinite(error_rate) or error_rate < 0 or 3 * error_rate > 1:
        raise ValueError("error_rate must be >= 0 and 3 * error_rate <= 1.")
    if not np.isfinite(spike_size) or spike_size < 0:
        raise ValueError("spike_size must be finite and >= 0.")

    rng = np.random.default_rng(seed)
    sensor_mean = rng.uniform(20, 80, n_sensors)
    sensor_sd = rng.uniform(1, 5, n_sensors)
    sensor = rng.integers(0, n_sensors, n_rows)
    value = rng.normal(sensor_mean[sensor], sensor_sd[sensor])

    draw = rng.random(n_rows)
    error = np.full(n_rows, "none", dtype=object)

    for i, name in enumerate(ERROR_TYPES):
        lower = i * error_rate
        upper = (i + 1) * error_rate
        error[(draw >= lower) & (draw < upper)] = name

    sign_flip = error == "sign_flip"
    times_ten = error == "times_ten"
    spike = error == "spike"

    value[sign_flip] *= -1
    value[times_ten] *= 10
    value[spike] += (
        rng.choice([-1.0, 1.0], spike.sum())
        * spike_size
        * sensor_sd[sensor[spike]]
    )

    return pd.DataFrame(
        {"sensor_id": sensor, "value": value, "error": error}
    )


def _robust_scale(values, groups=None):
    """Estimate robust scale, with an explicit degenerate-scale fallback.

    Primary scale is 1.4826 * MAD. If MAD is zero, use IQR / 1.349.
    If both are zero, leave the scale at zero. In that case robust_z()
    assigns zero to values equal to the group median and infinity to
    deviations from that median. This makes departures from a constant
    baseline visible instead of silently treating them as normal.
    """
    if groups is None:
        median = values.median()
        deviations = (values - median).abs()
        mad = deviations.median()
        iqr = values.quantile(0.75) - values.quantile(0.25)
        scale = 1.4826 * mad
        if not np.isfinite(scale) or scale == 0:
            scale = iqr / 1.349
        return median, scale

    median = values.groupby(groups).transform("median")
    deviations = (values - median).abs()
    mad = deviations.groupby(groups).transform("median")
    q75 = values.groupby(groups).transform(lambda s: s.quantile(0.75))
    q25 = values.groupby(groups).transform(lambda s: s.quantile(0.25))
    scale = 1.4826 * mad
    iqr_scale = (q75 - q25) / 1.349
    scale = scale.where(np.isfinite(scale) & scale.gt(0), iqr_scale)
    return median, scale


def robust_z(values, groups=None):
    """Return robust absolute Z-scores, preserving the input index.

    Missing or non-numeric values receive NaN. If a group's robust scale
    cannot be estimated, values equal to its median receive 0 and any
    different value receives infinity.
    """
    if not isinstance(values, pd.Series):
        values = pd.Series(values)

    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    finite = pd.Series(np.isfinite(numeric), index=numeric.index)
    numeric = numeric.where(finite)

    if groups is not None:
        if not isinstance(groups, pd.Series):
            groups = pd.Series(groups, index=numeric.index)
        if len(groups) != len(numeric):
            raise ValueError("groups must have the same length as values.")
        if not groups.index.equals(numeric.index):
            groups = pd.Series(groups.to_numpy(), index=numeric.index)

    median, scale = _robust_scale(numeric, groups)
    deviation = (numeric - median).abs()

    if groups is None:
        if not np.isfinite(scale) or scale <= 0:
            result = pd.Series(
                np.where(deviation.eq(0), 0.0, np.inf),
                index=numeric.index,
                dtype=float,
            )
        else:
            result = deviation / scale
    else:
        valid_scale = scale.notna() & np.isfinite(scale) & scale.gt(0)
        result = deviation / scale.where(valid_scale)
        zero_scale = ~valid_scale & numeric.notna()
        result = result.mask(zero_scale & deviation.eq(0), 0.0)
        result = result.mask(zero_scale & deviation.gt(0), np.inf)

    return result.where(finite)


def _validate_experiment_frame(df):
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("df must contain at least one row.")
    unknown = set(pd.Series(df["error"]).dropna().unique()) - set(ERROR_TYPES) - {"none"}
    if unknown:
        raise ValueError(f"Unknown error labels: {sorted(unknown)}")


def detect(df, threshold=3.5):
    """Return boolean anomaly flags for each detection method."""
    _validate_experiment_frame(df)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and greater than zero.")

    values = pd.to_numeric(df["value"], errors="coerce")
    invalid = ~np.isfinite(values)
    fixed_rule = invalid | values.le(0)

    global_scores = robust_z(values)
    sensor_scores = robust_z(values, df["sensor_id"])

    return {
        "fixed_rule": fixed_rule.astype(bool),
        "global_robust_z": (fixed_rule | global_scores.gt(threshold)).astype(bool),
        "per_sensor_robust_z": (fixed_rule | sensor_scores.gt(threshold)).astype(bool),
    }


def score(df, flagged):
    """Calculate precision, recall, false-positive rate and error counts."""
    _validate_experiment_frame(df)

    if not isinstance(flagged, pd.Series):
        flagged = pd.Series(flagged, index=df.index)
    if len(flagged) != len(df):
        raise ValueError("flagged must have the same length as df.")
    if not flagged.index.equals(df.index):
        raise ValueError("flagged must have the same index as df.")
    if flagged.isna().any():
        raise ValueError("flagged cannot contain missing values.")

    flagged = flagged.astype(bool)
    truth = df["error"].ne("none") & df["error"].notna()
    hits = int((flagged & truth).sum())
    n_flagged = int(flagged.sum())
    n_truth = int(truth.sum())
    n_clean = int((~truth).sum())

    result = {
        "precision": hits / n_flagged if n_flagged else 0.0,
        "recall": hits / n_truth if n_truth else 0.0,
        "false_positive_rate": (
            float((flagged & ~truth).sum() / n_clean) if n_clean else 0.0
        ),
        "n_flagged": n_flagged,
        "n_true_errors": n_truth,
        "n_true_positives": hits,
    }

    for name in ERROR_TYPES:
        mask = df["error"].eq(name)
        denominator = int(mask.sum())
        result[f"recall_{name}"] = (
            float((flagged & mask).sum() / denominator) if denominator else 0.0
        )

    return result


def normal_cdf(x):
    """Standard normal cumulative distribution function."""
    return 0.5 * erfc(-x / sqrt(2))


def theory(spike_size, threshold=3.5):
    """Idealised two-sided threshold rates for a known standard normal.

    Returns (false_positive_rate, spike_recall) assuming the true sensor
    mean and standard deviation are known, observations are normal, and
    the detector flags absolute standardised deviations above threshold.
    These are theoretical reference values, not predictions of the
    finite-sample empirical MAD detector.
    """
    if not np.isfinite(spike_size) or spike_size < 0:
        raise ValueError("spike_size must be finite and >= 0.")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and greater than zero.")

    false_positive = 2 * normal_cdf(-threshold)
    spike_recall = (
        normal_cdf(spike_size - threshold)
        + normal_cdf(-spike_size - threshold)
    )
    return false_positive, spike_recall
