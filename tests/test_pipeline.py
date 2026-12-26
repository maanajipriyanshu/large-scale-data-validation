import numpy as np
import pandas as pd
import pytest

from src.cleaning import clean
from src.data_generation import STATUSES, generate_raw
from src.experiment import detect, make_data, score
from src.validation import quality_report, rejection_masks
from src.experiment import robust_z

@pytest.fixture(scope="module")
def raw():
    return generate_raw()


@pytest.fixture(scope="module")
def result(raw):
    return clean(raw)


def valid_rows():
    """Small, known-good dataset for focused validation tests."""
    return pd.DataFrame({
        "record_id": pd.Series([1, 2, 3, 4], dtype="object"),
        "sensor_id": pd.Series([1, 2, 3, 4], dtype="object"),
        "timestamp": pd.Series(["2024-01-01"] * 4, dtype="object"),
        "value": pd.Series([10.0, 20.0, 30.0, 40.0], dtype="object"),
        "status": ["OK"] * 4,
    })


def test_raw_size(raw):
    assert len(raw) == 1_005_000


def test_seed_reproducibility():
    pd.testing.assert_frame_equal(generate_raw(10_000), generate_raw(10_000))
    assert not generate_raw(10_000, seed=1).equals(
        generate_raw(10_000, seed=2)
    )


def test_every_row_is_accounted_for(raw, result):
    cleaned, quarantine = result
    assert len(cleaned) + len(quarantine) == len(raw)
    assert set(cleaned.index).isdisjoint(quarantine.index)


def test_quarantine_counts(result):
    counts = result[1]["reason"].value_counts()
    assert counts["exact_duplicate"] == 5_000
    assert counts["missing_value"] == 20_000
    assert set(counts.index) == {
        "exact_duplicate",
        "missing_value",
        "non_positive_value",
    }


def test_clean_data_passes_all_rules(result):
    cleaned = result[0]
    assert not any(quality_report(cleaned).values())
    assert cleaned["record_id"].is_unique
    assert set(cleaned["status"]) == set(STATUSES)


@pytest.mark.parametrize("column,bad,rule", [
    ("sensor_id", 0, "invalid_sensor_id"),
    ("sensor_id", 500, "invalid_sensor_id"),
    ("timestamp", pd.NaT, "missing_timestamp"),
    ("status", "BROKEN", "invalid_status"),
    ("record_id", 2, "conflicting_record_id"),
    ("value", 0.0, "non_positive_value"),
])
def test_existing_rules_catch_bad_rows(column, bad, rule):
    good = clean(generate_raw(1_000))[0].reset_index(drop=True)
    good.loc[0, "record_id"] = 1
    good.loc[1, "record_id"] = 2
    good.loc[0, column] = bad
    assert quality_report(good)[rule] >= 1


@pytest.mark.parametrize("column,bad,rule", [
    ("sensor_id", 1.5, "invalid_sensor_id"),
    ("sensor_id", np.nan, "missing_sensor_id"),
    ("record_id", np.nan, "missing_record_id"),
    ("record_id", 2.5, "invalid_record_id"),
    ("timestamp", "not-a-date", "invalid_timestamp"),
    ("value", np.inf, "invalid_value"),
    ("value", -np.inf, "invalid_value"),
    ("value", "not-numeric", "invalid_value"),
])
def test_new_edge_cases_are_rejected(column, bad, rule):
    df = valid_rows()
    df.loc[0, column] = bad
    assert quality_report(df)[rule] == 1


def test_status_whitespace_and_case_are_normalised_before_reporting():
    df = valid_rows()
    df.loc[0, "status"] = "  ok "
    assert quality_report(df)["invalid_status"] == 0


def test_clean_normalises_status_and_preserves_quarantine_reason():
    df = valid_rows()
    df.loc[0, "status"] = "  warn "
    df.loc[1, "value"] = np.inf

    cleaned, quarantine = clean(df)

    assert cleaned.loc[0, "status"] == "WARN"
    assert len(quarantine) == 1
    assert quarantine.iloc[0]["reason"] == "invalid_value"
    # Quarantine retains the original raw status value.
    assert quarantine.iloc[0]["status"] == "OK"


def test_missing_required_column_raises_clear_error():
    df = valid_rows().drop(columns=["sensor_id"])
    with pytest.raises(ValueError, match="Missing required columns"):
        quality_report(df)


def test_per_sensor_check_finds_more_spikes():
    df = make_data(seed=0, n_rows=50_000, n_sensors=100)
    scores = {
        name: score(df, flagged)
        for name, flagged in detect(df).items()
    }
    assert (
        scores["per_sensor_robust_z"]["recall_spike"]
        > scores["global_robust_z"]["recall_spike"]
    )
    assert scores["fixed_rule"]["recall_spike"] < 0.05

def test_robust_z_handles_zero_mad_globally():
    values = pd.Series([10, 10, 10, 10])

    result = robust_z(values)

    assert result.eq(0).all()
    assert not result.isna().any()


def test_robust_z_handles_zero_mad_per_sensor():
    values = pd.Series([10, 10, 20, 20])
    sensors = pd.Series([1, 1, 2, 2])

    result = robust_z(values, sensors)

    assert result.eq(0).all()
    assert not result.isna().any()


def test_robust_z_detects_deviation_from_constant_baseline():
    values = pd.Series([10, 10, 10, 15])

    result = robust_z(values)

    assert result.iloc[:3].eq(0).all()
    assert result.iloc[3] > 3.5
    assert np.isfinite(result.iloc[3])