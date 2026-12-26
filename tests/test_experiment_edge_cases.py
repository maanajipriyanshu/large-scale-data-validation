import numpy as np
import pandas as pd
import pytest

from src.experiment import (
    detect,
    make_data,
    normal_cdf,
    robust_z,
    score,
    theory,
)


def test_make_data_is_reproducible():
    pd.testing.assert_frame_equal(
        make_data(seed=123, n_rows=2_000),
        make_data(seed=123, n_rows=2_000),
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_rows": 0},
        {"n_sensors": 0},
        {"error_rate": -0.1},
        {"error_rate": 0.34},
        {"spike_size": -1},
    ],
)
def test_make_data_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        make_data(seed=1, **kwargs)


def test_make_data_has_expected_error_categories():
    df = make_data(seed=1, n_rows=100_000, error_rate=0.01)
    assert set(df["error"].unique()) == {
        "none", "sign_flip", "times_ten", "spike"
    }
    assert df["error"].value_counts(normalize=True)["none"] == pytest.approx(
        0.97, abs=0.005
    )


def test_robust_z_global_zero_mad_is_defined():
    values = pd.Series([10.0, 10.0, 10.0, 10.0])
    result = robust_z(values)
    assert result.eq(0).all()
    assert not result.isna().any()


def test_robust_z_flags_departure_from_zero_mad_baseline():
    values = pd.Series([10.0, 10.0, 10.0, 10.0, 15.0])
    result = robust_z(values)
    assert result.iloc[:3].eq(0).all()
    assert np.isinf(result.iloc[4])


def test_robust_z_grouped_zero_mad_is_defined():
    values = pd.Series([10.0, 10.0, 20.0, 20.0])
    groups = pd.Series([1, 1, 2, 2])
    result = robust_z(values, groups)
    assert result.eq(0).all()


def test_robust_z_grouped_zero_mad_flags_departure():
    values = pd.Series([10.0, 10.0, 10.0, 10.0, 15.0, 20.0, 20.0])
    groups = pd.Series([1, 1, 1, 1, 1, 2, 2])
    result = robust_z(values, groups)
    assert np.isinf(result.iloc[4])
    assert result.iloc[[0, 1, 2, 3]].eq(0).all()


def test_robust_z_handles_missing_and_non_numeric_values():
    values = pd.Series([1.0, 2.0, np.nan, "bad", 3.0])
    result = robust_z(values)
    assert result.iloc[[2, 3]].isna().all()
    assert result.iloc[[0, 1, 4]].notna().all()


def test_detect_returns_boolean_series_with_original_index():
    df = make_data(seed=2, n_rows=2_000, n_sensors=20)
    df.index = range(100, 2_100)
    for flags in detect(df).values():
        assert flags.index.equals(df.index)
        assert flags.dtype == bool


def test_detect_flags_non_finite_values():
    df = pd.DataFrame({
        "sensor_id": [1, 1, 1, 1, 1],
        "value": [10.0, 11.0, 9.0, np.inf, 10.5],
        "error": ["none", "none", "none", "spike", "none"],
    })
    for flags in detect(df).values():
        assert bool(flags.iloc[3])


def test_detect_rejects_invalid_threshold():
    df = make_data(seed=3, n_rows=100)
    with pytest.raises(ValueError):
        detect(df, threshold=0)


def test_score_handles_no_flagged_rows():
    df = make_data(seed=4, n_rows=1_000)
    result = score(df, pd.Series(False, index=df.index))
    assert result["precision"] == 0
    assert result["recall"] == 0
    assert result["n_flagged"] == 0


def test_score_handles_no_true_errors():
    df = pd.DataFrame({
        "sensor_id": [1, 1, 1],
        "value": [10.0, 11.0, 9.0],
        "error": ["none", "none", "none"],
    })
    result = score(df, pd.Series([False, True, False], index=df.index))
    assert result["recall"] == 0
    assert result["false_positive_rate"] == pytest.approx(1 / 3)


def test_score_reports_counts_and_per_error_recall():
    df = pd.DataFrame({
        "sensor_id": [1, 1, 2, 2],
        "value": [10.0, 11.0, 12.0, 13.0],
        "error": ["none", "sign_flip", "spike", "none"],
    })
    flagged = pd.Series([False, True, False, True], index=df.index)
    result = score(df, flagged)
    assert result["n_flagged"] == 2
    assert result["n_true_errors"] == 2
    assert result["n_true_positives"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["false_positive_rate"] == pytest.approx(0.5)
    assert result["recall_sign_flip"] == 1
    assert result["recall_spike"] == 0


def test_score_rejects_misaligned_flags():
    df = make_data(seed=5, n_rows=100)
    flags = pd.Series(False, index=range(1, 101))
    with pytest.raises(ValueError):
        score(df, flags)


def test_theory_returns_ideal_reference_rates():
    fpr, recall = theory(spike_size=5, threshold=3.5)
    assert fpr == pytest.approx(2 * normal_cdf(-3.5))
    assert 0 <= recall <= 1


def test_theory_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        theory(spike_size=-1)
    with pytest.raises(ValueError):
        theory(spike_size=5, threshold=0)
