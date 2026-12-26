"""Synthetic sensor readings with known, injected data quality problems."""
import numpy as np
import pandas as pd

STATUSES = ["OK", "WARN", "FAIL"]
N_SENSORS = 499  # sensor IDs run from 1 to 499


def generate_raw(n_rows=1_000_000, seed=42):
    """Return a raw dataset with missing values, negative values, duplicates
    and untidy status text."""
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        "record_id": np.arange(1, n_rows + 1),
        "sensor_id": rng.randint(1, N_SENSORS + 1, size=n_rows),
        "timestamp": pd.date_range("2024-01-01", periods=n_rows, freq="s"),
        "value": rng.normal(50, 10, size=n_rows),
        "status": rng.choice(STATUSES, size=n_rows, p=[0.85, 0.10, 0.05]),
    })

    def pick(frac):
        return df.sample(frac=frac, random_state=rng).index

    df.loc[pick(0.02), "value"] = np.nan
    df.loc[pick(0.01), "value"] *= -1
    duplicates = df.sample(n_rows // 200, random_state=rng)
    df = pd.concat([df, duplicates], ignore_index=True)

    # A separate generator, so this step doesn't change the counts above
    messy = np.random.RandomState(seed + 1).rand(len(df)) < 0.01
    df.loc[messy, "status"] = " " + df.loc[messy, "status"].str.lower() + " "
    return df
