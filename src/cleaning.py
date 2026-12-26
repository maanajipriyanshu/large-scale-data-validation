"""Split raw data into accepted rows and quarantined rows."""
import pandas as pd

from .validation import normalise_status, rejection_masks


def clean(raw):
    """Return (clean, quarantine), preserving every rejected input row.

    The quarantine contains the original raw values plus a `reason` column.
    If a row violates multiple rules, its first failing rule is recorded.
    """
    df = normalise_status(raw)
    reason = pd.Series(pd.NA, index=df.index, dtype="string")

    for name, mask in rejection_masks(df).items():
        mask = mask.fillna(False).astype(bool)
        first_failure = mask & reason.isna()
        reason.loc[first_failure] = name

    # Use positional selection so duplicated DataFrame index labels do not
    # cause alignment errors when assigning quarantine reasons.
    accepted = reason.isna().to_numpy()
    clean_df = df.iloc[accepted].copy()
    quarantine = raw.iloc[~accepted].copy()
    quarantine["reason"] = reason.to_numpy()[~accepted]

    return clean_df, quarantine
