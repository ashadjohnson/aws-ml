"""Unit tests the CI stage runs before anything is deployed (python -m pytest tests -q)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import FEATURES, check_schema, features, make_month, psi  # noqa: E402


def test_features_columns_and_ranges():
    f = features(make_month(1))
    assert list(f.columns) == FEATURES
    assert f.isna().sum().sum() == 0
    assert set(f["is_night"].unique()) <= {0, 1}
    assert f["distance_km"].max() <= 500
    merchant_cols = [c for c in FEATURES if c.startswith("merchant_")]
    assert (f[merchant_cols].sum(axis=1) == 1).all(), "exactly one merchant flag per row"


def test_schema_check_catches_renamed_column():
    assert check_schema(make_month(2)) == []
    problems = check_schema(make_month(2, inject="schema"))
    assert any("missing column distance_from_home_km" in p for p in problems)


def test_psi_is_zero_for_same_data_and_large_for_drift():
    a = features(make_month(1))["log_amount"].to_numpy()
    assert psi(a, a) < 1e-6
    drifted = features(make_month(1, inject="drift"))["log_amount"].to_numpy()
    assert psi(a, drifted) > 0.25


def test_make_month_is_deterministic():
    assert make_month(3).equals(make_month(3))
    assert not np.array_equal(make_month(3)["amount"], make_month(4)["amount"])
