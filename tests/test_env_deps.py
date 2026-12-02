"""Environment verification: Python, DuckDB TIMESTAMPTZ, LightGBM."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone

import duckdb
import lightgbm as lgb
import numpy as np


def test_python_version_supported() -> None:
    assert sys.version_info >= (3, 12), f"Unsupported Python: {sys.version}"


def test_duckdb_timestamptz_roundtrip() -> None:
    conn = duckdb.connect()
    try:
        conn.execute("SET TimeZone='UTC'")
        conn.execute("CREATE TABLE t (id INTEGER, ts TIMESTAMPTZ)")
        # 2026-12-02 02:42:02 KST == 2026-12-01 17:42:02 UTC
        source = datetime(2026, 12, 2, 2, 42, 2, tzinfo=timezone(timedelta(hours=9)))
        conn.execute("INSERT INTO t VALUES (?, ?)", [1, source])

        column_type = conn.execute(
            "SELECT data_type FROM information_schema.columns "
            "WHERE table_name = 't' AND column_name = 'ts'"
        ).fetchone()[0]
        assert "WITH TIME ZONE" in column_type.upper()

        stored = conn.execute("SELECT ts FROM t WHERE id = 1").fetchone()[0]
        assert isinstance(stored, datetime)
        assert stored == source
        assert stored.utcoffset() == timedelta(0)
    finally:
        conn.close()


def test_lightgbm_fit_and_predict() -> None:
    rng = np.random.default_rng(42)
    features = rng.normal(size=(200, 4))
    target = features @ np.array([1.0, -2.0, 0.5, 0.0]) + rng.normal(scale=0.01, size=200)

    model = lgb.LGBMRegressor(n_estimators=20, min_child_samples=5, verbosity=-1)
    model.fit(features, target)
    predictions = model.predict(features)

    assert predictions.shape == (200,)
    assert np.isfinite(predictions).all()
    assert np.corrcoef(predictions, target)[0, 1] > 0.9
