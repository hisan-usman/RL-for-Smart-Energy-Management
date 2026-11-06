"""Check saved scientific evidence when the completed benchmark is available."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rl_energy.data import sha256

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/benchmark"
pytestmark = pytest.mark.skipif(
    not (OUTPUT / "manifest.json").exists(), reason="Full benchmark not run"
)


def test_heldout_evidence_identity_and_physical_accounting():
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    assert manifest["selection"]["test_used_for_selection"] is False
    for file, expected in manifest["data_sha256"].items():
        assert sha256(ROOT / "data/processed" / file) == expected
    daily = pd.read_csv(OUTPUT / "daily_metrics.csv")
    assert np.isfinite(daily.select_dtypes(include="number")).all().all()
    assert daily.groupby(["controller", "seed"]).size().eq(manifest["test_days"]).all()
    assert daily.physical_violations.sum() == daily.clipped_requests.sum() == 0
    np.testing.assert_allclose(
        -daily.reward,
        daily.bill + daily.wear_cost + manifest["battery"]["peak_weight"] * daily.peak_kw,
        atol=1e-8,
    )
    bound = daily.loc[daily.controller == "Oracle bound"].set_index("date").reward
    for _, row in daily.iterrows():
        assert row.reward <= bound.loc[row.date] + 1e-6
