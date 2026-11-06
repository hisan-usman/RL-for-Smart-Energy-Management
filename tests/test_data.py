import numpy as np
import pandas as pd
import pytest

from rl_energy.data import clean_minutes, load_days, partition


def minute_frame():
    idx = pd.date_range("2008-01-01", periods=2 * 1440, freq="min")
    return pd.DataFrame(
        {
            "Date": idx.strftime("%d/%m/%Y"),
            "Time": idx.strftime("%H:%M:%S"),
            "Global_active_power": "2.0",
        }
    )


def test_kw_mean_and_partial_hour_quality():
    frame = minute_frame()
    frame.loc[:5, "Global_active_power"] = "?"  # 54 observations, accepted.
    hourly, audit = clean_minutes(frame)
    assert len(hourly) == 48
    assert np.all(hourly.demand_kw == 2.0)
    assert audit["missing_or_invalid_power"] == 6
    frame.loc[6, "Global_active_power"] = "?"  # 53 observations, whole day excluded.
    hourly, audit = clean_minutes(frame)
    assert len(hourly) == 24 and hourly.index.min().day == 2


def test_duplicate_timestamps_rejected():
    frame = minute_frame()
    with pytest.raises(ValueError, match="Duplicate"):
        clean_minutes(pd.concat([frame, frame.iloc[:1]]))


def test_chronological_partitions_and_invalid_days(tmp_path):
    idx = pd.to_datetime(["2006-12-31", "2007-01-01", "2008-12-31", "2009-01-01", "2010-01-01"])
    split = partition(pd.DataFrame({"demand_kw": 1.0}, index=idx))
    assert len(split["train"]) == 2
    assert split["train"].index.max() < split["validation"].index.min()
    assert split["validation"].index.max() < split["test"].index.min()
    path = tmp_path / "bad.csv"
    pd.DataFrame({"timestamp": idx, "demand_kw": 1.0}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        load_days(path)
