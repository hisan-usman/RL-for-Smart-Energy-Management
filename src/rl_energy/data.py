"""UCI ingestion without interpolation across chronological partition boundaries.

Global_active_power is a minute-averaged kW measurement. The hourly arithmetic
mean remains kW; multiplying by a one-hour interval yields kWh. Hours with fewer
than 54 valid minute measurements are rejected, and only complete days survive.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
SOURCE = "https://doi.org/10.24432/C58K54"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(destination: Path) -> Path:
    """Download atomically. Source checksum is recorded by prepare, not hidden."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(".part")
        try:
            urllib.request.urlretrieve(DATA_URL, temporary)
            with zipfile.ZipFile(temporary) as z:
                if z.testzip() is not None:
                    raise ValueError("Corrupt UCI archive")
                if "household_power_consumption.txt" not in z.namelist():
                    raise ValueError("Unexpected UCI archive contents")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


def clean_minutes(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    timestamp = pd.to_datetime(
        frame["Date"] + " " + frame["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce"
    )
    demand = pd.to_numeric(frame["Global_active_power"], errors="coerce")
    invalid = ~np.isfinite(demand) | (demand < 0)
    minute = pd.DataFrame({"demand_kw": demand.mask(invalid).to_numpy()}, index=timestamp)
    bad_time = minute.index.isna()
    minute = minute.loc[~bad_time].sort_index()
    if minute.index.has_duplicates:
        raise ValueError("Duplicate timestamps require explicit resolution")
    hourly = minute.resample("h").agg(demand_kw=("demand_kw", "mean"), valid=("demand_kw", "count"))
    hourly["accepted"] = (hourly["valid"] >= 54) & np.isfinite(hourly["demand_kw"])
    # A day cannot bridge gaps; preserve measured timestamps, do not fabricate demand.
    days = hourly.groupby(hourly.index.normalize())["accepted"].agg(["sum", "size"])
    valid_days = days.index[(days["sum"] == 24) & (days["size"] == 24)]
    cleaned = hourly.loc[hourly.index.normalize().isin(valid_days), ["demand_kw", "valid"]].copy()
    cleaned.index.name = "timestamp"
    audit = {
        "source_rows": len(frame),
        "missing_or_invalid_power": int(invalid.sum()),
        "invalid_timestamps": int(bad_time.sum()),
        "candidate_hours": len(hourly),
        "rejected_hours": int((~hourly["accepted"]).sum()),
        "complete_days": len(valid_days),
        "minimum_valid_minutes_per_hour": 54,
        "imputation": "none; mean over observed minutes only; reject incomplete days",
        "timezone": "source local wall-clock timestamps; timezone/DST not inferred",
    }
    return cleaned, audit


def partition(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Date-based split is invariant to measured demand and contains no random mixing."""
    year = frame.index.year
    return {
        "train": frame.loc[(year >= 2007) & (year <= 2008)].copy(),
        "validation": frame.loc[year == 2009].copy(),
        "test": frame.loc[year == 2010].copy(),
    }


def prepare(archive: Path, output: Path) -> dict:
    with zipfile.ZipFile(archive) as z:
        with z.open("household_power_consumption.txt") as f:
            frame = pd.read_csv(
                f,
                sep=";",
                usecols=["Date", "Time", "Global_active_power"],
                na_values=["?", ""],
                dtype=str,
            )
    hourly, audit = clean_minutes(frame)
    output.mkdir(parents=True, exist_ok=True)
    audit.update(
        source=SOURCE,
        download_url=DATA_URL,
        archive_sha256=sha256(archive),
        license="CC BY 4.0",
        units="demand kW, hourly interval 1 h",
        splits={},
    )
    for name, part in partition(hourly).items():
        if part.empty:
            raise ValueError(f"Empty chronological split: {name}")
        path = output / f"{name}.csv"
        part.to_csv(path, float_format="%.8f")
        audit["splits"][name] = dict(
            hours=len(part),
            days=len(part) // 24,
            start=str(part.index.min()),
            end=str(part.index.max()),
            mean_kw=float(part.demand_kw.mean()),
            sha256=sha256(path),
        )
    audit["excluded_years"] = [2006]
    (output / "provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def load_days(path: Path) -> tuple[np.ndarray, list[str]]:
    frame = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")
    values, dates = [], []
    for date, group in frame.groupby(frame.index.normalize()):
        if len(group) != 24 or list(group.index.hour) != list(range(24)):
            raise ValueError(f"Incomplete or out-of-order day {date}")
        demand = group.demand_kw.to_numpy(dtype=np.float64)
        if not np.isfinite(demand).all() or (demand < 0).any():
            raise ValueError("Demand must be finite and nonnegative")
        values.append(demand)
        dates.append(str(date.date()))
    if not values:
        raise ValueError("No complete days")
    return np.stack(values), dates
