"""Check evidence fidelity and sandbox physics without requiring a web browser."""

import json
from pathlib import Path

import numpy as np
import pytest

from rl_energy.server import Evidence, json_safe

ROOT = Path(__file__).resolve().parents[1]


def test_evidence_fidelity_and_curves():
    evidence = Evidence(ROOT)
    result = evidence.overview()
    assert len(result["dates"]) == 314
    assert len(result["daily"]) == 314 * 5
    assert len(result["profiles"]) == 3
    assert all(len(p["hourly"]) == 24 for p in result["profiles"])
    assert result["manifest"]["summary"]["Double DQN"]["bill"] == pytest.approx(5.7950239425)
    day = evidence.day("2010-09-07")
    assert len(day["trace"]) == 24 * 4
    for controller in {row["controller"] for row in day["trace"]}:
        trace = [r for r in day["trace"] if r["controller"] == controller]
        metrics = [r for r in day["metrics"] if r["controller"] == controller]
        bill = sum(r["energy_cost"] + r["settlement_cost"] for r in trace)
        assert any(m["bill"] == pytest.approx(bill) for m in metrics)
    experiments = evidence.experiments()
    assert len(experiments["runs"]) == len(experiments["curves"]) == 24
    json.dumps(json_safe(experiments), allow_nan=False)
    with pytest.raises(ValueError):
        evidence.day("2099-01-01")


def test_sandbox_and_policy_obey_constraints():
    evidence = Evidence(ROOT)
    run = evidence.sandbox(dict(date="2010-11-20", capacity_kwh=12, power_kw=3, efficiency=0.9))
    assert run["benchmark"] is False
    assert run["metrics"]["physical_violations"] == 0
    assert all(0.1 - 1e-9 <= r["soc"] <= 0.9 + 1e-9 for r in run["trace"])
    policy = evidence.policy()
    assert len(policy["cells"]) == 7 * 24
    from rl_energy.environment import BatteryConfig, EnergyEnv

    config = BatteryConfig()
    env = EnergyEnv(np.full(24, policy["representative_demand"]), config)
    env.reset()
    for cell in policy["cells"]:
        env.hour = cell["hour"]
        env.energy = cell["soc"] * config.capacity_kwh
        assert env.mask()[cell["action"]]
        assert cell["power"] == env.commands[cell["action"]]
    for body in [
        dict(power_kw=float("nan")),
        dict(capacity_kwh=0),
        dict(power_kw=True),
        dict(efficiency="bad"),
        dict(extra="x"),
    ]:
        with pytest.raises(ValueError):
            evidence.sandbox(body)
    with pytest.raises(ValueError):
        evidence.policy(seed=8)


def test_strict_json():
    assert json_safe({"missing": np.nan, "count": np.int64(4)}) == {"missing": None, "count": 4}


def test_http_routes_validation_and_file_boundaries():
    """Exercise HTTP dispatch with in-memory streams, avoiding network in unit tests."""
    import io
    from email.message import Message

    from rl_energy.server import handler_for

    def invoke(path, body=None, origin=None):
        handler = object.__new__(handler_for(Evidence(ROOT)))
        handler.path = path
        handler.headers = Message()
        handler.headers["Host"] = "127.0.0.1:8501"
        if origin:
            handler.headers["Origin"] = origin
        payload = json.dumps(body).encode() if body is not None else b""
        handler.headers["Content-Length"] = str(len(payload))
        handler.rfile = io.BytesIO(payload)
        responses = []
        handler.send = lambda data, status=200, kind="application/json": responses.append(
            (status, kind, data)
        )
        (handler.do_GET if body is None else handler.do_POST)()
        return responses[0]

    assert invoke("/api/health")[0] == 200
    assert invoke("/api/day?date=2099-01-01")[0] == 400
    assert invoke("/api/policy?seed=invalid")[0] == 400
    assert invoke("/api/missing")[0] == 404
    assert invoke("/download/../pyproject.toml")[0] == 404
    assert invoke("/%2e%2e/pyproject.toml")[0] == 400
    assert invoke("/download/manifest.json")[0] == 200
    assert invoke("/api/sandbox", {"date": "2010-09-07"}, "https://other.example")[0] == 403
    status, _, response = invoke("/api/sandbox", {"date": "2010-09-07"})
    assert status == 200
    assert json.loads(response)["metrics"]["physical_violations"] == 0
    assert invoke("/api/sandbox", {"efficiency": -1})[0] == 400
