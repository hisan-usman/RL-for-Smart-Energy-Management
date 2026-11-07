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
    assert len(result['dates']) == 314
    assert len(result['daily']) == 314 * 5
    assert result['manifest']['summary']['Double DQN']['bill'] == pytest.approx(5.7950239425)
    day = evidence.day('2010-09-07')
    assert len(day['trace']) == 24 * 4
    for controller in {row['controller'] for row in day['trace']}:
        trace = [r for r in day['trace'] if r['controller'] == controller]
        metrics = [r for r in day['metrics'] if r['controller'] == controller]
        bill = sum(r['energy_cost'] + r['settlement_cost'] for r in trace)
        assert any(m['bill'] == pytest.approx(bill) for m in metrics)
    experiments = evidence.experiments()
    assert len(experiments['runs']) == len(experiments['curves']) == 24
    json.dumps(json_safe(experiments), allow_nan=False)
    with pytest.raises(ValueError):
        evidence.day('2099-01-01')


def test_sandbox_and_policy_obey_constraints():
    evidence = Evidence(ROOT)
    run = evidence.sandbox(dict(date='2010-11-20', capacity_kwh=12, power_kw=3, efficiency=.9))
    assert run['benchmark'] is False
    assert run['metrics']['physical_violations'] == 0
    assert all(.1 - 1e-9 <= r['soc'] <= .9 + 1e-9 for r in run['trace'])
    policy = evidence.policy()
    assert len(policy['cells']) == 7 * 24
    assert all(-2 <= c['power'] <= 2 for c in policy['cells'])
    for body in [dict(power_kw=float('nan')), dict(capacity_kwh=0), dict(power_kw=True),
                 dict(efficiency='bad'), dict(extra='x')]:
        with pytest.raises(ValueError):
            evidence.sandbox(body)
    with pytest.raises(ValueError):
        evidence.policy(seed=8)


def test_strict_json():
    assert json_safe({'missing': np.nan, 'count': np.int64(4)}) == {'missing': None, 'count': 4}
