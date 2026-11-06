import numpy as np
import pytest

from rl_energy.baselines import idle_action, oracle, rule_action
from rl_energy.environment import BatteryConfig, tariff
from rl_energy.evaluation import paired_block_interval, rollout


def test_idle_matches_direct_bill_and_reward_ledger():
    demand = np.linspace(0.5, 3, 24)
    m, _ = rollout(demand, lambda e, o: idle_action(e))
    assert m["bill"] == pytest.approx(sum(demand[h] * tariff(h) for h in range(24)))
    assert m["settlement_cost"] == 0
    assert m["reward"] == pytest.approx(-(m["bill"] + m["wear_cost"] + 0.08 * m["peak_kw"]))


def test_oracle_is_lower_bound_and_rule_safe():
    c = BatteryConfig()
    demand = np.linspace(0.5, 3, 24)
    rule, _ = rollout(demand, lambda e, o: rule_action(e), c)
    idle, _ = rollout(demand, lambda e, o: idle_action(e), c)
    bound = oracle(demand, c)
    assert bound["reward"] >= max(rule["reward"], idle["reward"]) - 1e-7
    assert bound["reward"] == pytest.approx(
        -(bound["bill"] + bound["wear_cost"] + 0.08 * bound["peak_kw"])
    )
    assert rule["clipped_requests"] == rule["physical_violations"] == 0


def test_bootstrap_paired_constant_and_seed():
    result = paired_block_interval(np.ones(40) * 0.3)
    assert result["mean"] == pytest.approx(0.3)
    assert result["low"] == pytest.approx(0.3)
    assert paired_block_interval(np.arange(20)) == paired_block_interval(np.arange(20))
