import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rl_energy.environment import BatteryConfig, EnergyEnv, terminal_settlement


def test_gym_api_and_determinism():
    check_env(EnergyEnv(np.ones(24) * 2), skip_render_check=True)


def test_observation_does_not_leak_future_demand():
    first = np.ones(24)
    second = np.ones(24)
    second[12:] = 8.0
    a, b = EnergyEnv(first), EnergyEnv(second)
    obs_a, _ = a.reset()
    obs_b, _ = b.reset()
    np.testing.assert_array_equal(obs_a, obs_b)
    for _ in range(11):
        obs_a, *_ = a.step(2)
        obs_b, *_ = b.step(2)
        np.testing.assert_array_equal(obs_a, obs_b)


def test_energy_efficiency_and_grid_balance():
    env = EnergyEnv(np.ones(24) * 3)
    env.reset()
    _, _, _, _, charge = env.step(4)
    assert charge["energy_after_kwh"] == pytest.approx(4 + 2 * 0.95)
    assert charge["grid_kw"] == 5
    _, _, _, _, discharge = env.step(0)
    assert discharge["energy_after_kwh"] == pytest.approx(5.9 - 2 / 0.95)
    assert discharge["grid_kw"] == 1


def test_safety_projection_and_episode_lifecycle():
    env = EnergyEnv(np.zeros(24))
    env.reset()
    _, _, _, _, info = env.step(0)
    assert info["battery_kw"] == 0 and info["clipped_requests"] == 1
    for _ in range(23):
        _, _, _, _, info = env.step(4)
        assert info["soc"] <= 0.9 + 1e-10
        assert info["physical_violations"] == 0
    with pytest.raises(RuntimeError):
        env.step(2)


def test_terminal_ledger_prevents_free_energy():
    c = BatteryConfig()
    cost, wear, grid = terminal_settlement(3.0, c)
    assert grid == pytest.approx(1 / 0.95)
    assert cost == pytest.approx(0.12 / 0.95)
    assert wear > 0
    assert terminal_settlement(4.0, c) == (0, 0, 0)
    with pytest.raises(ValueError):
        BatteryConfig(efficiency=0)


def test_masked_random_policy_conserves_energy():
    rng = np.random.default_rng(22)
    env = EnergyEnv(rng.uniform(0, 5, 24))
    env.reset()
    for _ in range(24):
        action = int(rng.choice(np.flatnonzero(env.mask())))
        _, _, _, _, i = env.step(action)
        assert i["clipped_requests"] == i["physical_violations"] == 0
        p = i["battery_kw"]
        expected = p * 0.95 if p >= 0 else p / 0.95
        assert i["energy_after_kwh"] - i["energy_before_kwh"] == pytest.approx(expected)
        assert i["grid_kw"] == pytest.approx(i["demand_kw"] + p)
