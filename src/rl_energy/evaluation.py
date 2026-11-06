"""Identical evaluation accounting and paired comparisons for all controllers."""

import numpy as np

from rl_energy.environment import BatteryConfig, EnergyEnv


def rollout(demand, policy, config=None, scale=4.0):
    env = EnergyEnv(demand, config or BatteryConfig(), scale)
    obs, _ = env.reset()
    trace = []
    for _ in range(24):
        action = int(policy(env, obs))
        obs, _, _, _, info = env.step(action)
        trace.append({k: v for k, v in info.items() if k != "action_mask"})

    def total(k):
        return float(sum(i[k] for i in trace))

    metrics = dict(
        bill=total("energy_cost") + total("settlement_cost"),
        energy_cost=total("energy_cost"),
        settlement_cost=total("settlement_cost"),
        reward=total("reward"),
        peak_kw=trace[-1]["peak_kw"],
        wear_cost=total("wear_cost"),
        throughput_kwh=float(sum(abs(i["battery_kw"]) for i in trace)),
        grid_kwh=total("grid_kw") + total("settlement_grid_kwh"),
        clipped_requests=int(total("clipped_requests")),
        physical_violations=int(total("physical_violations")),
        final_soc=trace[-1]["soc"],
    )
    return metrics, trace


def paired_block_interval(values, seed=6303, repeats=2000, block=7):
    """Moving-block bootstrap of paired day differences, preserving weekly dependence.

    Assumes input rows are in chronological order. Missing excluded days mean a
    block contains seven retained days, not necessarily seven consecutive dates.
    The interval quantifies day sampling, not all model/household uncertainty.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Expected finite paired differences")
    rng = np.random.default_rng(seed)
    size = min(block, len(values))
    starts = rng.integers(
        0, len(values) - size + 1, size=(repeats, int(np.ceil(len(values) / size)))
    )
    ix = (starts[:, :, None] + np.arange(size)).reshape(repeats, -1)[:, : len(values)]
    means = values[ix].mean(axis=1)
    return dict(
        mean=float(values.mean()),
        low=float(np.quantile(means, 0.025)),
        high=float(np.quantile(means, 0.975)),
        block_days=size,
        repeats=repeats,
    )
