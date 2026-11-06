"""Causal heuristic controllers and a deliberately noncausal optimization bound."""

import numpy as np
from scipy.optimize import linprog

from rl_energy.environment import BatteryConfig, EnergyEnv, tariff


def idle_action(env: EnergyEnv) -> int:
    return 2


def rule_action(env: EnergyEnv) -> int:
    """Charge off-peak, discharge during expensive hours; never inspect future load."""
    allowed = np.flatnonzero(env.mask())
    if env.hour < 7:
        return int(allowed[-1])
    if 17 <= env.hour < 22:
        return int(allowed[0])
    return 2


def oracle(demand: np.ndarray, config: BatteryConfig) -> dict:
    """Perfect-foresight continuous-action LP lower bound on the daily objective.

    Variables: 24 charge powers, 24 discharge powers, 25 battery energies,
    peak grid power, deficit settlement, surplus settlement. The oracle sees all
    24 future demands and permits continuous actions; it is NOT a deployable
    competitor or an RL training signal. All costs match the simulator ledger.
    """
    c = config
    demand = np.asarray(demand, dtype=float)
    prices = np.array([tariff(h) for h in range(24)])
    objective = np.zeros(76)
    objective[:24] = prices + c.wear_per_kwh
    objective[24:48] = -prices + c.wear_per_kwh
    objective[73] = c.peak_weight
    objective[74] = (c.settlement_price + c.wear_per_kwh) / c.efficiency
    objective[75] = (-c.settlement_price + c.wear_per_kwh) * c.efficiency
    eq = np.zeros((26, 76))
    rhs = np.zeros(26)
    eq[0, 48] = 1
    rhs[0] = c.initial_soc * c.capacity_kwh
    for h in range(24):
        eq[h + 1, 48 + h + 1] = 1
        eq[h + 1, 48 + h] = -1
        eq[h + 1, h] = -c.efficiency
        eq[h + 1, 24 + h] = 1 / c.efficiency
    eq[25, 72] = 1
    eq[25, 74], eq[25, 75] = 1, -1
    rhs[25] = rhs[0]
    ub = np.zeros((48, 76))
    bound = np.zeros(48)
    for h in range(24):
        ub[h, h], ub[h, 24 + h] = -1, 1
        bound[h] = demand[h]
        ub[24 + h, h], ub[24 + h, 24 + h], ub[24 + h, 73] = 1, -1, -1
        bound[24 + h] = -demand[h]
    limits = (
        [(0, c.power_kw)] * 48
        + [(c.min_soc * c.capacity_kwh, c.max_soc * c.capacity_kwh)] * 25
        + [(0, None)] * 3
    )
    result = linprog(
        objective, A_ub=ub, b_ub=bound, A_eq=eq, b_eq=rhs, bounds=limits, method="highs"
    )
    if not result.success:
        raise RuntimeError(result.message)
    v = result.x
    grid = demand + v[:24] - v[24:48]
    settlement_grid = v[74] / c.efficiency - v[75] * c.efficiency
    bill = float(grid @ prices + settlement_grid * c.settlement_price)
    wear = float(c.wear_per_kwh * (v[:48].sum() + v[74] / c.efficiency + v[75] * c.efficiency))
    return dict(
        bill=bill,
        energy_cost=float(grid @ prices),
        settlement_cost=float(settlement_grid * c.settlement_price),
        reward=-float(result.fun + demand @ prices),
        peak_kw=float(grid.max()),
        wear_cost=wear,
        throughput_kwh=float(v[:48].sum()),
        grid_kwh=float(grid.sum() + settlement_grid),
        clipped_requests=0,
        physical_violations=0,
        final_soc=float(v[72] / c.capacity_kwh),
    )
