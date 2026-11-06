"""Safe battery physics and a finite 24-hour Gymnasium control problem.

All power values are kW and the interval is one hour. Positive battery power
charges from the grid; negative power supplies demand. Export is forbidden.
Future demand is never returned in observations. The five commands use grid-side
power, so charging adds eta*p energy and discharging removes abs(p)/eta.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass(frozen=True)
class BatteryConfig:
    capacity_kwh: float = 8.0
    power_kw: float = 2.0
    efficiency: float = 0.95  # Per direction; round-trip efficiency = 0.9025.
    min_soc: float = 0.10
    max_soc: float = 0.90
    initial_soc: float = 0.50
    wear_per_kwh: float = 0.01
    peak_weight: float = 0.08  # EUR/kW daily objective proxy, not a real tariff.
    invalid_action_penalty: float = 0.25
    settlement_price: float = 0.12

    def __post_init__(self):
        if not (np.isfinite(list(asdict(self).values())).all()):
            raise ValueError("Battery parameters must be finite")
        if not (self.capacity_kwh > 0 and self.power_kw > 0 and 0 < self.efficiency <= 1):
            raise ValueError("Capacity, power and efficiency must be positive")
        if not (0 <= self.min_soc <= self.initial_soc <= self.max_soc <= 1):
            raise ValueError("SOC limits must bracket the initial SOC")
        if (
            min(
                self.wear_per_kwh,
                self.peak_weight,
                self.invalid_action_penalty,
                self.settlement_price,
            )
            < 0
        ):
            raise ValueError("Economic weights must be nonnegative")


def tariff(hour: int) -> float:
    """Synthetic EUR/kWh time-of-use schedule; never presented as a measured tariff."""
    return 0.12 if hour < 7 else (0.42 if 17 <= hour < 22 else 0.22)


def feasible_power(demand: float, energy: float, config: BatteryConfig) -> tuple[float, float]:
    low = max(
        -config.power_kw,
        -demand,
        -(energy - config.min_soc * config.capacity_kwh) * config.efficiency,
    )
    high = min(config.power_kw, (config.max_soc * config.capacity_kwh - energy) / config.efficiency)
    return min(0.0, low), max(0.0, high)


def terminal_settlement(energy: float, config: BatteryConfig) -> tuple[float, float, float]:
    """Equalize terminal energy in a separate accounting ledger.

    Deficit is replenished from the grid with efficiency losses; excess is valued
    at recoverable grid energy at the same off-peak reference price. The ledger
    adds wear for this energy movement. This removes free initial battery energy.
    Settlement is an accounting adjustment, not a 25th physical control interval,
    and is excluded from the 24-hour operational peak metric.
    """
    gap = config.initial_soc * config.capacity_kwh - energy
    grid = gap / config.efficiency if gap >= 0 else gap * config.efficiency
    return grid * config.settlement_price, abs(grid) * config.wear_per_kwh, grid


class EnergyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self, demand: np.ndarray, config: BatteryConfig | None = None, demand_scale: float = 4.0
    ):
        super().__init__()
        self.demand = np.asarray(demand, dtype=np.float64)
        if (
            self.demand.shape != (24,)
            or not np.isfinite(self.demand).all()
            or (self.demand < 0).any()
        ):
            raise ValueError("Expected 24 finite nonnegative hourly demands")
        self.config = config or BatteryConfig()
        if not np.isfinite(demand_scale) or demand_scale <= 0:
            raise ValueError("demand_scale must be positive")
        self.demand_scale = demand_scale
        self.commands = np.linspace(-self.config.power_kw, self.config.power_kw, 5)
        self.action_space = spaces.Discrete(5)
        # sin time, cos time, demand, SOC, price, time left, running peak.
        largest = np.finfo(np.float32).max
        self.observation_space = spaces.Box(
            np.array([-1, -1, 0, 0, 0, 0, 0], dtype=np.float32),
            np.array([1, 1, largest, 1, 1, 1, largest], dtype=np.float32),
        )
        self.done = True

    def _obs(self):
        hour = min(self.hour, 23)
        return np.array(
            [
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
                self.demand[hour] / self.demand_scale,
                self.energy / self.config.capacity_kwh,
                tariff(hour) / 0.42,
                (24 - self.hour) / 24,
                self.peak / self.demand_scale,
            ],
            dtype=np.float32,
        )

    def mask(self):
        if self.done:
            return np.array([False, False, True, False, False])
        lo, hi = feasible_power(self.demand[self.hour], self.energy, self.config)
        return (self.commands >= lo - 1e-9) & (self.commands <= hi + 1e-9)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.hour = 0
        self.energy = self.config.initial_soc * self.config.capacity_kwh
        self.peak = 0.0
        self.done = False
        return self._obs(), {"action_mask": self.mask()}

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before stepping a completed episode")
        if not self.action_space.contains(action):
            raise ValueError("Action must be an integer from 0 to 4")
        c = self.config
        demand = float(self.demand[self.hour])
        requested = float(self.commands[action])
        lo, hi = feasible_power(demand, self.energy, c)
        power = float(np.clip(requested, lo, hi))
        clipped = int(abs(requested - power) > 1e-8)
        before = self.energy
        self.energy += power * c.efficiency if power >= 0 else power / c.efficiency
        grid = max(0.0, demand + power)
        energy_cost = grid * tariff(self.hour)
        wear = abs(power) * c.wear_per_kwh
        peak_increment = max(self.peak, grid) - self.peak
        self.peak = max(self.peak, grid)
        self.hour += 1
        self.done = self.hour == 24
        settlement, settle_wear, settle_grid = (
            terminal_settlement(self.energy, c) if self.done else (0.0, 0.0, 0.0)
        )
        reward = -(
            energy_cost
            + wear
            + c.peak_weight * peak_increment
            + c.invalid_action_penalty * clipped
            + settlement
            + settle_wear
        )
        physical_violation = int(
            self.energy < c.min_soc * c.capacity_kwh - 1e-8
            or self.energy > c.max_soc * c.capacity_kwh + 1e-8
            or grid < -1e-8
        )
        info = dict(
            hour=self.hour - 1,
            demand_kw=demand,
            grid_kw=grid,
            requested_kw=requested,
            battery_kw=power,
            energy_before_kwh=before,
            energy_after_kwh=self.energy,
            soc=self.energy / c.capacity_kwh,
            price=tariff(self.hour - 1),
            energy_cost=energy_cost,
            settlement_cost=settlement,
            settlement_grid_kwh=settle_grid,
            wear_cost=wear + settle_wear,
            peak_kw=self.peak,
            reward=reward,
            clipped_requests=clipped,
            physical_violations=physical_violation,
            action_mask=self.mask(),
        )
        return self._obs(), float(reward), self.done, False, info
