"""Inspectable tabular Q-learning baseline and train-only state discretization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class QConfig:
    alpha: float = 0.15
    gamma: float = 0.97
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    episodes: int = 1500
    soc_bins: int = 9

    def __post_init__(self):
        if not (0 < self.alpha <= 1 and 0 <= self.gamma <= 1):
            raise ValueError("Invalid alpha or gamma")
        if not (0 <= self.epsilon_min <= self.epsilon_start <= 1 and 0 < self.epsilon_decay <= 1):
            raise ValueError("Invalid exploration schedule")
        if self.episodes < 1 or self.soc_bins < 2:
            raise ValueError("Invalid training budget or SOC resolution")


class QAgent:
    def __init__(self, train_demand: np.ndarray, config: QConfig, seed: int):
        self.config = config
        # No validation/test statistics enter bins or input scaling.
        self.demand_edges = np.quantile(train_demand, [0.2, 0.4, 0.6, 0.8])
        self.peak_edges = np.quantile(train_demand, [0.5, 0.75, 0.9, 0.99])
        self.scale = max(float(np.quantile(train_demand, 0.99)), 1e-6)
        self.q = np.zeros((24, 5, config.soc_bins, 5, 5), dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    def state(self, env):
        hour = min(env.hour, 23)
        return (
            hour,
            int(np.digitize(env.demand[hour], self.demand_edges)),
            min(
                self.config.soc_bins - 1,
                int(env.energy / env.config.capacity_kwh * self.config.soc_bins),
            ),
            int(np.digitize(env.peak, self.peak_edges)),
        )

    def act(self, state, mask, epsilon=0.0):
        legal = np.flatnonzero(mask)
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.choice(legal))
        values = self.q[state]
        best = np.max(values[legal])
        # Deterministic tie-breaking prefers idle, then the smallest power magnitude.
        return next(a for a in [2, 1, 3, 0, 4] if mask[a] and values[a] >= best - 1e-12)

    def update(self, state, action, reward, next_state, next_mask, done):
        bootstrap = 0.0 if done else float(np.max(self.q[next_state][next_mask]))
        target = reward + self.config.gamma * bootstrap
        error = target - self.q[state][action]
        self.q[state][action] += self.config.alpha * error
        return float(error)

    def save(self, path: Path):
        np.savez_compressed(
            path,
            q=self.q,
            demand_edges=self.demand_edges,
            peak_edges=self.peak_edges,
            scale=self.scale,
            **asdict(self.config),
        )

    @classmethod
    def load(cls, path: Path):
        with np.load(path) as z:
            config = QConfig(**{k: z[k].item() for k in asdict(QConfig())})
            obj = cls(np.ones(20), config, 0)
            obj.q = z["q"].copy()
            obj.demand_edges = z["demand_edges"].copy()
            obj.peak_edges = z["peak_edges"].copy()
            obj.scale = float(z["scale"])
        return obj
