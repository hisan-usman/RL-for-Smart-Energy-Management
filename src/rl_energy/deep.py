"""Double DQN with replay, a target network and legal-action Bellman targets.

Online network selects the next action, target network evaluates it (van Hasselt
et al., 2016). No oracle trajectories or future load enter training. CPU execution
and seeded RNGs favor reproducibility over accelerator-specific throughput.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class DQNConfig:
    learning_rate: float = 0.0003
    gamma: float = 0.97
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    episodes: int = 1500
    hidden: int = 64
    batch_size: int = 64
    buffer_size: int = 50000
    warmup: int = 512
    target_interval: int = 500
    update_every: int = 4


def network(hidden):
    return nn.Sequential(
        nn.Linear(7, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 5)
    )


def double_target(online_values, target_values, next_mask, rewards, done, gamma):
    """Separate selection/evaluation and suppress bootstrapping at true terminal states."""
    choice = online_values.masked_fill(~next_mask, -torch.inf).argmax(dim=1, keepdim=True)
    bootstrap = target_values.gather(1, choice).squeeze(1)
    return rewards + gamma * (~done).float() * bootstrap


class DQNAgent:
    def __init__(self, config: DQNConfig, seed: int, scale: float):
        self.config = config
        self.scale = scale
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self.online = network(config.hidden)
        self.target = network(config.hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)
        n = config.buffer_size
        self.buffer = dict(
            obs=np.zeros((n, 7), np.float32),
            nxt=np.zeros((n, 7), np.float32),
            action=np.zeros(n, np.int64),
            reward=np.zeros(n, np.float32),
            done=np.zeros(n, bool),
            mask=np.zeros((n, 5), bool),
        )
        self.steps = 0

    def act(self, obs, mask, epsilon=0.0):
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        with torch.no_grad():
            q = self.online(torch.as_tensor(obs, dtype=torch.float32))
            return int(q.masked_fill(~torch.as_tensor(mask), -torch.inf).argmax())

    def update(self, obs, action, reward, nxt, mask, done):
        c = self.config
        idx = self.steps % c.buffer_size
        for key, value in dict(
            obs=obs, nxt=nxt, action=action, reward=reward, done=done, mask=mask
        ).items():
            self.buffer[key][idx] = value
        self.steps += 1
        if self.steps < c.warmup or self.steps % c.update_every:
            return None
        ix = self.rng.choice(min(self.steps, c.buffer_size), size=c.batch_size, replace=False)
        b = {k: torch.as_tensor(v[ix]) for k, v in self.buffer.items()}
        with torch.no_grad():
            target = double_target(
                self.online(b["nxt"]),
                self.target(b["nxt"]),
                b["mask"],
                b["reward"],
                b["done"],
                c.gamma,
            )
        prediction = self.online(b["obs"]).gather(1, b["action"][:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(prediction, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        if self.steps % c.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path: Path):
        torch.save(
            dict(config=asdict(self.config), scale=self.scale, weights=self.online.state_dict()),
            path,
        )

    @classmethod
    def load(cls, path: Path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        agent = cls(DQNConfig(**payload["config"]), 0, payload["scale"])
        agent.online.load_state_dict(payload["weights"])
        agent.target.load_state_dict(payload["weights"])
        return agent
