"""Seeded training with validation-only checkpoint selection and atomic outputs."""

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rl_energy.agents import QAgent
from rl_energy.environment import BatteryConfig, EnergyEnv
from rl_energy.evaluation import rollout


def policy_for(agent):
    if isinstance(agent, QAgent):
        return lambda env, obs: agent.act(agent.state(env), env.mask())
    return lambda env, obs: agent.act(obs, env.mask())


def validate(agent, days, battery):
    policy = policy_for(agent)
    scores = [rollout(day, policy, battery, agent.scale)[0] for day in days]
    return {key: float(np.mean([s[key] for s in scores])) for key in scores[0]}


def train_agent(
    agent,
    train_days,
    validation_days,
    battery: BatteryConfig,
    seed: int,
    directory: Path,
    check_every: int = 150,
):
    directory.mkdir(parents=True, exist_ok=True)
    schedule = np.random.default_rng(seed + 10000)
    config = agent.config
    deep = not isinstance(agent, QAgent)
    checkpoint = directory / ("model.pt" if deep else "model.npz")
    # Deterministic spread across the validation year for checkpoint selection.
    ix = np.linspace(0, len(validation_days) - 1, min(48, len(validation_days)), dtype=int)
    val_days = validation_days[ix]
    histories = []
    best_reward = -np.inf
    start = time.perf_counter()
    for episode in range(config.episodes + 1):
        validation = None
        if episode % check_every == 0 or episode == config.episodes:
            validation = validate(agent, val_days, battery)
            if validation["reward"] > best_reward:
                best_reward = validation["reward"]
                best_episode = episode
                agent.save(checkpoint)
        if episode == config.episodes:
            histories.append(
                dict(
                    episode=episode,
                    epsilon=0.0,
                    train_reward=None,
                    validation_reward=validation["reward"],
                )
            )
            break
        epsilon = max(config.epsilon_min, config.epsilon_start * config.epsilon_decay**episode)
        env = EnergyEnv(train_days[schedule.integers(len(train_days))], battery, agent.scale)
        obs, _ = env.reset()
        state = agent.state(env) if not deep else None
        total = 0.0
        for _ in range(24):
            action = agent.act(obs if deep else state, env.mask(), epsilon)
            nxt, reward, done, _, info = env.step(action)
            if deep:
                agent.update(obs, action, reward, nxt, info["action_mask"], done)
            else:
                next_state = agent.state(env)
                agent.update(state, action, reward, next_state, info["action_mask"], done)
                state = next_state
            obs = nxt
            total += reward
        histories.append(
            dict(
                episode=episode,
                epsilon=epsilon,
                train_reward=total,
                validation_reward=None if validation is None else validation["reward"],
            )
        )
    metadata = dict(
        seed=seed,
        config=asdict(config),
        battery=asdict(battery),
        best_episode=best_episode,
        checkpoint_validation_reward=best_reward,
        checkpoint_validation_days=len(val_days),
        seconds=time.perf_counter() - start,
    )
    (directory / "training.json").write_text(
        json.dumps(dict(metadata=metadata, history=histories), indent=2) + "\n"
    )
    return checkpoint, metadata
