"""Predeclared OFAT benchmark, validation freeze, then untouched-period testing."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from rl_energy.agents import QAgent, QConfig
from rl_energy.baselines import idle_action, oracle, rule_action
from rl_energy.data import load_days, sha256
from rl_energy.deep import DQNAgent, DQNConfig
from rl_energy.environment import BatteryConfig
from rl_energy.evaluation import paired_block_interval, rollout
from rl_energy.training import policy_for, train_agent, validate


def check_study(config):
    required = {"alpha", "gamma", "epsilon_decay"}
    varied = set()
    for name, delta in config["q_variants"].items():
        if len(delta) > 1 or not set(delta) <= required:
            raise ValueError(f"{name} must vary at most one baseline factor")
        varied.update(delta)
    if varied != required or len(config["seeds"]) < 2:
        raise ValueError("Three factors and multiple seeds required")


def choose_config(frame):
    means = frame.groupby("variant").reward.mean()
    return sorted(means.index, key=lambda k: (-means[k], k))[0]


def run_benchmark(root: Path, config_path: Path, output: Path):
    settings = json.loads(config_path.read_text())
    check_study(settings)
    battery = BatteryConfig(**settings["battery"])
    # Capture source identity before producing any run outputs.
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True
        ).stdout.strip()
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    (output / "training").mkdir(exist_ok=True)
    train, _ = load_days(root / "data/processed/train.csv")
    validation, _ = load_days(root / "data/processed/validation.csv")
    val_records = []
    paths = {}
    for variant, delta in settings["q_variants"].items():
        cfg = QConfig(**{**settings["q_baseline"], **delta, "episodes": settings["episodes"]})
        for seed in settings["seeds"]:
            directory = root / "artifacts/runs" / output.name / f"{variant}_{seed}"
            agent = QAgent(train, cfg, seed)
            checkpoint, meta = train_agent(
                agent, train, validation, battery, seed, directory, settings["check_every"]
            )
            restored = QAgent.load(checkpoint)
            score = validate(restored, validation, battery)
            val_records.append(
                dict(
                    algorithm="Q-learning",
                    variant=variant,
                    seed=seed,
                    **asdict(cfg),
                    **score,
                    seconds=meta["seconds"],
                    best_episode=meta["best_episode"],
                )
            )
            paths[(variant, seed)] = checkpoint
            shutil.copy2(
                directory / "training.json", output / "training" / f"{variant}_{seed}.json"
            )
            print(
                f"Q-learning {variant} seed {seed}: validation reward {score['reward']:.4f}",
                flush=True,
            )
    q_frame = pd.DataFrame(val_records)
    chosen = choose_config(q_frame)
    for seed in settings["seeds"]:
        cfg = DQNConfig(**{**settings["dqn"], "episodes": settings["episodes"]})
        agent = DQNAgent(cfg, seed, float(np.quantile(train, 0.99)))
        directory = root / "artifacts/runs" / output.name / f"ddqn_{seed}"
        checkpoint, meta = train_agent(
            agent, train, validation, battery, seed, directory, settings["check_every"]
        )
        restored = DQNAgent.load(checkpoint)
        score = validate(restored, validation, battery)
        val_records.append(
            dict(
                algorithm="Double DQN",
                variant="ddqn",
                seed=seed,
                **asdict(cfg),
                **score,
                seconds=meta["seconds"],
                best_episode=meta["best_episode"],
            )
        )
        paths[("ddqn", seed)] = checkpoint
        shutil.copy2(directory / "training.json", output / "training" / f"ddqn_{seed}.json")
        print(f"Double DQN seed {seed}: validation reward {score['reward']:.4f}", flush=True)
    fullval = pd.DataFrame(val_records)
    fullval.to_csv(output / "validation_runs.csv", index=False)
    # Freeze all choices before loading test measurements or inspecting test scores.
    representatives = {}
    for variant in [chosen, "ddqn"]:
        ordered = fullval.loc[fullval.variant == variant].sort_values(["reward", "seed"])
        representatives[variant] = int(ordered.iloc[len(ordered) // 2].seed)
    qmean = float(fullval.loc[fullval.variant == chosen, "reward"].mean())
    dmean = float(fullval.loc[fullval.variant == "ddqn", "reward"].mean())
    selection = dict(
        q_variant=chosen,
        representative_seeds=representatives,
        final_algorithm="Q-learning" if qmean >= dmean else "Double DQN",
        validation_reward_q=qmean,
        validation_reward_dqn=dmean,
        selection_rule=settings["selection"],
        test_used_for_selection=False,
    )
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    for variant in [chosen, "ddqn"]:
        for seed in settings["seeds"]:
            source = paths[(variant, seed)]
            shutil.copy2(source, output / "models" / f"{variant}_{seed}{source.suffix}")
    test, dates = load_days(root / "data/processed/test.csv")
    records = []
    traces = []
    for name, action in [("No battery", idle_action), ("Rule-based", rule_action)]:
        for day, date in zip(test, dates):
            metrics, trace = rollout(day, lambda env, obs: action(env), battery)
            records.append(dict(controller=name, seed=-1, date=date, **metrics))
            traces.extend(dict(controller=name, seed=-1, date=date, **row) for row in trace)
    for day, date in zip(test, dates):
        records.append(dict(controller="Oracle bound", seed=-1, date=date, **oracle(day, battery)))
    for name, variant, cls in [("Q-learning", chosen, QAgent), ("Double DQN", "ddqn", DQNAgent)]:
        for seed in settings["seeds"]:
            agent = cls.load(paths[(variant, seed)])
            for day, date in zip(test, dates):
                metrics, trace = rollout(day, policy_for(agent), battery, agent.scale)
                records.append(dict(controller=name, seed=seed, date=date, **metrics))
                if seed == representatives[variant]:
                    traces.extend(
                        dict(controller=name, seed=seed, date=date, **row) for row in trace
                    )
    daily = pd.DataFrame(records)
    daily.to_csv(output / "daily_metrics.csv", index=False)
    pd.DataFrame(traces).to_csv(output / "trajectories.csv", index=False)
    means = daily.groupby("controller").mean(numeric_only=True)
    # Within each day, average selected-model seeds before paired resampling.
    per_day = daily.groupby(["controller", "date"]).bill.mean().unstack("controller").sort_index()
    comparisons = {}
    for name in ["Q-learning", "Double DQN", "Rule-based", "Oracle bound"]:
        comparisons[name] = paired_block_interval(
            (per_day["No battery"] - per_day[name]).to_numpy()
        )
    summary = {
        name: {k: float(v) for k, v in row.items() if k != "seed"} for name, row in means.iterrows()
    }
    for name in summary:
        summary[name]["total_reward"] = summary[name]["reward"] * len(test)
        seed_means = daily.loc[daily.controller == name].groupby("seed").bill.mean()
        summary[name]["seed_mean_bill_std"] = (
            float(seed_means.std(ddof=1)) if len(seed_means) > 1 else 0.0
        )
    manifest = dict(
        settings=settings,
        selection=selection,
        battery=asdict(battery),
        test_days=len(test),
        test_start=dates[0],
        test_end=dates[-1],
        summary=summary,
        paired_bill_savings_intervals=comparisons,
        source_revision=revision,
        source_dirty_at_start=dirty,
        python=platform.python_version(),
        dependencies={
            p: importlib.metadata.version(p)
            for p in ["numpy", "pandas", "scipy", "torch", "gymnasium", "matplotlib"]
        },
        data_sha256={p.name: sha256(p) for p in (root / "data/processed").glob("*.csv")},
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    from rl_energy.plots import make_plots

    make_plots(root, output)
    print(json.dumps(dict(selection=selection, summary=summary), indent=2), flush=True)
    return manifest
