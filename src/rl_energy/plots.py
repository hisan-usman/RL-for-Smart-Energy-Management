"""Publication figures generated only from actual recorded data and experiment logs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rl_energy.agents import QAgent
from rl_energy.data import load_days
from rl_energy.environment import BatteryConfig, EnergyEnv

COLORS = ["#94a3b8", "#d97706", "#2563eb", "#059669", "#7c3aed"]
ORDER = ["No battery", "Rule-based", "Q-learning", "Double DQN", "Oracle bound"]


def make_plots(root: Path, output: Path):
    dest = output / "figures"
    dest.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(dest / f"{name}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    manifest = json.loads((output / "manifest.json").read_text())
    selection = manifest["selection"]
    fig, ax = plt.subplots(figsize=(10, 3))
    for name, color in zip(["train", "validation", "test"], ["#2563eb", "#d97706", "#059669"]):
        d = pd.read_csv(
            root / "data/processed" / f"{name}.csv", parse_dates=["timestamp"]
        ).set_index("timestamp")
        ax.plot(
            d.resample("D").demand_kw.mean(), label=name.capitalize(), color=color, linewidth=0.8
        )
    ax.set(
        xlabel="Source local date",
        ylabel="Daily mean demand (kW)",
        title="Chronological demand partitions",
    )
    ax.legend(ncols=3)
    save(fig, "data_overview")
    val = pd.read_csv(output / "validation_runs.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, factor, variants in zip(
        axes,
        ["alpha", "gamma", "epsilon_decay"],
        [
            ["alpha_005", "baseline", "alpha_040"],
            ["gamma_090", "baseline", "gamma_0995"],
            ["decay_099", "baseline", "decay_0999"],
        ],
    ):
        part = val.loc[val.variant.isin(variants)]
        grouped = part.groupby(factor).reward.agg(["mean", "std"]).sort_index()
        ax.errorbar(
            range(len(grouped)),
            grouped["mean"],
            yerr=grouped["std"],
            marker="o",
            capsize=4,
            color="#2563eb",
        )
        ax.set(
            xticks=range(len(grouped)),
            xticklabels=[f"{v:g}" for v in grouped.index],
            xlabel=factor,
            ylabel="Validation daily reward (EUR proxy)",
        )
        ax.grid(alpha=0.2)
    save(fig, "parameter_study")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for variant, label, color in [
        (selection["q_variant"], "Selected Q-learning", "#2563eb"),
        ("ddqn", "Double DQN", "#059669"),
    ]:
        histories = []
        for seed in manifest["settings"]["seeds"]:
            payload = json.loads((output / "training" / f"{variant}_{seed}.json").read_text())
            histories.append(pd.DataFrame(payload["history"]).set_index("episode"))
        for ax, key in zip(axes, ["train_reward", "validation_reward"]):
            joined = pd.concat([h[key] for h in histories], axis=1).dropna()
            if key == "train_reward":
                joined = joined.rolling(75, min_periods=1).mean()
            mean = joined.mean(axis=1)
            sd = joined.std(axis=1)
            ax.plot(mean.index, mean, label=label, color=color)
            ax.fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.15)
            ax.set(xlabel="Training episodes", ylabel="Daily reward (EUR objective proxy)")
            ax.grid(alpha=0.2)
    axes[0].set_title("Exploratory training, 75-episode mean")
    axes[1].set_title("Greedy validation on 48 fixed days")
    axes[1].legend(fontsize=8)
    save(fig, "learning_curves")
    daily = pd.read_csv(output / "daily_metrics.csv")
    summary = daily.groupby("controller")[["bill", "peak_kw"]].mean().reindex(ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, label in zip(
        axes,
        ["bill", "peak_kw"],
        ["Mean daily bill incl. settlement (EUR)", "Mean daily operational peak (kW)"],
    ):
        ax.bar(range(5), summary[key], color=COLORS)
        ax.set(xticks=range(5), xticklabels=ORDER, ylabel=label)
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=0.2)
    save(fig, "controller_comparison")
    trace = pd.read_csv(output / "trajectories.csv")
    base = daily.loc[daily.controller == "No battery"].sort_values("bill")
    date = base.iloc[len(base) // 2].date
    worst = base.sort_values("peak_kw").iloc[-1].date
    for filename, chosen in [("representative_day", date), ("stress_day", worst)]:
        fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
        for name, color in zip(ORDER[:4], COLORS[:4]):
            d = trace.loc[(trace.controller == name) & (trace.date == chosen)].sort_values("hour")
            if name == "No battery":
                axes[0].plot(d.hour, d.demand_kw, "--", color=color, label="Measured demand")
            else:
                axes[0].plot(d.hour, d.grid_kw, color=color, label=name)
                axes[1].step(d.hour, d.battery_kw, where="post", color=color, label=name)
                # Include the known initial SOC so all 24 transitions are visible.
                axes[2].plot(
                    range(25), [manifest["battery"]["initial_soc"], *d.soc], color=color, label=name
                )
        axes[0].set(ylabel="Demand / import (kW)", title=f"Evaluation day {chosen}")
        axes[1].set(ylabel="Battery power (kW)")
        axes[2].set(ylabel="SOC (fraction)", xlabel="Local hour", ylim=(0, 1))
        axes[2].axhline(0.1, color="gray", linestyle=":")
        axes[2].axhline(0.9, color="gray", linestyle=":")
        for ax in axes:
            ax.grid(alpha=0.2)
        axes[0].legend(ncols=2, fontsize=8)
        save(fig, filename)
    dates = dict(
        representative=date,
        stress=worst,
        representative_rule="median no-battery daily bill",
        stress_rule="maximum no-battery operational peak",
    )
    (output / "figure_periods.json").write_text(json.dumps(dates, indent=2) + "\n")
    variant = selection["q_variant"]
    seed = selection["representative_seeds"][variant]
    agent = QAgent.load(output / "models" / f"{variant}_{seed}.npz")
    train, _ = load_days(root / "data/processed/train.csv")
    battery = BatteryConfig(**manifest["battery"])
    env = EnergyEnv(np.ones(24) * np.median(train), battery, agent.scale)
    env.reset()
    socs = np.linspace(0.1, 0.9, 17)
    actions = np.zeros((len(socs), 24))
    for i, soc in enumerate(socs):
        for hour in range(24):
            env.hour = hour
            env.energy = soc * battery.capacity_kwh
            env.peak = 2.0
            actions[i, hour] = env.commands[agent.act(agent.state(env), env.mask())]
    fig, ax = plt.subplots(figsize=(10, 3.3))
    im = ax.imshow(
        actions,
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        vmin=-2,
        vmax=2,
        extent=(-0.5, 23.5, 0.075, 0.925),
    )
    ax.set(
        xlabel="Local hour",
        ylabel="SOC (fraction)",
        title="Masked Q-learning policy at fixed demand and 2 kW running peak",
    )
    fig.colorbar(im, ax=ax, label="Charge (+) / discharge (-) power (kW)")
    save(fig, "policy_heatmap")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for name, color in zip(ORDER[1:4], COLORS[1:4]):
        rows = daily.loc[daily.controller == name].groupby("date").bill.mean()
        baseline = daily.loc[daily.controller == "No battery"].set_index("date").bill
        saving = (baseline - rows).sort_index()
        ax.plot(
            pd.to_datetime(saving.index),
            saving.rolling(14, min_periods=1).mean(),
            label=name,
            color=color,
        )
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set(
        xlabel="Test date",
        ylabel="Daily savings vs no battery (EUR)",
        title="Temporal generalization, 14-retained-day moving mean",
    )
    ax.legend()
    save(fig, "generalization")
