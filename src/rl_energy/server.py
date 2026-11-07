"""Local React dashboard API, backed exclusively by saved evidence and the simulator.

The API is read-only except for an in-memory rule-controller sandbox. No training,
files, credentials, or external services can be modified through a request.
"""

import json
import math
import mimetypes
from dataclasses import replace
from functools import cached_property
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
import pandas as pd

from rl_energy.agents import QAgent
from rl_energy.baselines import rule_action
from rl_energy.environment import BatteryConfig, EnergyEnv
from rl_energy.evaluation import rollout


def json_safe(value):
    """Strict JSON: missing validation cells become null, never nonstandard NaN."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class Evidence:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.artifacts = self.root / "artifacts/benchmark"

    def read(self, name):
        return json.loads((self.artifacts / name).read_text())

    @cached_property
    def manifest(self):
        return self.read("manifest.json")

    @cached_property
    def traces(self):
        return pd.read_csv(self.artifacts / "trajectories.csv")

    @cached_property
    def daily(self):
        return pd.read_csv(self.artifacts / "daily_metrics.csv")

    @cached_property
    def profiles(self):
        profiles = []
        for split in ("train", "validation", "test"):
            frame = pd.read_csv(self.root / f"data/processed/{split}.csv")
            frame["hour"] = pd.to_datetime(frame.timestamp).dt.hour
            hourly = frame.groupby("hour").demand_kw.agg(["mean", "min", "max"])
            profiles.append(dict(split=split, hourly=hourly.reset_index().to_dict("records")))
        return profiles

    def overview(self):
        daily = self.daily.groupby(["date", "controller"], as_index=False).mean(numeric_only=True)
        return dict(
            profiles=self.profiles,
            manifest=self.manifest,
            provenance=json.loads((self.root / "data/processed/provenance.json").read_text()),
            periods=self.read("figure_periods.json"),
            dates=sorted(self.traces.date.unique().tolist()),
            daily=daily[["date", "controller", "bill", "reward", "peak_kw"]].to_dict("records"),
        )

    def day(self, date):
        frame = self.traces[self.traces.date == date]
        if frame.empty:
            raise ValueError("Choose a retained test date.")
        return dict(
            date=date,
            trace=frame.to_dict("records"),
            metrics=self.daily[self.daily.date == date].to_dict("records"),
        )

    def experiments(self):
        runs = pd.read_csv(self.artifacts / "validation_runs.csv")
        curves = []
        # Checkpoint validation curves (48 fixed days); training rewards averaged
        # over the preceding 75 episodes to keep the payload small and interpretable.
        for path in sorted((self.artifacts / "training").glob("*.json")):
            run = json.loads(path.read_text())
            history = pd.DataFrame(run["history"])
            history["train_smooth"] = history.train_reward.rolling(75, min_periods=1).mean()
            sampled = history[(history.episode % 25 == 0) | history.validation_reward.notna()]
            curves.append(
                dict(run=path.stem, metadata=run["metadata"], history=sampled.to_dict("records"))
            )
        return dict(runs=runs.to_dict("records"), curves=curves)

    def policy(self, seed=7, demand_bin=2, peak_bin=2):
        if seed not in (7, 19, 42) or demand_bin not in range(5) or peak_bin not in range(5):
            raise ValueError("Invalid policy slice.")
        variant = self.manifest["selection"]["q_variant"]
        agent = QAgent.load(self.artifacts / f"models/{variant}_{seed}.npz")
        c = BatteryConfig(**self.manifest["battery"])
        # A cell represents the midpoint of its actual SOC discretization bin.
        cells = []
        for soc_bin in range(agent.config.soc_bins):
            soc = (soc_bin + 0.5) / agent.config.soc_bins
            if not c.min_soc <= soc <= c.max_soc:
                continue
            edges = [0, *agent.demand_edges, agent.demand_edges[-1] * 1.5]
            demand = float((edges[demand_bin] + edges[demand_bin + 1]) / 2)
            env = EnergyEnv(np.full(24, demand), c, agent.scale)
            env.reset()
            env.energy = soc * c.capacity_kwh
            for hour in range(24):
                env.hour = hour
                state = (hour, demand_bin, soc_bin, peak_bin)
                values = agent.q[state]
                action = agent.act(state, env.mask())
                cells.append(
                    dict(
                        hour=hour,
                        soc=soc,
                        action=action,
                        power=float(env.commands[action]),
                        q=values.tolist(),
                        visited=bool(np.any(values != 0)),
                    )
                )
        return dict(
            cells=cells,
            demand_edges=agent.demand_edges.tolist(),
            peak_edges=agent.peak_edges.tolist(),
            representative_demand=demand,
            nonzero=int(np.count_nonzero(agent.q)),
            total=int(agent.q.size),
        )

    def sandbox(self, body):
        if set(body) - {"date", "capacity_kwh", "power_kw", "efficiency"}:
            raise ValueError("Unknown sandbox setting.")
        date = body.get("date", self.read("figure_periods.json")["representative"])
        original = self.day(date)["trace"]
        demand = [r["demand_kw"] for r in original if r["controller"] == "No battery"]
        values = {}
        for key, bounds in {
            "capacity_kwh": (2, 24),
            "power_kw": (0.5, 6),
            "efficiency": (0.7, 1),
        }.items():
            value = body.get(key, getattr(BatteryConfig(), key))
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise ValueError(f"{key} must be a number.")
            if not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
                raise ValueError(f"{key} must be between {bounds[0]} and {bounds[1]}.")
            values[key] = value
        metrics, trace = rollout(
            np.array(demand), lambda env, obs: rule_action(env), replace(BatteryConfig(), **values)
        )
        return dict(
            metrics=metrics, trace=trace, config=values, controller="Rule-based", benchmark=False
        )


DOWNLOADS = {
    "daily_metrics.csv": "artifacts/benchmark/daily_metrics.csv",
    "validation_runs.csv": "artifacts/benchmark/validation_runs.csv",
    "trajectories.csv": "artifacts/benchmark/trajectories.csv",
    "manifest.json": "artifacts/benchmark/manifest.json",
    "provenance.json": "data/processed/provenance.json",
}


def handler_for(evidence):
    class Handler(BaseHTTPRequestHandler):
        def send(self, data, status=200, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def json(self, value, status=200):
            self.send(json.dumps(json_safe(value), allow_nan=False).encode(), status)

        def do_GET(self):
            parsed = urlsplit(self.path)
            path = unquote(parsed.path)
            query = parse_qs(parsed.query)
            try:
                if path == "/api/health":
                    return self.json({"status": "ok"})
                if path == "/api/overview":
                    return self.json(evidence.overview())
                if path == "/api/day":
                    return self.json(evidence.day(query.get("date", [""])[0]))
                if path == "/api/experiments":
                    return self.json(evidence.experiments())
                if path == "/api/policy":
                    return self.json(
                        evidence.policy(
                            int(query.get("seed", ["7"])[0]),
                            int(query.get("demand_bin", ["2"])[0]),
                            int(query.get("peak_bin", ["2"])[0]),
                        )
                    )
                if path.startswith("/api/"):
                    return self.json({"error": "Unknown endpoint"}, 404)
                if path.startswith("/download/"):
                    name = path.removeprefix("/download/")
                    if name not in DOWNLOADS:
                        return self.json({"error": "Unknown evidence file"}, 404)
                    target = evidence.root / DOWNLOADS[name]
                else:
                    dist = evidence.root / "web/dist"
                    target = (dist / path.lstrip("/")).resolve()
                    if not target.is_relative_to(dist.resolve()):
                        return self.json({"error": "Invalid path"}, 400)
                    if not target.is_file():
                        if Path(path).suffix:
                            return self.json({"error": "File not found"}, 404)
                        target = dist / "index.html"
                if not target.is_file():
                    return self.json(
                        {"error": "Build the React app first. See docs/DASHBOARD.md."}, 503
                    )
                kind = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                return self.send(target.read_bytes(), kind=kind)
            except (ValueError, TypeError):
                self.json({"error": "Invalid request parameters"}, 400)

        def do_POST(self):
            if self.path != "/api/sandbox":
                return self.json({"error": "Unknown endpoint"}, 404)
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 4096:
                    raise ValueError("Invalid body length")
                # Local-only app. Reject cross-origin form/fetch submissions.
                origin = self.headers.get("Origin")
                if origin and origin != f"http://{self.headers.get('Host')}":
                    return self.json({"error": "Cross-origin requests are disabled"}, 403)
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected an object")
                self.json(evidence.sandbox(body))
            except (ValueError, TypeError, KeyError) as exc:
                self.json({"error": str(exc)}, 400)

    return Handler


def serve(root, host="127.0.0.1", port=8501):
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("The dashboard is local-only. Use a loopback address.")
    with ThreadingHTTPServer((host, port), handler_for(Evidence(root))) as server:
        print(f"Energy Lab is ready at http://{host}:{port}", flush=True)
        server.serve_forever()
