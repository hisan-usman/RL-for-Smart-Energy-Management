# Smart Energy Lab

**Reinforcement learning for battery scheduling on real household demand.**

Muhammad Hisan Usman · PSID 2528379 · ELET 6303 · University of Houston · Fall 2026

![Held-out controller comparison](artifacts/benchmark/figures/controller_comparison.png)

The project compares Q-learning and Double DQN with a tariff-rule controller,
no battery, and a perfect-foresight optimization bound. Demand is real UCI data.
The battery, prices, wear model, and control interactions are simulated.

**Measured result on 314 held-out days** — Double DQN saves **12.7%** versus no
battery, Q-learning saves **2.5%**, and the tariff rule saves **14.9%**. The rule
beats both learned policies on mean bill. Learned controllers also increase
mean daily operational peak versus no battery. No physical violations occur
under the shared safety layer. This is an engineering benchmark, not a claim
of a new globally state-of-the-art algorithm or real utility savings.

## Start here

- [Final report](reports/final_report.pdf) — methods, controlled experiments and interpretation.
- [Presentation](reports/presentation.pptx) — 12 editable slides with speaker notes.
- [Code walkthrough](docs/WALKTHROUGH.md) — equations, units and implementation decisions.
- [Demonstration guide](docs/DEMO.md) — 10–12 minute delivery and dashboard instructions.
- [Requirements map](docs/requirements.md) — assignment coverage.
- [Assistance disclosure](docs/AI_USAGE.md) — required identification of assisted portions.
- [PR review guide](docs/REVIEW_GUIDE.md) — feature boundaries and merge sequence.

## Install and reproduce

Python 3.11 or newer is required. Python 3.12 is the recorded execution version.
From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -e '.[all]'
python -m pytest -q
rl-energy benchmark
rl-energy report
streamlit run app.py
```

The dashboard opens at `http://localhost:8501`. The committed benchmark and
processed data let you explore it immediately after installation without
retraining. The complete benchmark trains 24 runs, each with 1,500 daily
episodes; runtime depends on the host. It overwrites `artifacts/benchmark/`.
Initial dependency installation requires internet; experiments on the included
processed data run offline. The oracle and scientific packages require no
private account, cloud endpoint, or GPU.

For a pinned reproduction of the recorded environment, install
`requirements-lock.txt` before the editable package. That lock includes the
original Python 3.12 environment's report/QA libraries. On a different platform
or Python version, use the dependency bounds in `pyproject.toml`.

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
```

To download and clean the original UCI archive, run `rl-energy prepare`. Raw
data are excluded from Git; the compact processed partitions and SHA-256
provenance are included. To rerun without overwriting published evidence,
use `rl-energy benchmark --output artifacts/reproduction`. The plotting CLI,
report builder and dashboard target the canonical `artifacts/benchmark` directory.

## Scientific controls

| Decision | Implementation |
|---|---|
| Chronological split | Train 2007–2008, validate 2009, test 2010 |
| Missing measurements | Require 54 valid minutes/hour and complete days; no interpolation |
| Training-only preprocessing | Demand quantiles and 99th-percentile scale |
| Identical physics | 8 kWh, 2 kW, 10–90% SOC, 95% efficiency per direction |
| Causal input | Current demand, clock, SOC, tariff, time remaining, running peak |
| Fair accounting | Terminal deficit/surplus settlement includes efficiency and wear |
| Controlled factors | Q learning rate, discount, and exploration decay |
| Repeated trials | Seeds 7, 19, 42; same training-day schedules |
| Selection | Validation checkpoints and mean validation reward, before testing |
| Uncertainty | Paired seven-retained-day block bootstrap plus seed variability |
| Safety metrics | Separate clipped requests and physical violations |
| Optimization bound | Continuous-action LP with future demand, explicitly noncausal |

The baseline is alpha 0.15, gamma 0.97, epsilon decay 0.995. Each of three
factors has three levels while other factors stay fixed, giving seven unique
Q configurations. The selected Q setting uses decay 0.999. Double DQN uses
a separate fixed neural configuration. All selected-model seeds remain in the
test summary. It is not an equally sized hyperparameter search for both methods.

## Repository structure

```text
src/rl_energy/      data, physics, controllers, learning, evaluation, plots and report
tests/             unit, integration, recorded-evidence and dashboard checks
configs/           predeclared experiment settings
data/processed/    real hourly partitions and provenance (CC BY 4.0)
artifacts/benchmark/
  models/          validation-selected Q and Double DQN checkpoints
  training/        all 24 training and validation histories
  figures/         reproducible scientific figures
  *.csv, *.json    daily metrics, trajectories, settings and manifest
reports/           final PDF and editable presentation
docs/              walkthrough, demo, disclosure, requirements and PR guide
app.py             interactive evidence explorer and sizing sandbox
```

## Limits and interpretation

Three seeds and one household do not establish universal rankings. Hourly
averaging hides shorter demand peaks. Daily resets and off-peak terminal
settlement simplify continuous operations. Prices and degradation are assumptions.
A safety layer guarantees constraints, so zero violations do not show that
unconstrained RL learned safety. The oracle sees future demand and permits
continuous power; it bounds the combined objective, not necessarily bill alone.
No physical battery deployment was performed.

## Data and research attribution

Hebrail, G., and Berard, A. (2006). *Individual Household Electric Power Consumption*.
UCI Machine Learning Repository. [DOI 10.24432/C58K54](https://doi.org/10.24432/C58K54).
CC BY 4.0. The included hourly derivative is attributed in its provenance file.

Van Hasselt, H., Guez, A., and Silver, D. (2016). *Deep Reinforcement Learning with
Double Q-learning*. AAAI. [Paper](https://arxiv.org/abs/1509.06461).

The environment follows the [Gymnasium API](https://gymnasium.farama.org/api/env/).
The neural implementation uses standard ideas documented in the
[PyTorch DQN tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html).

Muhammad Hisan Usman is the sole project author and team member. AI-assisted
implementation, drafting and verification are disclosed in `docs/AI_USAGE.md`
as required by the course. Git commits have no co-author trailers.
