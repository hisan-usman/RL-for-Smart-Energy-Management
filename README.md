# Reinforcement Learning for Smart Energy Management

**Learning when to store electricity, when to use it, and whether learning beats a simple rule.**

A reproducible battery-control study using real household electricity measurements,
Q-learning, Double DQN, and an interactive React dashboard. Historical demand is
measured; the battery, control actions, and electricity tariff are simulated.

**Author** — Muhammad Hisan Usman

**Course** — ELET 6303 · Applied Neural Networks · University of Houston · Fall 2026

[Run the dashboard](#run-the-dashboard) · [Results](#held-out-results) ·
[How RL works](#how-reinforcement-learning-works) · [Experiments](#controlled-experiments) ·
[Source and evidence](#repository-guide)

## The question

Can a reinforcement-learning agent reduce household electricity costs by charging
a battery during cheap hours and discharging during expensive hours, while
respecting storage constraints and accounting for wear and peak demand?

The project compares five approaches on identical held-out days:

| Controller | Decision method |
| --- | --- |
| No battery | Supply the measured household demand directly from the grid |
| Rule-based | Choose the largest feasible charge overnight (00–06h), the largest feasible discharge during expensive hours (17–21h), and idle otherwise |
| Q-learning | Learn a table of action values from discretized states |
| Double DQN | Learn action values from continuous observations using a neural network |
| Oracle bound | Optimize continuous battery power with perfect knowledge of the entire day's demand; a reference bound on the combined objective |

## Held-out results

**Double DQN is the strongest learned controller, but the rule-based controller
achieves lower electricity costs than both RL methods.** This finding is part of
the analysis rather than a claim that RL must always outperform a simple policy.

Results below cover **314 retained test days in 2010**. Learned metrics average
three training seeds, **7, 19 and 42**. Savings are relative to no battery.

| Controller | Mean daily bill | Cost savings | Mean daily reward ↑ | Mean daily peak | Physical violations |
| --- | --- | --- | --- | --- | --- |
| No battery | €6.64 | 0.0% | −6.846 | 2.585 kW | 0 |
| Rule-based | €5.65 | 14.9% | −5.963 | 2.873 kW | 0 |
| Q-learning | €6.47 | 2.5% | −6.772 | 2.860 kW | 0 |
| Double DQN | €5.80 | 12.7% | −6.133 | 2.736 kW | 0 |
| Oracle bound | €5.09 | 23.4% | −5.369 | 1.887 kW | 0 |

![Held-out controller comparison showing mean daily electricity bill and operational peak](artifacts/benchmark/figures/controller_comparison.png)

Bills include end-of-day energy settlement. Reward additionally includes battery
wear and a peak penalty, so bill and reward are different metrics. Lower cost
does **not** imply a lower peak: all three causal battery controllers increase
mean peak demand relative to the no-battery baseline in this experiment. The
oracle has perfect foresight and continuous actions; it is not a deployable policy
or a bound on electricity cost alone.

Double DQN saves an average **€0.84 per day**, with a paired 95% block-bootstrap
interval of approximately **€0.75–€0.93**. This interval uses 2,000 repeats over
seven retained-day blocks after averaging learned seeds within each date. It
captures day-sampling uncertainty, not all training or household uncertainty.

Exact values, total rewards and per-seed/day results are available in the
[experiment manifest](artifacts/benchmark/manifest.json) and
[daily metrics](artifacts/benchmark/daily_metrics.csv).

## Run the dashboard

Requirements: **Python 3.11+**, **Node.js 24**, and **pnpm 11.25.0**.
Run these commands from a terminal:

```sh
git clone https://github.com/hisan-usman/RL-for-Smart-Energy-Management.git
cd RL-for-Smart-Energy-Management
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
npm install --global pnpm@11.25.0
cd web
pnpm install --frozen-lockfile
pnpm build
cd ..
rl-energy dashboard
```

Open **[http://127.0.0.1:8501](http://127.0.0.1:8501)**. On Windows, activate the
virtual environment with `.venv\Scripts\Activate.ps1` in PowerShell instead.
Cloning a private repository requires an authorized GitHub account.

The dashboard reads the included benchmark evidence, so **retraining is not
required**. Stop it with Ctrl+C. If port 8501 is occupied, use
`rl-energy dashboard --port 8502` and open that port instead. It serves only on
the local computer; sharing a localhost URL does not make it accessible from
someone else's computer.

| Dashboard view | What you can explore |
| --- | --- |
| Overview | Controller comparisons, cost savings, reward, peak demand, violations, uncertainty and temporal generalization |
| Control room | Demand, grid import, battery action, SOC and tariff for any retained test day; representative/stress shortcuts and a battery sandbox |
| Experiments | Parameter values, validation comparisons, learning curves and exploration schedules |
| Policy atlas | Actual saved Q values and feasible greedy actions across time, SOC, demand and running-peak bins |
| Data & method | Dataset cleaning, temporal splits, measured-demand profiles, environment assumptions, provenance and downloadable evidence |

Saved RL replay traces use validation-selected representative seeds: **Q-learning
7 and Double DQN 42**. Summary metrics average all three seeds. The battery
sandbox runs the **rule-based simulator** with custom capacity, power and
efficiency; it does not retrain RL agents or modify the published benchmark.

See the [dashboard guide](docs/DASHBOARD.md) for development instructions and
implementation details. The older Streamlit interface remains in `app.py`.

## How reinforcement learning works

Each training episode represents **one 24-hour day**. The battery starts at 50%
charge. At each hourly step, the agent observes the current state, chooses a
feasible action, receives a reward, and updates its action-value estimates.

| Element | Implementation |
| --- | --- |
| Observations | Time encoded as sine/cosine, current measured demand, SOC, tariff, time remaining and running peak |
| Tabular state | Hour × demand bin × SOC bin × running-peak bin; 24 × 5 × 9 × 5 combinations |
| Actions | Grid-side battery power of −2, −1, 0, +1 or +2 kW; positive charges, negative discharges |
| Battery | 8 kWh capacity, 2 kW power limit, 95% efficiency in each direction, SOC between 10% and 90% |
| Synthetic tariff | €0.12/kWh overnight, €0.42/kWh during 17–21h, €0.22/kWh otherwise |
| Reward | Negative energy cost, wear at €0.01/kWh, incremental peak penalty at €0.08/kW, invalid-action penalty and terminal settlement |
| Constraints | Mask infeasible actions before selection; the environment also clips invalid requests defensively |

**Q-learning** updates a table using the observed reward and the best feasible
next-state action value. The selected configuration uses α=.15, γ=.97 and
ε decay=.999. Deterministic ties prefer idle, followed by the smallest action
magnitude. Its table contains 27,000 action values.

**Double DQN** uses a **7 → 64 → 64 → 5** ReLU network with 4,997 parameters.
The online network chooses the next action and the target network evaluates it.
Training uses Adam (learning rate .0003), Huber loss, a 50,000-transition replay
buffer, batches of 64, target updates every 500 steps and gradient clipping.
Terminal states do not bootstrap future reward.

Both agents use ε-greedy exploration. They initially try random feasible actions
and increasingly favor learned actions, with a training exploration floor of .05.
Evaluation uses greedy actions. Scaling and discretization boundaries are fitted
on training data only. Causal agents receive no future demand.

At the end of a day, a settlement values the difference from initial stored
energy at €0.12/kWh, including efficiency and wear. This avoids giving an agent
free starting energy. Settlement is an accounting adjustment, not a 25th
operational hour.

![Training and checkpoint validation reward curves for selected Q-learning and Double DQN](artifacts/benchmark/figures/learning_curves.png)

Training rewards use a 75-episode moving average. Checkpoint validation uses
48 fixed days every 150 episodes. Shading is **one sample standard deviation
across three seeds**, not a confidence interval. The best validation checkpoint
is retained rather than automatically using the final episode.

## Data and evaluation

The source is the **[UCI Individual Household Electric Power Consumption dataset](https://doi.org/10.24432/C58K54)**,
licensed under **CC BY 4.0**. It contains 2,075,259 minute-level records from one
household. The pipeline identifies 25,979 missing/invalid power measurements,
computes hourly means only when at least 54 valid minutes exist, and retains
only days with all 24 valid hours. Missing values are not imputed.

| Partition | Period | Complete days | Hourly observations | Use |
| --- | --- | --- | --- | --- |
| Training | 2007–2008 | 723 | 17,352 | Learn policies and fit scaling/bins |
| Validation | 2009 | 359 | 8,616 | Select checkpoints and configurations |
| Test | January–November 2010 | 314 | 7,536 | Final held-out evaluation |

The incomplete 2006 year is excluded. The test set is not used to choose the
configuration, checkpoint or representative seed. Timestamps retain the source's
local wall-clock interpretation; timezone and daylight-saving behavior are not
inferred. See [data provenance](data/processed/provenance.json) for counts and
SHA-256 hashes.

## Controlled experiments

Each run trains for **1,500 episodes**, with the same seed set and battery
assumptions. The Q-learning baseline is α=.15, γ=.97, ε decay=.995.

| Factor | Tested levels |
| --- | --- |
| Learning rate α | .05, .15, .40 |
| Discount factor γ | .90, .97, .995 |
| Exploration decay | .99, .995, .999 |

One Q-learning factor changes at a time while the other settings stay fixed.
Sharing the baseline gives **seven unique Q configurations × three seeds**, plus
**three Double DQN runs**, for **24 training runs**. Double DQN is a separate
algorithm comparison because it also changes representation and optimization.
Configurations are ranked using all 359 validation days.

![Controlled parameter study with validation reward and seed standard deviation](artifacts/benchmark/figures/parameter_study.png)

Slower exploration decay (.999) gives the strongest Q-learning configuration.
Fast decay (.99) selects episode-zero idle policies for all three seeds, showing
that additional training did not produce a better validation checkpoint under
that setting. Changing α or γ alone does not close the gap to Double DQN.
Full settings and individual runs are in [the benchmark configuration](configs/benchmark.json)
and [validation results](artifacts/benchmark/validation_runs.csv).

## A day of battery operation

The representative day, **2010-09-07**, is selected by median no-battery daily
bill. The stress day, **2010-11-20**, has the largest no-battery operational peak.
These rules use the baseline rather than selecting days where an RL agent looks
particularly successful.

![Representative day showing real demand, controlled grid import, battery actions and state of charge](artifacts/benchmark/figures/representative_day.png)

The top panel compares measured demand with grid import under each controller;
the middle shows charging/discharging commands; the bottom tracks stored energy.
RL traces use their validation-selected representative seeds. Initial SOC is
included, and dotted lines mark the feasible SOC bounds.

Additional figures: [real demand and temporal splits](artifacts/benchmark/figures/data_overview.png),
[stress-day operation](artifacts/benchmark/figures/stress_day.png),
[learned Q-policy](artifacts/benchmark/figures/policy_heatmap.png), and
[temporal generalization](artifacts/benchmark/figures/generalization.png).

## Reproduce and verify

For training and Python checks, install the additional dependencies:

```sh
python -m pip install -e '.[deep,dev]'
rl-energy benchmark --config configs/benchmark.json --output artifacts/runs/reproduction
ruff check .
pytest -q
```

The reproduction command writes to a separate directory to preserve the included
benchmark evidence. `rl-energy prepare` downloads and processes the public source
if the dataset needs to be recreated. `rl-energy plots` regenerates the figures
from the included `artifacts/benchmark` results.

Frontend checks, from `web/`:

```sh
pnpm format:check
pnpm test
pnpm build
```

Checks cover battery physics, energy accounting, legal actions, learning updates,
evaluation evidence and dashboard request handling. JavaScript tests cover
savings and seed/episode aggregation. CI also builds the frontend and checks
Python 3.11 and 3.12. Optional Streamlit checks require `pip install -e '.[demo]'`.

## Repository guide

```text
src/rl_energy/        Data preparation, environment, agents, training, evaluation and API
web/                 React dashboard, charts and frontend checks
configs/             Seeded benchmark settings and parameter variants
data/processed/      Clean chronological partitions and provenance
artifacts/benchmark/ Recorded metrics, training histories, models and figures
tests/               Python verification suite
docs/                Requirements, dashboard setup and assistance disclosure
```

Start with [the environment](src/rl_energy/environment.py),
[Q-learning](src/rl_energy/agents.py), [Double DQN](src/rl_energy/deep.py),
and [the training loop](src/rl_energy/training.py) to follow the implementation.
The [requirements map](docs/requirements.md) connects the study to the assignment.

## Limitations and next steps

The study demonstrates temporal generalization within **one household**, using
an idealized battery and synthetic tariff. Daily resets and terminal accounting
simplify continuous operation. It does not establish savings for other homes,
real utility tariffs, hardware installations or carbon emissions.

The rule-based controller's advantage makes longer training, improved state
coverage, reward tuning and multi-household evaluation useful future experiments.
Those improvements have not been measured here and are not claimed as results.

## Authorship and assistance

Muhammad Hisan Usman is the sole student author and contributor. AI-assisted
portions and verification are recorded in [the assistance disclosure](docs/AI_USAGE.md),
as required by the assignment. Automated checks do not establish personal
understanding; the implementation and findings should be explainable by the author.
