# React Energy Lab

The primary dashboard is a React / JavaScript application in `web/`, served with
a local Python evidence API. The previous Streamlit application remains available
as `app.py` for compatibility. No benchmark retraining is required to explore the
saved evidence. The new dashboard does not depend on the report/presentation PR.

## Start from a fresh checkout

Use Python 3.11+ and Node.js 24 with pnpm 11.25.0. Run from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
corepack enable
corepack prepare pnpm@11.25.0 --activate
cd web
pnpm install --frozen-lockfile
pnpm build
cd ..
rl-energy dashboard
```

Open <http://127.0.0.1:8501>. Stop an existing Streamlit server on that port first,
or start with `rl-energy dashboard --port 8502`. Stop the dashboard with Ctrl+C.
If Corepack is unavailable, install pnpm 11.25.0 using the official npm package.
The API intentionally binds only to the local computer. This is not a public
hosting configuration. Fonts use a Google Fonts stylesheet with system fallbacks;
all research evidence and core functionality are served locally.

For frontend development, keep the Python API on port 8501 and run `pnpm dev`
inside `web/`. Vite proxies evidence requests to the API. Rebuild `web/dist` after
edits to use them with the production Python server.

## Evidence map

| View | Purpose and rubric connection |
| --- | --- |
| Overview | Five-controller cost, average/total reward, peak, violations, paired savings intervals and temporal generalization |
| Control room | All 314 retained test dates; demand, action, SOC, tariff; representative/stress shortcuts; constrained rule-controller sandbox |
| Experiments | Three-factor OFAT study, all parameter values, mean/seed SD, 24 runs; checkpoint reward, smoothed training reward and epsilon curves |
| Policy atlas | Actual saved Q values, feasibility-masked greedy actions, seed/demand/peak slices and sparse-coverage diagnostics |
| Data & method | Real-demand profiles, cleaning, split dates/counts, environment contract, algorithms, accounting, downloads and provenance |
| Defense guide | Five grading categories, demo narrative, technical questions, contribution and required submission items |

All reported benchmark values come from `artifacts/benchmark`. Learned summary
metrics average all three seeds. Saved daily RL trajectories use the representative
seed selected on validation (Q 7; Double DQN 42); trace peak/SOC therefore need not
match a three-seed mean. The custom sandbox changes only an in-memory rule-based
simulation. It never edits evidence or relabels pretrained agents as retrained.

The Q atlas uses the midpoint of each feasible SOC bin and a representative demand
inside the selected training demand bin for action feasibility. All-zero Q rows
are marked; deterministic tie-breaking prefers idle. Nonzero action-value coverage
is not the same as visited-state coverage.

Paired savings intervals use the existing 2,000-repeat seven-retained-day block
bootstrap. The experiment curves display one sample SD over three seeds, a
separate statistic. Checkpoint validation uses 48 fixed days; final selection uses
359 validation days. The test set never selects models. Rule-based control beats
both RL methods on cost; Double DQN is the best learned method, not the overall
best controller. Lower cost does not imply lower peak demand.

## Implementation and checks

- `src/rl_energy/server.py` caches immutable evidence and dispatches strict-JSON
  API responses; downloads are allowlisted and static paths are bounded to `web/dist`.
- `web/src/main.jsx` contains the six view components and shared UI/chart elements.
- `web/src/format.js` calculates display-only savings, date alignment and seed bands.
- Python API/physics checks include invalid inputs, accounting agreement, data
  counts, policy masks, HTTP routes, cross-origin rejection and file boundaries.
- JavaScript checks cover negative savings and seed/episode aggregation.
- CI runs Python checks plus the locked frontend install, format check, unit tests
  and production build. Browser acceptance covers navigation, date/controller
  selection, custom simulation, experiment controls, policy tiles and mobile menu.

```sh
python -m pip install -e '.[dev,deep,demo]'
ruff check .
pytest -q
cd web
pnpm test
pnpm format:check
pnpm build
```

Coding, styling, tests and documentation in this feature were AI-assisted, as
recorded in `docs/AI_USAGE.md` under the assignment's disclosure requirement.
Muhammad Hisan Usman remains the sole student author. Automated tests do not claim
that the student has personally reviewed or understands every code path.
