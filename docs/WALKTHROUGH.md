# Code walkthrough

## Read the system in this order

1. `data.py` parses the public file, audits invalid measurements, averages kW
   observations to hourly kW, rejects incomplete days, and writes date partitions.
2. `environment.py` defines physics and the economic ledger. Power is grid-side
   kW over one hour. Charging adds `0.95 * power` kWh; discharge removes
   `abs(power) / 0.95` kWh. Grid import is demand plus signed battery power.
3. `baselines.py` provides idle and tariff-rule actions and the noncausal LP bound.
4. `agents.py` turns causal state into tabular bins and applies the Q update.
5. `deep.py` builds the neural Q function and replay update. `double_target`
   separates online action selection from target evaluation.
6. `training.py` samples training days, applies exploration, records returns,
   and saves a validation-selected checkpoint.
7. `benchmark.py` varies one factor at a time, aggregates validation seeds,
   writes `selection.json`, and only then loads test data.
8. `evaluation.py` rolls every policy through the same physical/economic model.
   `plots.py` and `reporting.py` generate the figures and PDF.
9. `app.py` explores committed evidence and separately simulates changed battery
   specifications with the rule controller.

## Follow one transition

Suppose demand is 3 kW, battery energy is 4 kWh, and the charge command is +2 kW.
The grid supplies 5 kW for one hour. Stored energy rises by 1.9 kWh to 5.9 kWh.
At tariff 0.12 EUR/kWh the electricity component costs 0.60 EUR, plus 0.02 EUR
wear and any incremental peak objective. A later -2 kW command supplies 2 kW
to the house, reduces grid import to 1 kW, and removes about 2.105 kWh from storage.
Efficiency losses prevent a free charge/discharge cycle.

If a command breaches energy or demand bounds, the environment clips it. In
normal policies, a legal-action mask prevents that request. A clipped request
is an attempted violation, while a physical violation would remain after
enforcement. Both are zero in the published held-out trajectories. These are
properties of the controller-plus-safety system, not unconstrained learned safety.

## Understand Q-learning

The update is `Q += alpha * (reward + gamma * max_next_legal_Q - Q)`.
At a daily terminal state, the bootstrap is zero. Alpha controls update strength,
gamma discounts future consequences, and epsilon controls random legal exploration.
Rewards are mostly negative, while unseen Q values start at zero. This creates
optimistic unseen actions. Sparse coverage and tie-breaking affect the policy.
The selected Q models retain episode 150 rather than the final training episode.
Show the greedy validation curve to explain why more updates were not always better.

## Understand Double DQN

The online network predicts five values from seven continuous features. A replay
batch contains observation, action, reward, next observation, legal next-action
mask and terminal flag. Online Q selects the next legal action. The target network
evaluates it. Huber loss compares that target with online Q for the action actually
taken. Backpropagation and Adam update the online network; gradient clipping
limits the norm. A hard copy updates the target periodically.

These are established methods. The project contribution is their tested application,
reproducible experiment and interpretation, rather than a new RL algorithm.

## Explain the comparison fairly

- Validation selects checkpoints, Q parameters and representative seeds.
- No test result changes the selected parameters.
- Every selected-model seed remains in aggregate metrics.
- All controllers see the same demand days and physical rules.
- Terminal settlement accounts for initial stored energy.
- The oracle has future demand and continuous actions and is a bound.
- Bill includes settlement but excludes wear and the peak proxy.
- The rule is cheaper than Double DQN; do not claim otherwise.

## Questions to prepare for

**Why chronological splits?** Adjacent observations are dependent. A later year
provides a temporal generalization test.

**Why running peak?** Incremental peak penalties depend on the maximum already
reached. Omitting it hides reward-relevant history.

**Why not call the peak a utility demand charge?** Hourly daily maxima differ
from shorter-interval and monthly utility billing.

**Why can the rule win?** It directly encodes the known price schedule and avoids
exploration and sparse-state estimation.

**Do saving intervals prove generality?** No. They describe retained days from
one household and three learned seeds under this simulator.

**What was assisted?** Code, tests, debugging and drafting are identified in
`AI_USAGE.md`. Tests verify specific properties and do not replace understanding.
