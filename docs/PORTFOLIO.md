# Portfolio description

Smart Energy Lab is a reproducible control benchmark with a working interactive
demo. It combines real electricity measurements, tested simulation physics,
tabular and deep reinforcement learning, and an honest comparison with a strong
engineering heuristic.

## Evidence-based resume wording

- Built a Python/Gymnasium battery-control benchmark from 2.07 million real UCI
  household electricity records, using chronological splits and explicit storage
  efficiency, safety constraints, and terminal energy accounting.
- Compared Q-learning and Double DQN in 24 seeded training runs with three
  controlled parameter factors; evaluated 314 held-out days and quantified
  uncertainty using paired weekly block-bootstrap intervals.
- Delivered a tested CLI, saved policies, CI configuration and interactive
  Streamlit dashboard; measured 12.7% simulated bill savings with Double DQN
  while identifying a simpler tariff rule as the stronger cost baseline at 14.9%.

Use only claims you can explain and defend. Savings refer to a simulated battery
and tariff applied to historical demand, not measured hardware savings. The
repository is currently private; making it public is a separate owner decision.

## Interview discussion

Explain why the simple rule wins, why the oracle is not a deployable competitor,
why the state includes a running peak, and how terminal settlement prevents free
initial energy. Discuss the table's sparse coverage and Double DQN's representation
sharing. Show the difference between cost reduction and increased demand peaks.

The next research step could change one factor such as peak weight or episode
length and evaluate on a new untouched period or household. Do not retune against
the existing published test results and then describe that same period as an
untouched test. The recorded experiment remains a fixed reference.

Assistance and personal contribution must be described accurately, consistent
with `AI_USAGE.md` and the course requirements.
