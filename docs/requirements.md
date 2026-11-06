# Final project scope

Project 3 from the supplied ELET 6303 final-project brief, due November 20, 2026.
One student, Muhammad Hisan Usman, PSID 2528379.

| Requirement | Implemented evidence |
|---|---|
| Real UCI household power measurements | Timestamped hourly data and provenance audit |
| Time, demand, simulated SOC state | Gymnasium battery environment |
| Charge, discharge, idle | Five discrete power commands |
| Battery constraints, efficiency and reward | Physics equations, tests and accounting ledger |
| Q-learning baseline | Tabular implementation and Bellman-update test |
| Rule-based comparison | Identical held-out days and physical model |
| At least three parameter factors | Learning rate, discount, exploration decay, one at a time |
| Quantitative and visual results | Cost, reward, peaks, constraint metrics, trajectories |
| Generalization to another time period | Train 2007–2008, validate 2009, test 2010 |
| Convergence and policy visualization | Validation curves and Q-policy heatmaps |
| Detailed comments and reproducibility | Source docstrings, tests, configurations and manifests |
| Contribution and assistance statement | Sole-author statement and AI_USAGE.md |
| Final report | Generated PDF with analysis and limitations |
| 10–12 minute presentation and demo | Slide deck, speaker notes and working dashboard |

Historical demand is real. The battery, time-of-use tariff, degradation proxy,
peak penalty and control interactions are simulated. Results support this
simulator only, not measured utility savings or hardware deployment.
