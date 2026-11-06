# Review and merge guide

All commits identify Muhammad Hisan Usman as author and committer. No co-author
trailers or added collaborators are used. The empty repository was bootstrapped
with only a README on main.

| PR | Feature branch | Scope |
|---|---|---|
| 1 | feature/01-data-foundation | Scaffold, CI, UCI preparation and chronological data |
| 2 | feature/02-battery-environment | Physics, safety, baselines and optimization bound |
| 3 | feature/03-learning-agents | Q-learning, Double DQN and seeded training |
| 4 | feature/04-benchmark-evidence | Parameter study, results, models and figures |
| 5 | feature/05-interactive-demo | Dashboard and battery-sizing sandbox |
| 6 | feature/06-report-and-presentation | Report, presentation and documentation |

## Current integration status

The owner merged PRs 1–5. PR 1 targeted main, while PRs 2–5 originally targeted
their preceding feature branches. The approved changes were subsequently
integrated into main, preserving those merge histories. Main commit `31e7a1e`
contains exactly the application tree from the completed PR 5 feature branch.
All 19 tests available on that application revision pass locally.

**PR 6 remains open and now targets main directly.** Review and merge it normally
when ready. It contains the final report, presentation, expanded documentation,
CI coverage changes and an additional observation-causality test. Those changes
are intentionally separate from the already approved application features.

For the running application, use main. To inspect the complete project before
PR 6 approval, use `feature/06-report-and-presentation`. No further base retargeting
is needed. Local test outcomes are separate from GitHub Actions status.
