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

PRs are stacked, initially targeting the preceding feature branch to keep each
review diff focused. **Merge PR 1 into main, then retarget PR 2 to main before
merging it.** Repeat this retargeting for subsequent PRs once their dependencies
have reached main. Simply merging into the old feature base does not integrate
that work into main. Keep branches until the stack is integrated.

The complete project is on `feature/06-report-and-presentation`. Fetch and switch
to that branch for a fresh checkout before approvals. No PR has been merged
automatically. Local test outcomes are separate from GitHub Actions status.
