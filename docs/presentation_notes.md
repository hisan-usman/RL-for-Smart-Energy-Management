# Presentation delivery guide

## Slide 1

0:00–0:40. Introduce the question of whether a learned battery policy can reduce a simulated household bill. The demand is real, but storage and prices are simulated. State the main result early: Double DQN saves 12.7% versus no battery, but a tariff rule saves 14.9%. The project evaluates methods honestly rather than claiming RL always wins. Source: artifacts/benchmark/manifest.json.

## Slide 2

0:40–1:25. Describe shifting energy purchases from expensive evening hours to cheaper overnight hours, subject to losses and finite storage. Define cost and peak as different goals. Explain the five comparisons: idle, rule, Q-learning, Double DQN and a noncausal oracle. The oracle provides an objective bound, not a fair deployable competitor. Use of AI assistance is disclosed on the final slide and in docs/AI_USAGE.md.

## Slide 3

1:25–2:15. Cite Hebrail and Berard, UCI Individual Household Electric Power Consumption, DOI 10.24432/C58K54, CC BY 4.0. There are 2,075,259 minute-level records. Global active power is minute-averaged kW; an hourly mean remains kW and implies kWh over one hour. Missing markers and invalid values are excluded. At least 54 valid minutes are required per hour, and only complete days survive. No interpolation crosses partition boundaries. One household limits external generalization.

## Slide 4

2:15–3:10. Capacity is 8 kWh and command magnitude is at most 2 kW. SOC bounds are 10% and 90%, starting at 50%. Charge adds 0.95 times grid-side power to energy; discharge removes delivered power divided by 0.95. The same safety projection and legal-action mask apply to all controllers. Terminal settlement restores a deficit or credits a surplus at the reference tariff, including efficiency and wear. It is an accounting adjustment, not a hidden 25th dispatch step, and is excluded from the operational peak. Zero violations demonstrate safety enforcement, not unconstrained learned safety.

## Slide 5

3:10–4:00. State is clock sine/cosine, demand, SOC, tariff, time left and running peak. Future household activities are hidden, so demand evolution is partially observed. Actions are minus 2, minus 1, idle, plus 1 and plus 2 kW. Reward is the negative sum of purchases, battery throughput wear, incremental peak penalty, clipped-request penalty and terminal settlement. The peak increment telescopes to a daily maximum penalty. Tariffs are synthetic: 0.12 overnight, 0.42 during 17–21 and 0.22 otherwise. We do not vary reward weights, so observations about peak do not establish how another weight would perform.

## Slide 6

4:00–4:55. Tabular Q-learning uses 27,000 state-action values across clock, demand, SOC and peak bins. The Bellman target excludes illegal actions and has zero terminal bootstrap. Double DQN uses a 7–64–64–5 ReLU network with 4,997 trainable parameters. Online Q selects the next legal action; target Q evaluates it. Replay size is 50,000, batch size 64, warmup 512, an update every four steps, and target copy every 500. Adam learning rate is 0.0003. Huber loss and gradient clipping stabilize optimization. Source: van Hasselt et al., AAAI 2016, arxiv.org/abs/1509.06461; official PyTorch DQN tutorial.

## Slide 7

4:55–5:55. The baseline has alpha 0.15, gamma 0.97 and decay 0.995. Seven unique settings vary one factor at a time. Every configuration uses seeds 7, 19 and 42 with the same train-day schedules and 1,500 episodes. Slower exploration decay 0.999 wins on mean full-year validation reward; fast decay retains idle checkpoints. Larger gamma does not automatically help because inaccurate targets can propagate farther. The charts show seed-average validation rewards; variation across three seeds is not a guarantee of statistical ranking. Full seed SD is in the report.

## Slide 8

5:55–6:45. These are greedy evaluations on 48 fixed validation days, not exploratory training rewards. The model checkpoint is selected from this curve, then all 359 validation days rank Q configurations across seeds. The selected Q models all retain episode 150; later updates worsen held-out reward. Only about 6% of table entries are nonzero for the representative checkpoint, a sparse-coverage indicator rather than a count of reachable states. Double DQN generalizes between nearby continuous states and learns a stronger policy. The shaded seed variation in the report shows instability. This slide shows means only. No test data selected checkpoints.

## Slide 9

6:45–7:45. All metrics use the untouched 2010 test period, 314 retained days. Learned policies average all three seeds. Mean bills are 6.639 no battery, 5.649 rule, 6.472 Q and 5.795 Double DQN. Savings are 14.9%, 2.5% and 12.7%. The rule wins on mean bill and reward. Average operational peaks are 2.585, 2.873, 2.860 and 2.736 kW respectively, so cost improvement does not imply peak reduction. All methods have zero physical violations because the same safety layer applies. The oracle has future information and continuous power and is excluded from claims about deployable superiority.

## Slide 10

7:45–8:40. The shown date is September 7, 2010, selected by median no-battery bill, not by favorable learned-agent savings. Lines use the median-validation seed for each learned method. Identify overnight charging, expensive-period discharge and changes in SOC. Explain that the safety layer prevents export and SOC breaches. The final SOC may differ from initial SOC, and the daily bill includes settlement. The report also includes the maximum-demand stress day, November 20, 2010, selected independently of controller performance.

## Slide 11

8:40–9:35. The central engineering lesson is that a simple tariff heuristic remains a strong benchmark. Double DQN improves over Q-learning but does not establish universal superiority. Three seeds and paired weekly block-bootstrap intervals quantify some variability but not external-household uncertainty. Mention daily resets, synthetic price spread, simplified wear, hourly rather than 15-minute peaks, and one household. The oracle is noncausal. Future work could test explicit inter-day dispatch, stronger peak weights, demand forecasts or multiple households; no results for those are claimed.

## Slide 12

9:35–11:15. Switch to the local Streamlit dashboard. Spend about 40 seconds selecting the representative day and toggling rule versus Double DQN. Explain SOC and import. Spend 40 seconds in the battery sandbox changing capacity and identifying the bill change, while emphasizing that this uses the rule controller and is separate from the fixed learned-policy benchmark. Close with the reproducible commands and explain sole authorship versus assistance. Muhammad Hisan Usman is the sole project author. AI assisted code, debugging, tests and document drafting as recorded in docs/AI_USAGE.md. Automated tests are evidence, not a claim of personal mastery. The student should be ready to explain the update equations, physical units and evaluation controls.
