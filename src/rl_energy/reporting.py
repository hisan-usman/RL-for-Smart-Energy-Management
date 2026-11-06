"""Build a scientific report from the recorded benchmark, with explicit limitations."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from rl_energy.agents import QAgent


def build_report(root: Path):
    output = root / "artifacts/benchmark"
    m = json.loads((output / "manifest.json").read_text())
    provenance = json.loads((root / "data/processed/provenance.json").read_text())
    val = pd.read_csv(output / "validation_runs.csv")
    settings = m["settings"]
    s = m["summary"]
    selection = m["selection"]
    chosen = selection["q_variant"]
    periods = json.loads((output / "figure_periods.json").read_text())
    q = QAgent.load(output / "models" / f"{chosen}_{selection['representative_seeds'][chosen]}.npz")
    coverage = 100 * np.count_nonzero(q.q) / q.q.size
    baseline = s["No battery"]["bill"]
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle("BodyReport", fontName="Helvetica", fontSize=10, leading=14, spaceAfter=8)
    )
    styles.add(
        ParagraphStyle(
            "CaptionReport", fontName="Helvetica", fontSize=8.5, leading=11, spaceAfter=10
        )
    )
    styles.add(ParagraphStyle("CellReport", fontName="Helvetica", fontSize=8, leading=10))
    for name in ["Title", "Heading1", "Heading2"]:
        styles[name].textColor = colors.black
    story = []

    def p(text):
        story.append(Paragraph(text, styles["BodyReport"]))

    def h(text):
        story.append(Paragraph(text, styles["Heading1"]))

    def caption(text):
        story.append(Paragraph(text, styles["CaptionReport"]))

    def page():
        story.append(PageBreak())

    def fig(name, number, text, width=490):
        path = output / "figures" / f"{name}.png"
        iw, ih = ImageReader(str(path)).getSize()
        story.append(Image(str(path), width=width, height=width * ih / iw))
        caption(f"<b>Figure {number}.</b> {text}")

    def table(rows, widths, title):
        caption(title)
        cells = [[Paragraph(str(v), styles["CellReport"]) for v in row] for row in rows]
        t = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.white, colors.HexColor("#f8fafc")],
                    ),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9d9d9")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.extend([t, Spacer(1, 10)])

    story.append(Paragraph("Reinforcement Learning for Smart Energy Management", styles["Title"]))
    p(
        "<b>Muhammad Hisan Usman</b><br/>PSID 2528379<br/>ELET 6303 Applied Neural Networks<br/>University of Houston, Fall 2026"
    )
    h("1 Problem and main findings")
    p(
        "I investigated whether a learned battery controller can reduce a household electricity bill "
        "while respecting storage constraints. I used real historical demand and simulated the battery, "
        "tariff, and control interactions. I compared tabular Q-learning and Double DQN against a causal "
        "tariff rule, a no-battery baseline, and a perfect-foresight optimization bound."
    )
    p(
        f"Across {m['test_days']} held-out days, Double DQN reduced the simulated bill by "
        f"{100 * (1 - s['Double DQN']['bill'] / baseline):.1f}% and Q-learning by "
        f"{100 * (1 - s['Q-learning']['bill'] / baseline):.1f}% relative to no battery. The tariff rule reduced it by "
        f"{100 * (1 - s['Rule-based']['bill'] / baseline):.1f}% and outperformed both learned controllers on mean cost. "
        "All methods had zero observed physical violations. The learned controllers increased average "
        "daily operational peak versus no battery. I therefore interpret the result as a cost-saving "
        "simulation with an unresolved peak-management tradeoff, not a claim of superior RL control."
    )
    h("2 Real measurements and data preparation")
    p(
        f"The UCI dataset [1] contains {provenance['source_rows']:,} minute-level records from one household "
        "in Sceaux, France, collected from December 2006 to November 2010. I used Global_active_power, "
        "which is minute-averaged active power in kW. The timestamp and this demand variable are real. "
        "The data include no battery, control actions, rewards, or electricity prices."
    )
    p(
        f"I found {provenance['missing_or_invalid_power']:,} missing or invalid active-power values and "
        f"{provenance['invalid_timestamps']} invalid timestamps. Missing markers are treated as missing, "
        "and negative or nonfinite demand is rejected. I averaged valid minute powers within each hour, "
        "required at least 54 observations per hour, and retained only complete 24-hour days. "
        "An hourly mean remains kW and equals kWh over the one-hour step. No cross-gap interpolation "
        "or train/test imputation is performed. Partial-hour means can still bias demand if missing "
        "minutes are systematically different from observed minutes."
    )
    table(
        [["Partition", "Period", "Days", "Hours"]]
        + [
            [name.capitalize(), f"{a['start'][:10]} to {a['end'][:10]}", a["days"], a["hours"]]
            for name, a in provenance["splits"].items()
        ],
        [90, 230, 80, 90],
        "Table 1. Chronological partitions after hourly quality filtering. December 2006 is excluded.",
    )
    p(
        "The split uses calendar boundaries rather than random mixing. Demand quantiles and neural input "
        "scaling are fitted to training data only. Source wall-clock timestamps are retained because the "
        "file does not identify a timezone or daylight-saving convention. I do not infer elapsed UTC hours."
    )

    page()
    h("3 Temporal structure and simulated control task")
    fig(
        "data_overview",
        1,
        "Daily mean demand for the disjoint training, validation, and test periods. "
        "Gaps reflect excluded incomplete days, not synthetic demand.",
    )
    p(
        "A daily episode contains 24 decisions, starting at midnight with 50% SOC. Training samples "
        "days from the 2007–2008 training pool, while validation and testing use different years. The "
        "agent observes the current demand and clock, not future measured demand. Daily resets create "
        "a simplified finite-horizon problem rather than continuous multi-day dispatch."
    )
    table(
        [
            ["Quantity", "Value and interpretation"],
            ["Nominal capacity", "8 kWh, fully simulated"],
            ["SOC limits", "10% to 90%, usable range 6.4 kWh"],
            ["Initial SOC", "50%, or 4 kWh"],
            ["Power commands", "-2, -1, 0, +1, +2 kW, grid-side"],
            ["Efficiency", "0.95 per direction, 0.9025 round-trip"],
            ["Synthetic tariff", "EUR 0.12/kWh at 00–06, 0.42 at 17–21, 0.22 otherwise"],
            ["Degradation proxy", "EUR 0.01 per kWh of grid-side battery throughput"],
            ["Peak objective weight", "EUR 0.08 per kW of daily maximum import"],
            ["Constraint penalty", "EUR 0.25 per clipped request; physical safety always enforced"],
        ],
        [145, 345],
        "Table 2. Fixed simulated assumptions. Monetary values are illustrative, not observed utility charges.",
    )
    p(
        "Positive power charges from the grid and negative power supplies household demand. Export is "
        "forbidden. The safety layer projects a request onto the feasible interval determined by available "
        "battery energy, SOC limits, the power limit, and current demand. The action mask exposes legal "
        "full commands to all controllers. I distinguish clipped requests from actual physical violations. "
        "Zero physical violations demonstrate enforcement by this shared safety layer, not proof that "
        "the learned policy independently learned safe behavior."
    )

    page()
    h("4 Physics and reward accounting")
    p(
        "For grid-side power u and battery energy E, the one-hour transition is "
        "<b>E_next = E + 0.95 u</b> when u is nonnegative, and "
        "<b>E_next = E + u / 0.95</b> when u is negative. "
        "Grid import is <b>g = demand + u</b>, constrained to be nonnegative. "
        "This separates stored energy from the electrical energy bought or delivered and avoids "
        "counting efficiency losses twice."
    )
    p(
        "My reward is the negative sum of hourly electricity cost, throughput wear, an incremental "
        "daily peak term, and any clipped-request penalty. The peak term is "
        "<b>0.08 (new running peak - previous running peak)</b>, so its sum equals the daily maximum "
        "import multiplied by 0.08. Including the running peak in state is necessary because "
        "its future increment depends on the peak already reached."
    )
    p(
        "At the end of a day, I settle any difference from the initial 4 kWh. A deficit of d kWh "
        "requires d/0.95 kWh of replacement grid energy. A surplus of s kWh receives a credit "
        "for 0.95s kWh recoverable at the reference price of EUR 0.12/kWh. The ledger includes "
        "wear for this settlement movement. This prevents the controller from treating the initial "
        "battery energy as free and values retained energy consistently."
    )
    p(
        "Settlement is an accounting service, not a simulated 25th dispatch hour. The reported bill "
        "includes the settlement cost or credit; daily peak and the plotted SOC trajectory cover "
        "only the 24 physical control steps. A controller may therefore finish below 50% SOC and "
        "pay the replacement cost. This is a material modeling assumption. An operational deployment "
        "would need explicit boundary dispatch, actual tariffs, inter-day energy carryover, and "
        "billing-window demand charges."
    )
    table(
        [
            ["Metric", "Definition"],
            ["Daily bill", "Hourly grid-energy purchases plus terminal settlement"],
            ["Daily reward", "Negative bill, wear, weighted peak, and clipped-request penalties"],
            ["Operational peak", "Maximum hourly grid import during the 24 control steps"],
            ["Throughput", "Sum of absolute grid-side battery power over hourly control steps"],
            ["Physical violations", "SOC or export breaches after safety projection"],
            ["Clipped requests", "Requested power changed by the safety layer"],
            ["Total reward", "Mean per-seed cumulative reward across all 314 test days"],
        ],
        [125, 365],
        "Table 3. Metrics used consistently for every controller.",
    )
    p(
        "Reward is an objective proxy measured in EUR-like units because the peak weight is simulated. "
        "The reported bill excludes wear and the peak proxy. A cost-saving controller can increase "
        "peak demand if charging concentrates load at inexpensive hours. I retain both metrics "
        "instead of treating reward alone as proof of an operational improvement."
    )

    page()
    h("5 Algorithms and training protocol")
    p(
        "My state contains clock sine and cosine, current normalized demand, SOC, current normalized "
        "tariff, time remaining, and running import peak. Input demand and peak are divided by the "
        "99th percentile of training demand. The exogenous load process is partially observed because "
        "the controller does not know the household activities that determine future demand."
    )
    p(
        "For Q-learning, I discretized hour into 24 bins, demand into five training-quantile bins, "
        "SOC into nine bins, and running peak into five bins using training-demand quantiles. "
        f"The table has {q.q.size:,} state-action values. I initialized it to zero and used epsilon-greedy "
        "exploration over legal actions. Greedy ties prefer idle, followed by smaller power magnitudes."
    )
    p(
        "<b>Q-learning update</b><br/>Q(s,a) = Q(s,a) + alpha [r + gamma max Q(s_next,a_next) - Q(s,a)]. "
        "The maximum includes only legal next actions. For the true end of a daily episode, the "
        "bootstrap term is zero. Negative costs and zero initial values create optimistic unseen "
        "actions, which makes coverage and exploration important."
    )
    p(
        "My neural extension uses a 7–64–64–5 ReLU network and Double DQN [2]. The online network "
        "selects the legal next action and the target network evaluates it. I used Adam at 0.0003, "
        "Huber loss, batch size 64, replay capacity 50,000, 512 warmup steps, one update every four "
        "environment steps, target synchronization every 500 steps, and gradient norm clipping at 10. "
        "The network has 4,997 trainable parameters. These are established methods, not a claim "
        "of a new or globally state-of-the-art RL algorithm."
    )
    p(
        f"Each run used {settings['episodes']:,} daily episodes, or {24 * settings['episodes']:,} environment "
        f"steps, with independent seeds {', '.join(map(str, settings['seeds']))}. For fair Q parameter "
        "comparisons, the day schedule is determined by a separate seeded generator and remains "
        "unchanged when exploration settings change. CPU execution and deterministic Torch operations "
        "favor reproducibility. Python, package versions, checksums, and the source revision are recorded."
    )
    p(
        f"Every {settings['check_every']} episodes, I evaluated the greedy policy on 48 fixed days "
        "spread through 2009. The checkpoint maximizing mean reward on those days was saved. "
        "I then compared full-2009 mean reward across all three seeds to select the Q configuration. "
        "Representative trajectory seeds are the median-validation seeds, selected before test evaluation. "
        "No seed is discarded from aggregate metrics. DQN has one fixed configuration, so this study "
        "does not claim a comprehensive or equally sized neural hyperparameter search."
    )

    page()
    h("6 Controlled parameter study")
    p(
        "I varied three meaningful Q-learning factors one at a time. The baseline uses alpha 0.15, "
        "gamma 0.97, and epsilon decay 0.995. Each sweep changes one of these while retaining the "
        "same battery, state bins, training budget, day schedule, and seed set. Epsilon starts at 1 "
        "and follows max(0.05, decay raised to episode). This gives seven unique configurations."
    )
    rows = [["Configuration", "Alpha", "Gamma", "Decay", "Validation reward", "Seed SD"]]
    for variant in settings["q_variants"]:
        group = val.loc[val.variant == variant]
        row = group.iloc[0]
        rows.append(
            [
                variant,
                f"{row.alpha:g}",
                f"{row.gamma:g}",
                f"{row.epsilon_decay:g}",
                f"{group.reward.mean():.4f}",
                f"{group.reward.std():.4f}",
            ]
        )
    table(
        rows,
        [108, 49, 49, 60, 120, 104],
        "Table 4. Full-year validation daily reward, mean and sample SD over three training seeds. Higher is better.",
    )
    fig(
        "parameter_study",
        2,
        "One-factor comparisons on validation reward. Error bars show sample SD "
        "across the three training seeds, not confidence intervals or standard errors.",
    )
    p(
        "Changing alpha affects how strongly a new target overwrites an earlier value. The high-alpha "
        "configuration improved mean validation reward relative to the baseline, whereas the low-alpha "
        "configuration changed values slowly and remained close to idle behavior. A constant learning "
        "rate, coarse state representation, and sparse coverage prevent a claim of asymptotic convergence."
    )
    p(
        "Gamma 0.995 did not improve validation reward here. A longer horizon propagates delayed "
        "benefits and terminal liabilities but also propagates inaccurate estimates when coverage is "
        "limited. Gamma 0.9 places more weight on near-term cost. Because the evaluation objective is "
        "undiscounted daily cost, any gamma below 1 also changes the training preference over timing."
    )
    p(
        "Slower exploration decay 0.999 achieved the best mean validation reward. It still explores "
        "with probability about 0.223 at episode 1,500, compared with the 0.05 floor reached around "
        "episode 598 for decay 0.995 and episode 299 for decay 0.99. The fast-decay runs retained "
        "their epoch-zero idle checkpoints, showing that training did not improve their validation "
        "objective. I therefore selected decay_0999 for the held-out Q-learning comparison."
    )

    page()
    h("7 Learning behavior and coverage")
    fig(
        "learning_curves",
        3,
        "Mean and one-seed-SD bands for the selected Q configuration and Double DQN. "
        "Left shows exploratory training returns averaged over 75 episodes; right shows greedy "
        "validation returns on the same 48 days at every checkpoint.",
    )
    p(
        "Training returns are not directly comparable with greedy evaluation because exploratory "
        "actions intentionally try suboptimal decisions. The changing daily demand also adds variability. "
        "I interpret the validation curve alongside training rather than assuming that a noisy training "
        "return means the agent is diverging."
    )
    p(
        f"The selected Q representative updates only {coverage:.1f}% of its {q.q.size:,} table entries "
        "to nonzero values. This is a lower-level coverage indicator, not a count of physically "
        "reachable states. Many discretized combinations may be unreachable. Nevertheless, table "
        "sparsity and the cost of repeatedly exploring hour, demand, SOC, and peak combinations "
        "help explain its limited improvement. A finer discretization would increase resolution "
        "while making coverage harder at the same episode budget."
    )
    qrows = val.loc[val.variant == chosen].sort_values("seed")
    drows = val.loc[val.variant == "ddqn"].sort_values("seed")
    p(
        "The saved Q checkpoints occur at episodes "
        + ", ".join(str(int(x)) for x in qrows.best_episode)
        + ", while Double DQN retains episodes "
        + ", ".join(str(int(x)) for x in drows.best_episode)
        + ". These differ across seeds. Early Q checkpoints and later deterioration indicate that more "
        "updates did not reliably improve held-out control under this setup. The curves do not "
        "justify declaring Q-learning converged to an optimal policy."
    )
    p(
        "Double DQN shares representations across nearby continuous states, avoiding an independent "
        "estimate for every table cell. Replay reuses transitions and the target network slows target "
        "changes. Its validation reward improves substantially relative to the table method, though "
        "it varies across seeds and remains inferior to the tariff heuristic on held-out mean cost. "
        "The study tests this implementation, not whether neural RL is universally better."
    )
    p(
        f"Mean recorded training-loop times were {qrows.seconds.mean():.2f} seconds for selected Q-learning "
        f"and {drows.seconds.mean():.2f} seconds for Double DQN on the execution host. These include periodic "
        "checkpoint validation, exclude the final full-year scoring and figures, and depend on hardware "
        "and libraries. Equal environment steps do not imply equal compute or equal data reuse."
    )

    page()
    h("8 Held-out controller comparison")
    rows = [["Controller", "Bill EUR/day", "Reward/day", "Peak kW", "Total reward", "Violations"]]
    order = ["No battery", "Rule-based", "Q-learning", "Double DQN", "Oracle bound"]
    for name in order:
        row = s[name]
        rows.append(
            [
                name,
                f"{row['bill']:.3f}",
                f"{row['reward']:.3f}",
                f"{row['peak_kw']:.3f}",
                f"{row['total_reward']:.1f}",
                int(row["physical_violations"]),
            ]
        )
    table(
        rows,
        [100, 80, 80, 65, 95, 70],
        f"Table 5. Held-out 2010 results across {m['test_days']} unique days. Learned methods average three seeds; totals average per-seed sums.",
    )
    fig(
        "controller_comparison",
        4,
        "Mean daily bill including terminal settlement and mean operational "
        "peak. The oracle has perfect future information and continuous control, unlike the causal agents.",
    )
    p(
        f"Double DQN saves EUR {baseline - s['Double DQN']['bill']:.3f} per day relative to no battery, "
        f"but costs EUR {s['Double DQN']['bill'] - s['Rule-based']['bill']:.3f} more per day than the rule. "
        "The tariff rule encodes the known daily price structure directly and has no exploration "
        "burden. The additional state and representation learning are not sufficient to overcome "
        "that advantage within this finite training budget."
    )
    p(
        "The oracle solves a daily linear program with all future demand and continuous charge/discharge "
        "powers. It minimizes the same bill-plus-wear-plus-peak objective with identical efficiency and "
        "terminal accounting. Its reward is an upper bound, or equivalently an objective-cost lower bound, "
        "for the discrete causal policies. The reported oracle bill is the bill at that objective optimum, "
        "not an independently proven lower bound on bill alone. It is not a deployable controller."
    )
    p(
        "Q-learning and the rule controller have higher average operational peak than no battery; "
        "Double DQN partly reduces that increase but does not eliminate it. A reward weight of 0.08 "
        "does not establish sufficient incentive for peak suppression. Since reward weights were fixed, "
        "this is an observed tradeoff, not a controlled causal study of alternative penalty strengths."
    )

    page()
    h("9 Representative daily operation")
    fig(
        "representative_day",
        5,
        f"Demand, grid import, action, and SOC on {periods['representative']}, "
        "selected by median no-battery daily bill. Learned-policy traces use the preselected median-validation seeds.",
        width=480,
    )
    p(
        "The power chart separates real household demand from simulated controlled import. Positive "
        "battery power adds grid demand while storing energy, and negative power displaces purchases. "
        "The SOC plot includes the initial state and all 24 transitions. Dotted lines mark the 10% "
        "and 90% limits; no controller crosses them."
    )
    p(
        "The rule controller exploits the cheap early hours and expensive evening window. The learned "
        "policies can choose different power levels as current demand, SOC, and the running peak change. "
        "A visually appealing day is not evidence of overall superiority. Aggregate cost and reward "
        "use every retained test day, including days where a learned method performs poorly."
    )

    page()
    h("10 Stress period and learned policy")
    fig(
        "stress_day",
        6,
        f"Operation on {periods['stress']}, the highest no-battery peak day. This selection "
        "depends on baseline demand, not on which controller looks best.",
        width=400,
    )
    fig(
        "policy_heatmap",
        7,
        "A slice through the representative Q policy at median training demand and "
        "2 kW running peak. Colors show masked legal power commands; this fixed-state slice is not the full policy.",
        width=470,
    )
    p(
        "Battery constraints limit how much an unusually high load can be shifted. A discrete command "
        "may also leave feasible fractional power unused. The policy slice illustrates time and SOC "
        "dependence, while its idle regions are consistent with conservative tie-breaking and incomplete "
        "table coverage. Other demand or peak states can produce different decisions."
    )

    page()
    h("11 Generalization and uncertainty")
    fig(
        "generalization",
        8,
        "Savings relative to no battery through the held-out period. Values average "
        "all learned-model seeds within each day, then use a 14-retained-day moving mean.",
    )
    rows = [
        ["Controller", "Daily saving EUR", "95% block-bootstrap interval", "Seed SD of mean bill"]
    ]
    for name in order[1:]:
        interval = m["paired_bill_savings_intervals"][name]
        rows.append(
            [
                name,
                f"{interval['mean']:.3f}",
                f"[{interval['low']:.3f}, {interval['high']:.3f}]",
                f"{s[name]['seed_mean_bill_std']:.3f}",
            ]
        )
    table(
        rows,
        [105, 105, 180, 100],
        "Table 6. Paired savings versus no battery. Intervals use 2,000 resamples of seven retained days per block.",
    )
    p(
        "The held-out period is later in time than training and validation, providing a temporal "
        "generalization test without shuffling adjacent minutes across splits. Savings vary through "
        "the year because demand shape changes. The later period comes from the same household, "
        "so success here does not establish transfer to a different home, climate, or tariff."
    )
    p(
        "I paired methods on the same test dates and averaged the three learned seeds within each day "
        "before block resampling. Blocks preserve some weekly dependence, but missing excluded days "
        "mean seven retained days need not be seven consecutive calendar days. Intervals quantify "
        "sampling variability over these days, not model uncertainty across all possible training "
        "seeds or households. With only three seeds, the reported seed SD is a limited estimate."
    )
    p(
        "The study does not use solar generation, real dynamic prices, battery aging measurements, "
        "forecasting, hardware latency, or physical deployment. The synthetic price spread favors a "
        "known tariff heuristic. Hourly resampling hides short peaks, so this peak metric is not "
        "equivalent to a utility 15-minute maximum-demand charge."
    )

    page()
    h("12 Conclusions and reproducibility")
    p(
        "I found that exploration persistence mattered more than small changes in the Q baseline "
        "learning rate or discount factor in this budget. Fast exploration decay retained an idle "
        "policy, while slower decay found modest savings. The Double DQN extension learned a "
        "more useful policy than the sparse table representation, but the simple tariff rule "
        "remained stronger on held-out cost. Complexity alone did not create a better controller."
    )
    p(
        "My selected RL method is Double DQN, chosen using validation performance. For this fixed "
        "simulator, the rule-based controller is the strongest tested deployable comparison by "
        "held-out mean reward and bill. I would keep it as a default benchmark before pursuing "
        "longer-horizon RL, stronger peak penalties, forecast-aware controllers, or multi-household "
        "transfer. Those are future experiments, not completed claims."
    )
    p(
        "The implementation includes an installable package, CLI, seed/configuration records, source "
        "and data checksums, saved models, a test suite, CI configuration, an interactive dashboard, "
        "and reproducible figure/report generation. Automated checks cover battery energy balance, "
        "efficiency, API conformance, data separation, Bellman targets, deterministic small runs, "
        "saved-model loading, daily ledger consistency, and the oracle bound on every test day."
    )
    p(
        'From the repository root, install <b>python -m pip install -e ".[all]"</b>. The compact '
        "processed UCI data are included. Run <b>rl-energy benchmark</b> for the complete experiment, "
        "<b>rl-energy report</b> for this PDF, and <b>python -m pytest -q</b> for verification. "
        "Launch the dashboard with <b>streamlit run app.py</b>. The original archive can be "
        "downloaded and cleaned with <b>rl-energy prepare</b>. Package bounds and a recorded "
        "environment lock are provided. Runtime and small floating-point differences may vary."
    )
    h("Contribution and assistance statement")
    p(
        "I am the sole project author and team member, Muhammad Hisan Usman. My project scope covers "
        "the data pipeline, simulated battery model, learning agents, experiment design, evaluation, "
        "dashboard, and presentation. AI tools assisted initial implementation, tests, debugging, "
        "documentation, visualizations, and report/presentation drafting. These assisted portions "
        "are identified in docs/AI_USAGE.md, as required by the assignment. Automated verification "
        "is distinguished from personal understanding; this report does not claim unrecorded "
        "independent student modifications or hardware experiments."
    )
    h("References")
    p(
        "[1] Hebrail, G., and Berard, A. (2006). Individual Household Electric Power Consumption. "
        "UCI Machine Learning Repository. DOI 10.24432/C58K54. CC BY 4.0. "
        '<link href="https://doi.org/10.24432/C58K54" color="#2563eb">Dataset and source details</link>.'
    )
    p(
        "[2] Van Hasselt, H., Guez, A., and Silver, D. (2016). Deep Reinforcement Learning with "
        'Double Q-learning. AAAI. <link href="https://arxiv.org/abs/1509.06461" color="#2563eb">arXiv 1509.06461</link>.'
    )
    p(
        "[3] Farama Foundation. Gymnasium environment API. "
        '<link href="https://gymnasium.farama.org/api/env/" color="#2563eb">API documentation</link>. '
        "[4] PyTorch. Reinforcement Learning DQN Tutorial. "
        '<link href="https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html" color="#2563eb">Tutorial</link>.'
    )
    p(
        f"Recorded benchmark source revision {m['source_revision'][:12]}. Data and environment fingerprints "
        "are in artifacts/benchmark/manifest.json. The benchmark began from a clean source checkout."
    )
    destination = root / "reports/final_report.pdf"
    destination.parent.mkdir(exist_ok=True)

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(52, 28, "Muhammad Hisan Usman  |  ELET 6303  |  Smart Energy Management")
        canvas.drawRightString(560, 28, str(doc.page))

    SimpleDocTemplate(
        str(destination),
        pagesize=(612, 792),
        leftMargin=52,
        rightMargin=52,
        topMargin=40,
        bottomMargin=45,
        title="Reinforcement Learning for Smart Energy Management",
        author="Muhammad Hisan Usman",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    return destination
