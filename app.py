"""Interactive evidence explorer. Launch with streamlit run app.py."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from rl_energy.baselines import idle_action, rule_action
from rl_energy.data import load_days
from rl_energy.environment import BatteryConfig
from rl_energy.evaluation import rollout

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "artifacts/benchmark"
st.set_page_config(page_title="Smart Energy Lab", page_icon="⚡", layout="wide")


@st.cache_data
def evidence():
    return (
        json.loads((OUTPUT / "manifest.json").read_text()),
        pd.read_csv(OUTPUT / "daily_metrics.csv"),
        pd.read_csv(OUTPUT / "trajectories.csv"),
    )


st.title("Smart Energy Lab")
st.caption("Muhammad Hisan Usman · Real household demand · Simulated battery control")
if not (OUTPUT / "manifest.json").exists():
    st.info("Run `rl-energy benchmark` from the repository root to generate evidence.")
    st.stop()
manifest, daily, traces = evidence()
mode = st.sidebar.radio(
    "Workspace", ["Benchmark evidence", "Battery sandbox", "Method and provenance"]
)
st.sidebar.caption(
    "UCI electricity measurements from one French household. Tariffs and the battery are simulated."
)
if mode == "Benchmark evidence":
    baseline = manifest["summary"]["No battery"]["bill"]
    cols = st.columns(3)
    for col, name in zip(cols, ["Double DQN", "Q-learning", "Rule-based"]):
        bill = manifest["summary"][name]["bill"]
        col.metric(
            f"{name} mean daily bill",
            f"€{bill:.2f}",
            f"{100 * (bill / baseline - 1):.1f}%",
            delta_color="inverse",
        )
    st.caption(
        "Bills include terminal energy settlement. Learned-model scores average all three training seeds over 314 test days."
    )
    st.subheader("Controller comparison")
    summary = daily.groupby("controller")[
        ["bill", "peak_kw", "reward", "physical_violations"]
    ].mean()
    summary.columns = [
        "Mean daily bill EUR",
        "Mean peak kW",
        "Mean reward",
        "Physical violations per day",
    ]
    st.dataframe(summary, use_container_width=True)
    st.info(
        "The tariff rule beats both learned controllers on average bill. Learned controllers also increase average peak versus no battery. All observed physical violations are zero because every controller uses the same safety layer."
    )
    st.subheader("A day of battery operation")
    dates = sorted(traces.date.unique())
    default = json.loads((OUTPUT / "figure_periods.json").read_text())["representative"]
    date = st.selectbox("Test date", dates, index=dates.index(default))
    names = st.multiselect(
        "Controllers",
        ["No battery", "Rule-based", "Q-learning", "Double DQN"],
        default=["No battery", "Rule-based", "Double DQN"],
    )
    if not names:
        st.info("Select a controller to display its trajectory.")
    else:
        part = traces.loc[(traces.date == date) & traces.controller.isin(names)]
        tabs = st.tabs(["Grid import", "Battery state of charge", "Charge and discharge"])
        for tab, key, label in zip(
            tabs,
            ["grid_kw", "soc", "battery_kw"],
            ["Grid import (kW)", "State of charge (fraction)", "Battery power (kW)"],
        ):
            with tab:
                st.line_chart(
                    part.pivot(index="hour", columns="controller", values=key),
                    x_label="Local hour",
                    y_label=label,
                )
        st.caption(
            "Positive battery power charges. Negative power supplies household demand. Curves use the median-validation seed of each learned configuration, selected before testing."
        )
        st.download_button(
            "Download this day as CSV",
            part.to_csv(index=False),
            file_name=f"energy_{date}.csv",
            mime="text/csv",
        )
    with st.expander("Uncertainty and learning curves"):
        st.json(manifest["paired_bill_savings_intervals"])
        st.image(str(OUTPUT / "figures/learning_curves.png"))
        st.caption(
            "Savings intervals resample seven retained test days as blocks. They do not capture uncertainty across other households or all possible training seeds."
        )
elif mode == "Battery sandbox":
    st.subheader("Battery sizing on a measured demand day")
    st.write(
        "Explore the same tariff rule with a different simulated battery. These scenario results are separate from the fixed benchmark."
    )
    days, dates = load_days(ROOT / "data/processed/test.csv")
    date = st.selectbox("Demand date", dates)
    capacity = st.slider("Capacity (kWh)", 2.0, 16.0, 8.0, 1.0)
    power = st.slider("Charge/discharge power (kW)", 0.5, 4.0, 2.0, 0.5)
    efficiency = st.slider("Efficiency per direction", 0.75, 1.0, 0.95, 0.01)
    config = BatteryConfig(capacity_kwh=capacity, power_kw=power, efficiency=efficiency)
    day = days[dates.index(date)]
    idle, _ = rollout(day, lambda e, o: idle_action(e), config)
    rule, trace = rollout(day, lambda e, o: rule_action(e), config)
    st.metric(
        "Tariff-rule bill including settlement",
        f"€{rule['bill']:.2f}",
        f"€{rule['bill'] - idle['bill']:.2f} vs no battery",
        delta_color="inverse",
    )
    frame = pd.DataFrame(trace).set_index("hour")
    st.line_chart(frame[["demand_kw", "grid_kw"]], x_label="Hour", y_label="Power (kW)")
    st.line_chart(frame[["soc"]], x_label="Hour", y_label="SOC (fraction)")
    st.caption(
        "This sandbox uses the causal rule controller. Pretrained RL weights are intentionally not reused under a different battery specification."
    )
else:
    st.subheader("A causal control experiment")
    st.markdown(
        "Training uses 2007–2008, validation uses 2009, and testing uses 2010. The agent sees current demand, clock, tariff, time remaining, battery SOC, and running peak. It cannot observe future demand. The oracle sees the future and is an optimization bound only."
    )
    st.markdown(
        "The battery has 8 kWh nominal capacity, 2 kW power limits, SOC bounds 10–90%, and 95% efficiency each way. A terminal accounting adjustment equalizes stored energy at a reference price so initial battery energy is not free."
    )
    st.json(
        {
            "battery": manifest["battery"],
            "selection": manifest["selection"],
            "source_revision": manifest["source_revision"],
            "data_sha256": manifest["data_sha256"],
        }
    )
    st.markdown(
        "[UCI dataset and license](https://doi.org/10.24432/C58K54) · "
        "[Source repository](https://github.com/hisan-usman/RL-for-Smart-Energy-Management)"
    )
    st.caption(
        "Project author and sole team member — Muhammad Hisan Usman. AI-assisted implementation and verification are disclosed in docs/AI_USAGE.md as required by the assignment."
    )
