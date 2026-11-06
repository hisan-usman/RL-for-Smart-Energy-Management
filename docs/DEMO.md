# Demonstration guide

Install the project as described in the README. Evidence, data and selected models
are included, so retraining is optional. Run `python -m pytest -q`, then launch
`streamlit run app.py` and open `http://localhost:8501`. Keep the presentation
and browser open before starting.

The 12 slides contain speaker notes with an approximately 11-minute-15-second
delivery plan. Rehearse to stay within the 10–12 minute requirement.

| Segment | Approximate time |
|---|---|
| Problem, measurements and chronological split | 0–2 minutes |
| Battery physics, reward and terminal settlement | 2–4 minutes |
| Methods and controlled parameters | 4–6 minutes |
| Held-out results, curves and trajectories | 6–9 minutes |
| Limits, live demo and contribution | 9–11.5 minutes |

## Live demo

1. Open **Benchmark evidence**. Explain why the tariff rule beats the learned
   policies on average bill. Acknowledge the peak tradeoff.
2. Choose September 7, 2010. Toggle rule and Double DQN. Identify charge/discharge,
   SOC bounds, demand versus grid import, and terminal settlement.
3. Switch to **Battery sandbox**. Change capacity from 8 to 12 kWh. Explain the
   tariff-rule result. This does not retrain or reuse RL under a different battery.
4. Close with reproducibility and the required contribution/assistance statement.

The installed dashboard works offline on committed data. If the browser is
unavailable, the PDF contains aggregate results, daily traces and a stress day.
