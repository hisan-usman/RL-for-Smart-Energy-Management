# Presentation recording script

Muhammad Hisan Usman · PSID 2528379

ELET 6303 · Reinforcement Learning for Smart Energy Management

## What the assignment requires

The supplied final-project brief requires a **10–12 minute presentation/demonstration**.
It does not explicitly require a recorded video or specify a video format. Check
the course submission page or instructor announcement for any separate recording
instructions. This script supports either a recording or a live presentation.

The script follows the 12 slides in `reports/presentation.pptx` from the
report/presentation branch. That deck is separate from this script's PR.
The spoken text uses your point of view. Bracketed instructions are actions for
you to perform, not words to read aloud. Time ranges are rehearsal targets,
not measured delivery times. The narration contains about 1,400 words. At roughly
130–145 words per minute with 30–45 seconds of dashboard actions, allow about
10.5–11.5 minutes. Rehearse once to check your own pace.

**Before recording:** open the slide deck and start the React dashboard with
`rl-energy dashboard` after building the frontend as described in the README.
Open `http://127.0.0.1:8501`, choose **Control room**, select **2010-09-07**, and
choose **Double DQN**. Keep **Battery sandbox** unchecked initially.

**Deck compatibility note:** the existing final slide lists the older
`streamlit run app.py` command. The spoken demo below uses the React dashboard.
If displaying setup commands during the recording, use `rl-energy dashboard`
for that React interface. Both interfaces remain in the repository.

**Pronunciation:** SOC is “S O C” or “state of charge.” DQN is “D Q N.”
UCI is “U C I.” Read α as “alpha,” γ as “gamma,” and ε as “epsilon.”
Read € as “euros.” A negative reward closer to zero is better here.

## Slide 1 — Reinforcement Learning for Smart Energy Management

> [Target 0:00–0:30. Show the title slide.]

Hello, my name is Muhammad Hisan Usman, and my PSID is 2528379. My project is Reinforcement Learning for Smart Energy Management.

The project investigates whether a learning agent can lower a household's electricity cost by controlling a battery. The electricity demand comes from real measurements. The battery and prices are simulated.

The main finding is that Double DQN improves on Q-learning, although a simple tariff-based rule still achieves a lower average bill.

## Slide 2 — The control question

> [Target 0:30–1:15. Point to the learning methods and comparison methods.]

The control problem is deciding when to buy electricity for storage and when to use that stored energy.

Charging during cheap hours can reduce purchases during expensive hours. However, storage has losses, limited capacity, and power constraints. Charging can also create a new peak in grid demand.

My project compares Q-learning and Double DQN with a no-battery baseline and a rule-based controller. It also includes an optimization reference with perfect knowledge of the day's demand.

That reference shows the potential of the simulated system. The learning agents receive only current observations, so they must act without knowing future household demand.

## Slide 3 — Real data and chronological separation

> [Target 1:15–2:10. Point to the data partitions in the figure.]

The dataset is the UCI Individual Household Electric Power Consumption dataset. It contains just over two million minute-level records from one household.

The preprocessing identifies missing or invalid power measurements and calculates hourly averages. An hour needs at least fifty-four valid minutes, and a day needs all twenty-four valid hours. The pipeline does not fill missing values through interpolation.

The split follows time. Training uses 2007 and 2008, with seven hundred twenty-three complete days. Validation uses 2009, with three hundred fifty-nine days. Final testing uses three hundred fourteen retained days in 2010.

Scaling and state-bin boundaries use training data only. This separation evaluates whether the learned policies transfer to a later period within the same household.

## Slide 4 — Battery physics and fair accounting

> [Target 2:10–3:05. Point to capacity, efficiency, and the settlement statement.]

The simulated battery has eight kilowatt-hours of capacity and a two-kilowatt power limit. It starts each day at fifty percent charge and operates between ten and ninety percent.

Charging and discharging each have ninety-five percent efficiency. That means buying one kilowatt-hour for storage adds less than one kilowatt-hour to the battery. Delivering energy to the house also consumes more stored energy than the amount delivered.

A shared safety layer prevents infeasible actions and electricity export.

At the end of the day, an accounting settlement values any deficit or surplus relative to the initial stored energy. This prevents an agent from receiving free energy by simply emptying its starting battery. The settlement affects the bill, but it does not create another operational hour.

## Slide 5 — State, action and reward

> [Target 3:05–4:00. Point to the five actions, then the reward equation.]

At each hour, the agent observes the time, current household demand, battery state of charge, and tariff. The neural agent also receives time remaining and the running peak. The tabular representation uses hour, demand, charge, and peak bins.

The five actions are discharge at two or one kilowatts, idle, or charge at one or two kilowatts. Positive power charges the battery. The controller filters out actions that would break the operating limits.

The reward is the negative sum of electricity cost, battery wear, a peak penalty, and any invalid-request penalty, with settlement at the final step.

Maximizing reward therefore means reducing the combined objective. A negative reward closer to zero is better. Electricity cost and peak demand can still move in different directions.

## Slide 6 — Q-learning and Double DQN

> [Target 4:00–4:55. Point first to the table-based method, then the neural network.]

Q-learning stores estimates of the long-term value of each action in a table. After an action, it updates the corresponding entry using the reward and the best feasible next action. The table contains twenty-seven thousand action values.

Double DQN estimates those values with a neural network. It has seven inputs, two hidden layers with sixty-four neurons each, and five outputs corresponding to the actions.

It stores experiences in a replay buffer and learns from batches. An online network selects the next action, while a separate target network evaluates it. This helps control overestimation and stabilize learning.

Both methods explore feasible actions during training, then increasingly favor learned decisions. Each run has fifteen hundred daily episodes, or thirty-six thousand environment interactions.

## Slide 7 — Controlled parameter study

> [Target 4:55–5:50. Point to each of the three parameter comparisons.]

The study varies three meaningful Q-learning parameters while keeping the others fixed.

Alpha controls how strongly a new experience changes a table entry. The tested values are point zero five, point one five, and point four.

Gamma controls how much the agent values future reward. Its tested values are point nine, point nine seven, and point nine nine five.

Epsilon controls exploration. The study varies its decay schedule, using point nine nine, point nine nine five, and point nine nine nine.

Sharing the baseline produces seven unique Q-learning configurations. Each uses three random seeds. Three additional Double DQN runs bring the total to twenty-four.

The slower exploration decay gives the strongest Q-learning configuration on full-year validation reward.

## Slide 8 — Validation learning behavior

> [Target 5:50–6:35. Point to the validation curves.]

These curves show greedy evaluation on forty-eight fixed validation days, checked every one hundred fifty training episodes. They show performance without random exploration actions.

Training longer does not guarantee improvement. The selected Q-learning checkpoints occur early, and later updates reduce validation reward. Sparse table coverage is one possible explanation, rather than a proven cause.

Double DQN learns a stronger validation policy in this study. Its continuous input representation can share information between similar observations.

The best checkpoints then undergo evaluation on all three hundred fifty-nine validation days for configuration selection. The 2010 test data do not choose the models.

## Slide 9 — Held-out cost and peak demand

> [Target 6:35–7:35. Point to cost first, then peak demand.]

On the held-out test period, the no-battery baseline costs about six euros and sixty-four cents per day.

The rule-based controller reduces that to about five euros and sixty-five cents. Q-learning achieves about six euros and forty-seven cents, while Double DQN achieves about five euros and eighty cents.

That corresponds to savings of fourteen point nine percent for the rule, two point five percent for Q-learning, and twelve point seven percent for Double DQN.

These learned results average all three seeds. The rule remains stronger on both average bill and reward.

The peak-demand chart shows a tradeoff. Double DQN reduces cost, but its average peak is higher than the no-battery baseline. All evaluated methods have zero physical violations because the shared safety layer enforces the limits.

## Slide 10 — A measured day under different policies

> [Target 7:35–8:20. Point to grid import and the battery trajectory.]

This example uses September seventh, 2010. The selection rule chooses the median no-battery bill, rather than a day that makes the learned controller look especially successful.

The demand trace shows what the household actually consumed. The other curves show grid import after simulated battery control.

The battery-action plot identifies charging and discharging, while the state-of-charge plot shows the resulting stored energy.

The learned traces use representative seeds selected on validation. They are individual policy replays, while the aggregate results average three seeds.

The final charge can differ from the starting charge because the daily cost includes the terminal settlement.

## Slide 11 — Interpretation and limits

> [Target 8:20–9:05. Pause briefly on the rule-based comparison.]

The main conclusion is that the choice of baseline matters. A rule designed around this simple tariff is a strong competitor. Double DQN improves over tabular Q-learning, but the experiment does not establish that learning is always the best controller.

The study uses one household, simulated prices, simplified wear, and daily battery resets. Hourly averages also hide shorter demand peaks.

Zero violations show that the safety mechanism works. They do not demonstrate that an unconstrained agent independently learned safe behavior.

Useful next experiments would include more households, realistic tariffs, stronger peak penalties, and continuous operation across days. Those remain future work rather than measured improvements in this project.

## Slide 12 — Demonstration and contribution

> [Target 9:05–11:15. Switch to the React dashboard. Leave approximately 30–45 seconds across this section for clicking, scrolling, and short pauses.]

I will now show how the recorded results connect to the simulated battery operation.

> [In Control room, confirm the date is 2010-09-07 and the controller is Double DQN. Scroll to the demand and SOC charts.]

This control-room view replays a held-out day. The gray line shows real household demand, the blue line shows grid import, and the green line shows the battery action. Below it, the state-of-charge graph shows how stored energy changes through the day.

> [Change Controller to Rule-based. Allow the charts to update.]

Switching to the rule-based controller changes the action sequence and the resulting grid imports. This lets me compare the methods on exactly the same measured demand.

> [Check Battery sandbox. Change Capacity from 8 to 12 kWh, then click Run simulation. Scroll to the updated charts.]

The sandbox lets me change the battery capacity and run a new scenario. This scenario uses the rule-based controller. It does not retrain the neural network or change the fixed eight-kilowatt-hour learned-policy benchmark.

The cost includes the final energy settlement, and the simulator continues to enforce the battery constraints.

> [Return to slide 12 for the closing statement.]

This is my individual project. I used AI assistance for implementation, debugging, tests, and document drafting, as disclosed in the repository. The source, experimental settings, and saved evidence make the results available for inspection and reproduction.

My conclusion is that Double DQN learns useful energy shifting, while the tariff rule remains the strongest causal controller in this study. The project shows both the value of learning and the importance of testing it against a strong baseline.

Thank you.

## Recording checklist

- Read the script aloud once before recording and check your actual duration.
  The target is 10–12 minutes, including clicks and pauses. If needed, adjust your
  pace or shorten the architectural details on slide 6 rather than skipping the
  required parameter study, results, limitations, or demonstration.
- Use your screen recorder to capture the slides and dashboard with microphone
  audio. A webcam is optional unless your instructor specifies otherwise.
- Record a short audio sample first, then listen to it. Keep system notifications
  hidden and the script in a separate window or device outside the recorded area.
- Confirm the dashboard is running and rehearse the exact date, controller, and
  capacity controls. Do not start a new benchmark training run during the demo.
- Avoid quoting a new sandbox saving before reading the actual displayed result.
  Changing capacity does not guarantee a lower bill under a fixed rule.
- Check the submission instructions for required format, resolution, upload
  destination, and whether the video must replace or accompany the live demo.
  The attached project brief does not specify these details.
- Example recording name, if a recording is requested:
  `Muhammad_Hisan_Usman_RL_Energy_Demo.mp4`.

## Source and scope

Assignment wording checked against
`ELET_6303_Final_Projects_Fall_2026_COMPLETE (1).docx`, Project 3 deliverables.
Slide sequence checked against the 12-slide `reports/presentation.pptx` stored in
`feature/06-report-and-presentation`. Numerical claims use
`artifacts/benchmark/manifest.json`, the training histories and saved trajectories.
The demo cues use the current React dashboard. This is a preparation script kept
in the repository, with no page or navigation link added to the public dashboard.
