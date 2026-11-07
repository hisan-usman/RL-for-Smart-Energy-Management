import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Area,
  AreaChart,
  ComposedChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  ReferenceLine,
} from "recharts";
import {
  ArrowUpRight,
  ArrowRight,
  Activity,
  BatteryCharging,
  ChartNoAxesCombined,
  CircleCheck,
  Database,
  Download,
  FlaskConical,
  Layers,
  Leaf,
  Menu,
  SlidersHorizontal,
  X,
  Zap,
  BookOpen,
  RefreshCw,
} from "lucide-react";
import { money, num, savings, dailyChart, curveChart } from "./format.js";
import "./style.css";

const colors = {
  "Double DQN": "#4359ed",
  "Q-learning": "#9b81db",
  "Rule-based": "#20a58c",
  "No battery": "#a4aab7",
  "Oracle bound": "#e5a84c",
};
const pages = [
  ["Overview", Layers],
  ["Control room", Activity],
  ["Experiments", FlaskConical],
  ["Policy atlas", ChartNoAxesCombined],
  ["Data & method", Database],
  ["Defense guide", BookOpen],
];
async function request(path, options) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Unable to load evidence");
  return result;
}
function useData(path) {
  const [state, setState] = useState({ data: null, error: null });
  useEffect(() => {
    let active = true;
    setState({ data: null, error: null });
    request(path)
      .then((data) => active && setState({ data, error: null }))
      .catch(
        (error) => active && setState({ data: null, error: error.message }),
      );
    return () => {
      active = false;
    };
  }, [path]);
  return state;
}
const Status = ({ error }) => (
  <div
    className={`status ${error ? "error" : ""}`}
    role={error ? "alert" : "status"}
  >
    {error || "Loading measured evidence…"}
  </div>
);
function Panel({ title, eyebrow, aside, children, className = "" }) {
  return (
    <section className={`panel ${className}`}>
      <div className="panel-head">
        <div>
          {eyebrow && <div className="eyebrow">{eyebrow}</div>}
          <h2>{title}</h2>
        </div>
        {aside}
      </div>
      {children}
    </section>
  );
}
function Metric({ label, value, detail, icon: Icon = Activity, accent }) {
  return (
    <div className={`metric ${accent ? "accent" : ""}`}>
      <div className="metric-label">
        {label}
        <Icon size={17} />
      </div>
      <strong>{value}</strong>
      <span>{detail}</span>
    </div>
  );
}
function Chart({ children, height = 270 }) {
  return (
    <div className="chart" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        {children}
      </ResponsiveContainer>
    </div>
  );
}
const axes = {
  tick: { fill: "#858a9a", fontSize: 11 },
  axisLine: false,
  tickLine: false,
};
const grid = <CartesianGrid stroke="#edf0f5" vertical={false} />;
const tooltip = (
  <Tooltip
    contentStyle={{
      border: "1px solid #e7eaf2",
      borderRadius: 12,
      fontSize: 12,
    }}
  />
);
function Intro({ tag, title, description, action }) {
  return (
    <div className="intro">
      <div>
        <div className="eyebrow">
          <span className="live-dot" />
          {tag}
        </div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </div>
  );
}
function BenchmarkTable({ manifest }) {
  const baseline = manifest.summary["No battery"].bill;
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Controller</th>
            <th>Daily cost</th>
            <th>Savings</th>
            <th>Avg reward</th>
            <th>Total reward</th>
            <th>Peak kW</th>
            <th>Violations</th>
          </tr>
        </thead>
        <tbody>
          {[
            "No battery",
            "Rule-based",
            "Q-learning",
            "Double DQN",
            "Oracle bound",
          ].map((name) => {
            const r = manifest.summary[name];
            return (
              <tr
                key={name}
                className={name === "Double DQN" ? "highlight" : ""}
              >
                <td>
                  <i className="swatch" style={{ background: colors[name] }} />
                  {name}
                  {name === "Oracle bound" && (
                    <small>Perfect foresight · bound</small>
                  )}
                </td>
                <td>{money(r.bill)}</td>
                <td className="positive">
                  {num(savings(baseline, r.bill), 1)}%
                </td>
                <td>{num(r.reward, 3)}</td>
                <td>{num(r.total_reward, 1)}</td>
                <td>{num(r.peak_kw, 3)}</td>
                <td>{r.physical_violations}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
// Overview combines seed-averaged metrics; all figures come from the recorded manifest.
function Overview({ data, onNavigate }) {
  const { manifest: m } = data,
    dd = m.summary["Double DQN"],
    base = m.summary["No battery"];
  const bars = [
    "No battery",
    "Rule-based",
    "Q-learning",
    "Double DQN",
    "Oracle bound",
  ].map((name) => ({ name, cost: m.summary[name].bill }));
  return (
    <>
      <Intro
        tag="THE ENERGY INTELLIGENCE WORKSPACE"
        title={
          <>
            Smarter decisions.
            <br />
            <span>A better energy future.</span>
          </>
        }
        description="Explore what reinforcement learning can do for household energy. Real electricity measurements. Simulated battery control. Every result, traceable."
        action={
          <button
            className="primary"
            onClick={() => onNavigate("Control room")}
          >
            Explore the control room <ArrowUpRight size={17} />
          </button>
        }
      />
      <div className="hero-grid">
        <div className="hero-card">
          <div className="tag">
            <Zap size={14} /> SELECTED RL CONTROLLER
          </div>
          <h2>
            Learning when
            <br />
            to store. And when <br />
            <em>to let energy flow.</em>
          </h2>
          <div className="hero-bottom">
            <div>
              <strong>
                {num(savings(base.bill, dd.bill), 1)}
                <small>%</small>
              </strong>
              <span>lower energy cost vs. no battery</span>
            </div>
            <div className="battery-art" aria-hidden="true">
              <BatteryCharging size={78} strokeWidth={1.1} />
            </div>
          </div>
          <div className="hero-foot">
            <span>Double DQN · 314 held-out days</span>
            <ArrowUpRight size={17} />
          </div>
        </div>
        <Panel
          title="One household. Five perspectives."
          eyebrow="THE BENCHMARK"
          aside={<span className="pill">2010 TEST SET</span>}
        >
          <div className="legend-note">
            Mean daily energy bill · EUR/day · lower is better
          </div>
          <Chart height={235}>
            <BarChart
              data={bars}
              layout="vertical"
              margin={{ left: 0, right: 26 }}
            >
              {grid}
              <XAxis type="number" {...axes} tickFormatter={(v) => `€${v}`} />
              <YAxis dataKey="name" type="category" width={92} {...axes} />
              {tooltip}
              <Bar
                dataKey="cost"
                name="Daily bill"
                fill="#5063ed"
                radius={[0, 5, 5, 0]}
              />
            </BarChart>
          </Chart>
          <div className="insight">
            <Leaf size={18} />
            <span>
              <b>The honest finding</b> The rule-based controller saves{" "}
              {num(savings(base.bill, m.summary["Rule-based"].bill), 1)}%,
              outperforming both RL methods on cost. Double DQN is the strongest
              learned agent.
            </span>
          </div>
        </Panel>
      </div>
      <div className="metrics">
        <Metric
          label="Daily energy cost"
          value={money(dd.bill)}
          detail="Double DQN · across three seeds"
          icon={Zap}
        />
        <Metric
          label="Average daily reward"
          value={num(dd.reward, 3)}
          detail="Cost + wear + incremental peak"
          icon={ChartNoAxesCombined}
        />
        <Metric
          label="Constraint violations"
          value="0"
          detail="All evaluated controllers and seeds"
          icon={CircleCheck}
        />
        <Metric
          label="Independent test days"
          value="314"
          detail="Held out until model selection"
          icon={Database}
        />
      </div>
      <Panel
        title="The complete comparison"
        eyebrow="MEASURED, NOT ASSUMED"
        aside={
          <a className="text-link" href="/download/daily_metrics.csv">
            <Download size={15} /> Export evidence
          </a>
        }
      >
        <BenchmarkTable manifest={m} />
        <p className="caption">
          Bills include end-of-day energy settlement. Reward includes wear and
          peak penalties. Learned results average seeds 7, 19 and 42; the oracle
          uses future demand and is an objective bound, not an implementable
          policy.
        </p>
      </Panel>
      <Panel
        title="How certain are the savings?"
        eyebrow="PAIRED DAILY COST · 95% BOOTSTRAP INTERVAL"
      >
        <div className="uncertainty-grid">
          {Object.entries(m.paired_bill_savings_intervals).map(([name, r]) => (
            <div key={name}>
              <span>
                <i className="swatch" style={{ background: colors[name] }} />
                {name}
              </span>
              <strong>
                {money(r.mean)}
                <small>/day saved</small>
              </strong>
              <div>
                {money(r.low)} – {money(r.high)}
              </div>
            </div>
          ))}
        </div>
        <p className="caption">
          Compared with no battery on the same dates. 2,000 moving-block
          bootstrap repeats over seven retained days; learned seeds are averaged
          within date. These intervals describe day-sampling uncertainty, not
          all training or household uncertainty.
        </p>
      </Panel>
      <div className="two-col">
        <Panel title="Generalization, day by day" eyebrow="UNSEEN TIME PERIOD">
          <Chart>
            <LineChart data={dailyChart(data.daily)}>
              {grid}
              <XAxis
                dataKey="date"
                {...axes}
                minTickGap={65}
                tickFormatter={(v) => v.slice(5)}
              />
              <YAxis
                {...axes}
                label={{
                  value: "EUR/day",
                  angle: -90,
                  position: "insideLeft",
                  fill: "#858a9a",
                  fontSize: 11,
                }}
              />
              {tooltip}
              <Legend iconType="circle" wrapperStyle={{ fontSize: 11 }} />
              {["Double DQN", "Rule-based", "No battery"].map((n) => (
                <Line
                  key={n}
                  dataKey={n}
                  stroke={colors[n]}
                  dot={false}
                  strokeWidth={1.4}
                />
              ))}
            </LineChart>
          </Chart>
          <p className="caption">
            Chronological test days. Learned values are daily seed means. Gaps
            reflect excluded incomplete days.
          </p>
        </Panel>
        <Panel title="Built to be questioned" eyebrow="RESEARCH WITH RECEIPTS">
          <div className="receipt">
            <span>Real data</span>
            <b>UCI household demand</b>
          </div>
          <div className="receipt">
            <span>Controlled study</span>
            <b>3 factors · 24 seeded runs</b>
          </div>
          <div className="receipt">
            <span>Learning budget</span>
            <b>1,500 episodes per run</b>
          </div>
          <div className="receipt">
            <span>Simulation</span>
            <b>8 kWh · 2 kW · 95% efficiency</b>
          </div>
          <p className="caption">
            A single household and a synthetic tariff limit external validity.
            This is a reproducible simulation study, not a field deployment.
          </p>
          <button
            className="secondary"
            onClick={() => onNavigate("Defense guide")}
          >
            Follow the rubric <ArrowRight size={16} />
          </button>
        </Panel>
      </div>
    </>
  );
}
function TraceCharts({ trace }) {
  return (
    <>
      <Panel title="Demand meets control" eyebrow="GRID-SIDE POWER">
        <Chart>
          <LineChart data={trace}>
            {grid}
            <XAxis
              dataKey="hour"
              {...axes}
              tickFormatter={(v) => `${String(v).padStart(2, "0")}h`}
            />
            <YAxis {...axes} unit=" kW" />
            {tooltip}
            <Legend iconType="circle" />
            <Line
              dataKey="demand_kw"
              name="Real demand"
              stroke="#b0b6c5"
              strokeWidth={2}
              dot={false}
            />
            <Line
              dataKey="grid_kw"
              name="Grid import"
              stroke="#4359ed"
              strokeWidth={2.5}
              dot={false}
            />
            <Line
              type="stepAfter"
              dataKey="battery_kw"
              name="Battery action"
              stroke="#20a58c"
              dot={false}
            />
            <ReferenceLine y={0} stroke="#cdd2e0" />
          </LineChart>
        </Chart>
        <p className="caption">
          Positive battery power charges; negative power discharges. Hourly
          actions are simulated. Grid import excludes the terminal accounting
          settlement.
        </p>
      </Panel>
      <div className="two-col">
        <Panel title="Stored energy" eyebrow="STATE OF CHARGE">
          <Chart height={230}>
            <AreaChart data={trace}>
              {grid}
              <XAxis dataKey="hour" {...axes} />
              <YAxis
                {...axes}
                domain={[0, 1]}
                tickFormatter={(v) => `${Math.round(v * 100)}%`}
              />
              {tooltip}
              <ReferenceLine y={0.1} stroke="#e9aa56" strokeDasharray="4 4" />
              <ReferenceLine y={0.9} stroke="#e9aa56" strokeDasharray="4 4" />
              <Area
                dataKey="soc"
                name="SOC after action"
                stroke="#4359ed"
                fill="#edf0ff"
                strokeWidth={2}
              />
            </AreaChart>
          </Chart>
          <p className="caption">
            50% initial SOC · 10–90% feasible range. Values show SOC at the end
            of each hourly step.
          </p>
        </Panel>
        <Panel
          title="The signal behind each decision"
          eyebrow="SYNTHETIC TIME-OF-USE TARIFF"
        >
          <Chart height={230}>
            <AreaChart data={trace}>
              {grid}
              <XAxis dataKey="hour" {...axes} />
              <YAxis {...axes} unit=" €" />
              {tooltip}
              <Area
                type="stepAfter"
                dataKey="price"
                name="EUR/kWh"
                stroke="#e5a84c"
                fill="#fff6e6"
                strokeWidth={2}
              />
            </AreaChart>
          </Chart>
          <p className="caption">
            €0.12 overnight · €0.22 shoulder · €0.42 from 17–21h. Illustrative
            prices, not an observed utility tariff.
          </p>
        </Panel>
      </div>
    </>
  );
}
// Saved traces use representative validation-selected seeds; sandbox runs only a rule policy.
function ControlRoom({ data }) {
  const [date, setDate] = useState(data.periods.representative),
    [controller, setController] = useState("Double DQN"),
    [sandbox, setSandbox] = useState(false),
    [capacity, setCapacity] = useState(8),
    [power, setPower] = useState(2),
    [efficiency, setEfficiency] = useState(0.95),
    [result, setResult] = useState(null),
    [busy, setBusy] = useState(false),
    [error, setError] = useState(null);
  const day = useData(`/api/day?date=${date}`);
  const trace = sandbox
    ? result?.trace
    : day.data?.trace.filter((r) => r.controller === controller);
  const metric = sandbox
    ? result?.metrics
    : day.data?.metrics.filter((r) => r.controller === controller);
  const bill = sandbox
    ? metric?.bill
    : metric?.reduce((s, r) => s + r.bill, 0) / metric?.length;
  useEffect(() => {
    setResult(null);
    setError(null);
  }, [date, capacity, power, efficiency]);
  async function simulate() {
    setBusy(true);
    setError(null);
    try {
      setResult(
        await request("/api/sandbox", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            date,
            capacity_kwh: capacity,
            power_kw: power,
            efficiency,
          }),
        }),
      );
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <Intro
        tag="CONTROL ROOM"
        title={
          <>
            Every decision.
            <br />
            <span>Hour by hour.</span>
          </>
        }
        description="Replay a held-out day or run a custom battery scenario on the same real demand."
      />
      <div className="toolbar">
        <label>
          Evaluation day
          <select value={date} onChange={(e) => setDate(e.target.value)}>
            {data.dates.map((d) => (
              <option key={d}>{d}</option>
            ))}
          </select>
        </label>
        <label>
          Controller
          <select
            disabled={sandbox}
            value={controller}
            onChange={(e) => setController(e.target.value)}
          >
            {["Double DQN", "Q-learning", "Rule-based", "No battery"].map(
              (n) => (
                <option key={n}>{n}</option>
              ),
            )}
          </select>
        </label>
        <button
          className="secondary"
          onClick={() => setDate(data.periods.representative)}
        >
          Representative day
        </button>
        <button
          className="secondary"
          onClick={() => setDate(data.periods.stress)}
        >
          Stress day
        </button>
        <label className="check">
          <input
            type="checkbox"
            checked={sandbox}
            onChange={(e) => setSandbox(e.target.checked)}
          />{" "}
          Battery sandbox
        </label>
      </div>
      {sandbox && (
        <Panel
          title="Try a different battery"
          eyebrow="RULE-BASED SIMULATION · NOT A RETRAINED RL MODEL"
        >
          <div className="sandbox-fields">
            {[
              ["Capacity", capacity, setCapacity, 2, 24, 1, "kWh"],
              ["Power limit", power, setPower, 0.5, 6, 0.5, "kW"],
              [
                "One-way efficiency",
                efficiency,
                setEfficiency,
                0.7,
                1,
                0.01,
                "",
              ],
            ].map(([n, v, set, min, max, step, u]) => (
              <label key={n}>
                {n}
                <b>
                  {num(v, u ? 1 : 2)} {u}
                </b>
                <input
                  aria-label={n}
                  type="range"
                  min={min}
                  max={max}
                  step={step}
                  value={v}
                  onChange={(e) => set(Number(e.target.value))}
                />
              </label>
            ))}
            <button className="primary" onClick={simulate} disabled={busy}>
              <RefreshCw size={16} />
              {busy ? "Simulating…" : "Run simulation"}
            </button>
          </div>
          <p className="caption">
            Custom scenarios use the rule-based controller. The published RL
            benchmark remains fixed at 8 kWh, 2 kW and 95% efficiency.
          </p>
        </Panel>
      )}
      <div className="note">
        <CircleCheck size={17} />
        {sandbox
          ? "Interactive scenario · simulated storage and tariff on real measured demand."
          : `Replay uses saved trajectories. RL traces use validation-selected representative seeds — Q-learning 7, Double DQN 42. Daily bill below averages all three seeds.`}
      </div>
      {error && <Status error={error} />}{" "}
      {day.error && <Status error={day.error} />}
      {trace ? (
        <>
          <div className="metrics three">
            <Metric
              label={sandbox ? "Scenario daily bill" : "Seed-mean daily bill"}
              value={money(bill)}
              detail="Includes terminal energy settlement"
              icon={Zap}
            />
            <Metric
              label="Trace operational peak"
              value={`${num(Math.max(...trace.map((r) => r.grid_kw)))} kW`}
              detail="Maximum grid import on this replay"
            />
            <Metric
              label="End-of-day charge"
              value={`${num(trace[23].soc * 100, 1)}%`}
              detail="Terminal settlement balances initial energy"
              icon={BatteryCharging}
            />
          </div>
          <TraceCharts trace={trace} />
        </>
      ) : (
        !sandbox && !day.error && <Status error={day.error} />
      )}{" "}
      {sandbox && !result && !busy && (
        <p className="caption">
          Choose settings, then run the simulation to populate the traces.
        </p>
      )}
    </>
  );
}
// Configuration comparisons use full validation results, never held-out test selection.
function Experiments({ data }) {
  const { data: exp, error } = useData("/api/experiments");
  const [variant, setVariant] = useState("ddqn"),
    [field, setField] = useState("validation_reward");
  if (!exp) return <Status error={error} />;
  const grouped = Object.entries(
    Object.groupBy(exp.runs, (r) => r.variant),
  ).map(([name, rs]) => ({
    name,
    reward: rs.reduce((s, r) => s + r.reward, 0) / rs.length,
    bill: rs.reduce((s, r) => s + r.bill, 0) / rs.length,
    settings: rs[0],
    sd: Math.sqrt(
      rs.reduce(
        (s, r) =>
          s +
          (r.reward - rs.reduce((a, b) => a + b.reward, 0) / rs.length) ** 2,
        0,
      ) / 2,
    ),
  }));
  const curve = curveChart(exp.curves, variant, field);
  return (
    <>
      <Intro
        tag="EXPERIMENTS"
        title={
          <>
            One factor at a time.
            <br />
            <span>Evidence over intuition.</span>
          </>
        }
        description="Three meaningful Q-learning factors, three levels each, and an advanced Double DQN comparison. Every configuration uses seeds 7, 19 and 42."
      />
      <div className="metrics three">
        <Metric
          label="Learning rate α"
          value=".05 / .15 / .40"
          detail="How strongly a new target updates Q"
          icon={SlidersHorizontal}
        />
        <Metric
          label="Discount factor γ"
          value=".90 / .97 / .995"
          detail="Value assigned to delayed reward"
          icon={SlidersHorizontal}
        />
        <Metric
          label="Exploration decay"
          value=".99 / .995 / .999"
          detail="Slower decay retains exploration"
          icon={SlidersHorizontal}
        />
      </div>
      <Panel
        title="The controlled parameter study"
        eyebrow="FULL 2009 VALIDATION · HIGHER REWARD IS BETTER"
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Configuration</th>
                <th>α / learning rate</th>
                <th>γ</th>
                <th>ε decay</th>
                <th>Mean reward ± seed SD</th>
                <th>Daily bill</th>
              </tr>
            </thead>
            <tbody>
              {grouped.map((r) => (
                <tr
                  key={r.name}
                  className={
                    r.name === data.manifest.selection.q_variant
                      ? "highlight"
                      : ""
                  }
                >
                  <td>
                    {r.name}
                    {r.name === "baseline" && <small>Q baseline</small>}
                    {r.name === data.manifest.selection.q_variant && (
                      <small>Selected Q configuration</small>
                    )}
                  </td>
                  <td>{r.settings.alpha ?? r.settings.learning_rate}</td>
                  <td>{r.settings.gamma}</td>
                  <td>{r.settings.epsilon_decay}</td>
                  <td>
                    {num(r.reward, 3)} ± {num(r.sd, 3)}
                  </td>
                  <td>{money(r.bill)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="caption">
          Q baseline α=.15, γ=.97, ε decay=.995. Each Q variant changes one
          factor. Shared baseline gives seven unique Q configurations, plus
          Double DQN = 24 runs. DQN changes architecture and optimizer too; it
          is an algorithm comparison, not an isolated-factor experiment.
        </p>
      </Panel>
      <Panel
        title="Watch the learning process"
        eyebrow="CONVERGENCE & EXPLORATION"
        aside={
          <div className="inline-selects">
            <select
              aria-label="Training configuration"
              value={variant}
              onChange={(e) => setVariant(e.target.value)}
            >
              {grouped.map((r) => (
                <option key={r.name}>{r.name}</option>
              ))}
            </select>
            <select
              aria-label="Learning curve metric"
              value={field}
              onChange={(e) => setField(e.target.value)}
            >
              <option value="validation_reward">
                Checkpoint validation reward
              </option>
              <option value="train_smooth">
                Training reward · 75-episode mean
              </option>
              <option value="epsilon">Exploration ε</option>
            </select>
          </div>
        }
      >
        <Chart height={310}>
          <ComposedChart data={curve}>
            {grid}
            <XAxis
              dataKey="episode"
              type="number"
              domain={[0, 1500]}
              {...axes}
              label={{
                value: "Training episode",
                position: "insideBottomRight",
                offset: -5,
                fill: "#858a9a",
                fontSize: 11,
              }}
            />
            <YAxis {...axes} domain={["auto", "auto"]} />
            {tooltip}
            <Area
              dataKey="range"
              stroke="none"
              fill="#4359ed"
              fillOpacity={0.12}
              name="± one seed SD"
            />
            <Line
              dataKey="mean"
              stroke="#4359ed"
              strokeWidth={2.5}
              dot={false}
              name="Three-seed mean"
            />
          </ComposedChart>
        </Chart>
        <p className="caption">
          Mean ± sample SD across three seeds; not a confidence interval.
          Checkpoint validation uses 48 fixed days every 150 episodes. Final
          configuration selection uses all 359 validation days, never the test
          set.
        </p>
      </Panel>
      <div className="two-col">
        <Panel title="Why exploration mattered" eyebrow="INTERPRETATION">
          <p>
            Fast ε decay (.99) selected episode-zero checkpoints for all Q
            seeds. Those policies stayed idle: exploration did not yield a
            better validation policy. Decay .999 kept searching longer and
            produced the strongest Q variant.
          </p>
          <p>
            Higher α can react quickly but increases update variability. γ
            changes the incentive to charge now for later discharge. Neither
            change alone overcame sparse tabular coverage in this study.
          </p>
        </Panel>
        <Panel
          title="Why deep RL still trails a rule"
          eyebrow="ANALYSIS & LIMITATIONS"
        >
          <p>
            Double DQN generalizes across continuous observations, with a target
            network and replay buffer stabilizing learning. It learns useful
            tariff shifting, but its finite training budget and imperfect reward
            tradeoffs leave a gap to the tariff-aware rule.
          </p>
          <p>
            Cost savings do not guarantee peak reduction. Mean DQN peak is{" "}
            {num(data.manifest.summary["Double DQN"].peak_kw, 3)} kW versus{" "}
            {num(data.manifest.summary["No battery"].peak_kw, 3)} kW without
            storage. Charging creates its own peaks.
          </p>
        </Panel>
      </div>
    </>
  );
}
// Feasible greedy actions and Q values are loaded from actual trained tables.
function Policy() {
  const [seed, setSeed] = useState(7),
    [demand, setDemand] = useState(2),
    [peak, setPeak] = useState(2),
    [selected, setSelected] = useState(null);
  const { data, error } = useData(
    `/api/policy?seed=${seed}&demand_bin=${demand}&peak_bin=${peak}`,
  );
  const palette = ["#20a58c", "#9ed6c7", "#f2f3f7", "#adb8ff", "#4359ed"];
  return (
    <>
      <Intro
        tag="POLICY ATLAS"
        title={
          <>
            Open the black box.
            <br />
            <span>Inspect a learned decision.</span>
          </>
        }
        description="Explore the selected tabular Q policy across time and state of charge. Each tile shows the greedy feasible action for one state."
      />
      <div className="toolbar">
        <label>
          Training seed
          <select
            value={seed}
            onChange={(e) => {
              setSeed(+e.target.value);
              setSelected(null);
            }}
          >
            {[7, 19, 42].map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </label>
        {[
          ["Demand bin", demand, setDemand],
          ["Running peak bin", peak, setPeak],
        ].map(([n, v, set]) => (
          <label key={n}>
            {n}
            <select
              value={v}
              onChange={(e) => {
                set(+e.target.value);
                setSelected(null);
              }}
            >
              {[0, 1, 2, 3, 4].map((i) => (
                <option key={i} value={i}>
                  {i + 1} of 5
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>
      {!data ? (
        <Status error={error} />
      ) : (
        <>
          <Panel
            title="The learned action landscape"
            eyebrow="SELECTED Q VARIANT · DECAY .999"
          >
            <div className="heatmap-scroll">
              <div className="heatmap">
                <div className="heat-corner">SOC ↓ / hour →</div>
                {Array.from({ length: 24 }, (_, i) => (
                  <span className="heat-hour" key={i}>
                    {i}
                  </span>
                ))}
                {[...new Set(data.cells.map((c) => c.soc))]
                  .reverse()
                  .map((s) => (
                    <React.Fragment key={s}>
                      <span className="heat-soc">{Math.round(s * 100)}%</span>
                      {data.cells
                        .filter((c) => c.soc === s)
                        .map((c) => (
                          <button
                            key={c.hour}
                            className={`heat-cell ${c.visited ? "" : "unvisited"}`}
                            style={{ background: palette[c.action] }}
                            aria-label={`Hour ${c.hour}, SOC ${Math.round(s * 100)} percent, ${c.power} kilowatts${c.visited ? "" : " unvisited state"}`}
                            title={`${c.power} kW${c.visited ? "" : " · all Q values zero"}`}
                            onClick={() => setSelected(c)}
                          />
                        ))}
                    </React.Fragment>
                  ))}
              </div>
            </div>
            <div className="heat-legend">
              {[-2, -1, 0, 1, 2].map((v, i) => (
                <span key={v}>
                  <i style={{ background: palette[i] }} />
                  {v > 0 ? "+" : ""}
                  {v} kW
                </span>
              ))}
              <span>· Dotted tiles have all-zero Q values</span>
            </div>
            <p className="caption">
              Negative power discharges; positive power charges. SOC bin
              midpoints determine feasible actions; demand is represented within
              the selected training quantile bin. A state with all-zero Q values
              falls back to the smallest feasible action magnitude, preferring
              idle.
            </p>
          </Panel>
          <div className="two-col">
            <Panel
              title={
                selected
                  ? `Hour ${selected.hour} · ${Math.round(selected.soc * 100)}% charge`
                  : "Select any policy tile"
              }
              eyebrow="Q-VALUES & DECISION"
            >
              {selected ? (
                <>
                  <p>
                    Greedy action{" "}
                    <b>
                      {selected.power > 0 ? "+" : ""}
                      {selected.power} kW
                    </b>{" "}
                    ·{" "}
                    {selected.visited
                      ? "At least one Q value was updated."
                      : "No Q value in this state was updated."}
                  </p>
                  {selected.q.map((v, i) => (
                    <div className="receipt" key={i}>
                      <span>{[-2, -1, 0, 1, 2][i]} kW action</span>
                      <b>{num(v, 4)}</b>
                    </div>
                  ))}
                  <p className="caption">
                    All five stored Q values shown. Greedy selection masks
                    infeasible actions before maximization.
                  </p>
                </>
              ) : (
                <p>
                  Inspect the actual saved Q table. Sparse regions help explain
                  the limits of a tabular controller in a multidimensional state
                  space.
                </p>
              )}
            </Panel>
            <Panel
              title="Coverage is part of the result"
              eyebrow="POLICY DIAGNOSTICS"
            >
              <div className="big-number">
                {num((data.nonzero / data.total) * 100, 1)}
                <small>%</small>
              </div>
              <p>
                {data.nonzero.toLocaleString()} of {data.total.toLocaleString()}{" "}
                action values are nonzero. This is action-value coverage, not a
                count of visited states.
              </p>
              <p className="caption">
                Representative demand for action masking:{" "}
                {num(data.representative_demand)} kW
                <br />
                Demand edges (kW):{" "}
                {data.demand_edges.map((v) => num(v)).join(" · ")}
                <br />
                Peak edges (kW):{" "}
                {data.peak_edges.map((v) => num(v)).join(" · ")}
                <br />
                Both sets of bins were fitted on training data only.
              </p>
            </Panel>
          </div>
        </>
      )}
    </>
  );
}
function DataMethod({ data }) {
  const p = data.provenance,
    b = data.manifest.battery;
  return (
    <>
      <Intro
        tag="DATA & METHOD"
        title={
          <>
            Real demand.
            <br />
            <span>Transparent assumptions.</span>
          </>
        }
        description="A clear boundary between what was measured, what was simulated, and how the evaluation was kept independent."
      />
      <div className="metrics three">
        <Metric
          label="Minute-level records"
          value="2,075,259"
          detail="UCI Individual Household Electric Power Consumption"
          icon={Database}
        />
        <Metric
          label="Missing / invalid power"
          value={p.missing_or_invalid_power.toLocaleString()}
          detail="No imputation · incomplete days excluded"
          icon={Activity}
        />
        <Metric
          label="Complete days"
          value="1,411"
          detail="Includes 15 excluded days from 2006"
          icon={CircleCheck}
        />
      </div>
      <Panel
        title="Time moves forward. The split does too."
        eyebrow="TEMPORAL GENERALIZATION"
      >
        <div className="split-bar">
          <div style={{ flex: 723 }}>TRAIN · 2007–2008</div>
          <div style={{ flex: 359 }}>VALIDATE · 2009</div>
          <div style={{ flex: 314 }}>TEST · 2010</div>
        </div>
        <div className="three-col">
          {Object.entries(p.splits).map(([n, s]) => (
            <div key={n}>
              <h3>{n}</h3>
              <strong>{s.days} complete days</strong>
              <p>
                {s.hours.toLocaleString()} hourly observations
                <br />
                {s.start.slice(0, 10)} → {s.end.slice(0, 10)}
              </p>
            </div>
          ))}
        </div>
        <p className="caption">
          Hourly means require at least 54 valid minutes. A day requires all 24
          valid hours. {p.rejected_hours} candidate hours rejected. Scaling and
          quantile bins use training data only. Validation selects
          configuration/checkpoint/representative seed; test evaluation follows
          selection.
        </p>
      </Panel>
      <Panel
        title="The household's daily rhythm"
        eyebrow="REAL MEASURED DEMAND · MEAN HOURLY PROFILE"
      >
        <Chart height={270}>
          <LineChart
            data={Array.from({ length: 24 }, (_, hour) => ({
              hour,
              ...Object.fromEntries(
                data.profiles.map((p) => [p.split, p.hourly[hour].mean]),
              ),
            }))}
          >
            {grid}
            <XAxis
              dataKey="hour"
              {...axes}
              label={{
                value: "Hour of day",
                position: "insideBottomRight",
                offset: -5,
                fill: "#858a9a",
                fontSize: 11,
              }}
            />
            <YAxis {...axes} unit=" kW" />
            {tooltip}
            <Legend iconType="circle" />
            <Line
              dataKey="train"
              stroke="#4359ed"
              strokeWidth={2}
              dot={false}
            />
            <Line
              dataKey="validation"
              stroke="#20a58c"
              strokeWidth={2}
              dot={false}
            />
            <Line dataKey="test" stroke="#e5a84c" strokeWidth={2} dot={false} />
          </LineChart>
        </Chart>
        <p className="caption">
          Demand only; no battery or tariff simulation is included. Each split
          averages all its retained hours by time of day. Test data cover
          January–November rather than a full calendar year.
        </p>
      </Panel>
      <div className="two-col">
        <Panel title="The environment contract" eyebrow="SIMULATED BATTERY">
          <div className="receipt">
            <span>Capacity / power limit</span>
            <b>
              {b.capacity_kwh} kWh / ±{b.power_kw} kW
            </b>
          </div>
          <div className="receipt">
            <span>Efficiency / SOC bounds</span>
            <b>{b.efficiency * 100}% each way / 10–90%</b>
          </div>
          <div className="receipt">
            <span>Initial charge / interval</span>
            <b>50% / 1 hour</b>
          </div>
          <p>
            <b>State</b> Clock, current real demand, SOC, tariff, time remaining
            and running peak. No future demand is exposed to a causal agent.
          </p>
          <p>
            <b>Actions</b> −2, −1, 0, +1, +2 kW. Feasibility masking enforces
            battery power, SOC and no-export limits.
          </p>
          <p>
            <b>Reward</b> Negative energy cost, wear (€0.01/kWh), incremental
            daily peak (€0.08/kW proxy), invalid-action penalty (€0.25) and
            final energy settlement.
          </p>
          <p className="caption">
            Settlement values missing/surplus stored energy at €0.12/kWh,
            including efficiency and wear. It is an accounting adjustment, not
            an extra operational hour.
          </p>
        </Panel>
        <Panel title="Two ways to learn" eyebrow="ALGORITHMS">
          <div className="method-block">
            <span className="tag">Q-LEARNING</span>
            <h3>An inspectable baseline</h3>
            <p>
              24 time bins × 5 demand × 9 SOC × 5 peak bins, with five actions.
              Masked Bellman updates use α=.15, γ=.97 and selected ε decay=.999.
            </p>
          </div>
          <div className="method-block">
            <span className="tag">DOUBLE DQN</span>
            <h3>Continuous state. Discrete control.</h3>
            <p>
              7 → 64 → 64 → 5 ReLU network; 4,997 parameters. Adam .0003, Huber
              loss, replay 50,000, batch 64, target update every 500 steps,
              gradient clip 10. Online action selection and target-network
              evaluation reduce maximization bias.
            </p>
          </div>
        </Panel>
      </div>
      <Panel
        title="Evidence you can take with you"
        eyebrow="PROVENANCE & REPRODUCIBILITY"
      >
        <div className="downloads">
          {[
            "daily_metrics.csv",
            "validation_runs.csv",
            "trajectories.csv",
            "manifest.json",
            "provenance.json",
          ].map((n) => (
            <a key={n} href={`/download/${n}`} download>
              <Download size={18} />
              <span>{n}</span>
              <ArrowUpRight size={15} />
            </a>
          ))}
        </div>
        <p className="caption">
          Source{" "}
          <a
            href="https://doi.org/10.24432/C58K54"
            target="_blank"
            rel="noreferrer"
          >
            UCI · DOI 10.24432/C58K54
          </a>{" "}
          · CC BY 4.0. Source timestamps use local wall-clock time; timezone and
          DST are not inferred.
        </p>
        <details>
          <summary>Inspect recorded provenance and settings</summary>
          <pre>
            {JSON.stringify(
              {
                source_revision: data.manifest.source_revision,
                archive_sha256: p.archive_sha256,
                data_sha256: data.manifest.data_sha256,
                settings: data.manifest.settings,
              },
              null,
              2,
            )}
          </pre>
        </details>
      </Panel>
      <Panel
        title="What these results can — and cannot — tell us"
        eyebrow="LIMITATIONS"
      >
        <p>
          Generalization is temporal within one household. A synthetic tariff
          and idealized battery omit hardware aging, forecast error, demand
          response, variable prices, carbon intensity and deployment
          reliability. Daily resets and terminal settlement define a finite
          task, not continuous operation.
        </p>
        <p>
          Paired savings uncertainty uses 2,000 moving-block bootstrap repeats
          over seven retained days. It measures day-sampling uncertainty, after
          averaging learned seeds per date; it does not capture all model or
          population uncertainty. Seed SD in the parameter study is a different
          statistic.
        </p>
      </Panel>
    </>
  );
}
const rubric = [
  [
    "15",
    "Problem & data",
    "Define the cost/peak objective, show the real UCI source, cleaning and chronological splits.",
    "Data & method",
  ],
  [
    "25",
    "Algorithm implementation",
    "Explain state, actions, masked constraints, reward, Q-learning and Double DQN. Inspect a saved policy.",
    "Policy atlas",
  ],
  [
    "25",
    "Experiments & parameters",
    "Compare α, γ and ε decay with an identified Q baseline, all seeds and controlled changes.",
    "Experiments",
  ],
  [
    "20",
    "Results & interpretation",
    "Compare RL with the rule controller, cost, average/total reward, peak, violations and unseen periods.",
    "Overview",
  ],
  [
    "15",
    "Presentation & demonstration",
    "Replay representative and stress periods; explain demand, action and SOC. Run a custom battery scenario.",
    "Control room",
  ],
];
function Defense({ onNavigate }) {
  return (
    <>
      <Intro
        tag="COMMITTEE WALKTHROUGH"
        title={
          <>
            A strong demo starts
            <br />
            <span>with a defensible result.</span>
          </>
        }
        description="Use this evidence map to tell the story, explain the decisions, and answer the difficult questions."
      />
      <Panel
        title="Every rubric category, connected"
        eyebrow="100 POINTS · PROJECT 3"
      >
        <div className="rubric">
          {rubric.map(([points, title, body, page]) => (
            <button key={title} onClick={() => onNavigate(page)}>
              <span className="points">
                {points}
                <small>points</small>
              </span>
              <span>
                <h3>{title}</h3>
                <p>{body}</p>
              </span>
              <ArrowUpRight size={19} />
            </button>
          ))}
        </div>
      </Panel>
      <div className="two-col">
        <Panel title="The 10–12 minute narrative" eyebrow="DEMO RUN OF SHOW">
          {[
            ["0–2 min", "The question and the real data"],
            ["2–4 min", "The simulated system and algorithms"],
            ["4–7 min", "Controlled experiments and convergence"],
            ["7–10 min", "Held-out results and a daily replay"],
            ["10–12 min", "Limits, contributions and next steps"],
          ].map(([t, s]) => (
            <div className="receipt" key={t}>
              <b>{t}</b>
              <span>{s}</span>
            </div>
          ))}
        </Panel>
        <Panel
          title="Questions worth being ready for"
          eyebrow="TECHNICAL UNDERSTANDING"
        >
          <h3>Why does the rule beat RL?</h3>
          <p>
            The tariff structure is simple and known. A targeted rule exploits
            it directly; finite-budget learning and a mixed cost/peak reward do
            not guarantee superiority.
          </p>
          <h3>What prevents free energy?</h3>
          <p>
            Power/SOC/no-export constraints and efficiency apply every hour. A
            terminal settlement accounts for the difference from the initial
            stored energy.
          </p>
          <h3>What would improve this study?</h3>
          <p>
            Longer training, denser coverage and tuned reward weights are
            hypotheses for future controlled studies. Multi-household evaluation
            and realistic tariffs are needed before deployment claims.
          </p>
        </Panel>
      </div>
      <Panel title="Submission & contribution" eyebrow="BEYOND THE DASHBOARD">
        <p>
          <b>Muhammad Hisan Usman · PSID 2528379</b>
        </p>
        <p>
          This interface supports the demonstration; submit the commented
          source, experimental settings, figures/tables, final report,
          contribution statement and 10–12 minute presentation as required by
          the assignment. The report and presentation are delivered separately
          through their review PR.
        </p>
        <p>
          The code and documentation identify assisted portions as required by
          the course AI-use policy. Review the source and verify that you can
          explain the simulator, updates, experimental controls and conclusions.
        </p>
        <p className="caption">
          Sole student author and contributor — Muhammad Hisan Usman. Coding and
          debugging assistance is disclosed in docs/AI_USAGE.md and this
          dashboard feature’s documentation.
        </p>
      </Panel>
    </>
  );
}
// The sidebar switches research views without discarding the benchmark evidence.
function App() {
  const [page, setPage] = useState("Overview"),
    [mobile, setMobile] = useState(false);
  const { data, error } = useData("/api/overview");
  const navigate = (p) => {
    setPage(p);
    setMobile(false);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };
  return (
    <div className="app">
      <aside className={`sidebar ${mobile ? "open" : ""}`}>
        <a
          href="#"
          className="brand"
          onClick={(e) => {
            e.preventDefault();
            navigate("Overview");
          }}
        >
          <span className="brand-mark">
            <Zap size={22} fill="currentColor" />
          </span>
          energy<span className="brand-light">lab</span>
          <button
            className="mobile-close"
            aria-label="Close menu"
            onClick={(e) => {
              e.preventDefault();
              e.stopPropagation();
              setMobile(false);
            }}
          >
            <X size={19} />
          </button>
        </a>
        <div className="workspace">
          <span className="workspace-icon">
            <Leaf size={17} />
          </span>
          <div>
            Smart Energy Management<small>ELET 6303 · Fall 2026</small>
          </div>
        </div>
        <div className="nav-label">WORKSPACE</div>
        <nav aria-label="Workspace navigation">
          {pages.map(([name, Icon]) => (
            <button
              key={name}
              className={page === name ? "active" : ""}
              aria-current={page === name ? "page" : undefined}
              onClick={() => navigate(name)}
            >
              <Icon size={18} />
              {name}
              {page === name && <span className="nav-dot" />}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="simulation-tag">
            <span className="live-dot" /> REPRODUCIBLE SIMULATION
          </div>
          <p>
            Real household demand.
            <br />
            Measured research evidence.
          </p>
          <div className="profile">
            <span>HU</span>
            <div>
              Muhammad Hisan Usman<small>Applied Neural Networks</small>
            </div>
          </div>
        </div>
      </aside>
      <div className="main-shell">
        <header>
          <div className="breadcrumbs">
            <button
              className="mobile-menu"
              aria-label="Open menu"
              onClick={() => setMobile(true)}
            >
              <Menu size={20} />
            </button>
            <span>Workspace</span>
            <span>/</span>
            <b>{page}</b>
          </div>
          <div className="header-right">
            <span className="header-status">
              <span className="live-dot" /> Saved benchmark
            </span>
            <a href="/download/manifest.json" className="header-export">
              <Download size={15} /> Export manifest
            </a>
          </div>
        </header>
        <main>
          {!data ? (
            <Status error={error} />
          ) : page === "Overview" ? (
            <Overview data={data} onNavigate={navigate} />
          ) : page === "Control room" ? (
            <ControlRoom data={data} />
          ) : page === "Experiments" ? (
            <Experiments data={data} />
          ) : page === "Policy atlas" ? (
            <Policy />
          ) : page === "Data & method" ? (
            <DataMethod data={data} />
          ) : (
            <Defense onNavigate={navigate} />
          )}
          <footer>
            <span>
              ENERGY LAB <i /> Real data. Reproducible decisions.
            </span>
            <span>Simulation study · UCI household dataset</span>
          </footer>
        </main>
      </div>
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
