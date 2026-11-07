import test from "node:test";
import assert from "node:assert/strict";
import { savings, dailyChart, curveChart } from "./format.js";
test("savings retains negative outcomes and aggregates seed means by date", () => {
  assert.equal(savings(10, 12), -20);
  assert.deepEqual(
    dailyChart([
      { date: "2010-01-01", controller: "Q", bill: 3 },
      { date: "2010-01-01", controller: "DQN", bill: 2 },
    ]),
    [{ date: "2010-01-01", Q: 3, DQN: 2 }],
  );
});
test("learning curves align episodes, exclude missing checkpoints, and use sample SD", () => {
  const c = curveChart(
    [
      {
        run: "ddqn_7",
        history: [
          { episode: 0, v: null },
          { episode: 150, v: -2 },
        ],
      },
      { run: "ddqn_19", history: [{ episode: 150, v: -4 }] },
    ],
    "ddqn",
    "v",
  );
  assert.equal(c.length, 1);
  assert.equal(c[0].mean, -3);
  assert.ok(Math.abs(c[0].range[1] - (-3 + Math.sqrt(2))) < 1e-9);
});
