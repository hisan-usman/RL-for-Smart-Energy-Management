// Shared display calculations preserve the units and direction of the scientific metrics.
export const money = (value) => `€${Number(value).toFixed(2)}`;
export const num = (value, digits = 2) => Number(value).toFixed(digits);
export const savings = (baseline, bill) => (100 * (baseline - bill)) / baseline;
export function dailyChart(rows) {
  const dates = new Map();
  rows.forEach((r) => {
    if (!dates.has(r.date)) dates.set(r.date, { date: r.date });
    dates.get(r.date)[r.controller] = r.bill;
  });
  return [...dates.values()];
}
export function curveChart(curves, variant, field) {
  const episodes = new Map();
  curves
    .filter((c) => c.run.startsWith(`${variant}_`))
    .forEach((c) =>
      c.history.forEach((r) => {
        if (r[field] == null) return;
        if (!episodes.has(r.episode)) episodes.set(r.episode, []);
        episodes.get(r.episode).push(r[field]);
      }),
    );
  return [...episodes]
    .sort((a, b) => a[0] - b[0])
    .map(([episode, values]) => {
      const mean = values.reduce((a, b) => a + b, 0) / values.length;
      const sd =
        values.length > 1
          ? Math.sqrt(
              values.reduce((s, v) => s + (v - mean) ** 2, 0) /
                (values.length - 1),
            )
          : 0;
      return { episode, mean, range: [mean - sd, mean + sd] };
    });
}
