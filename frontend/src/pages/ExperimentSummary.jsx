import React, { useEffect, useMemo, useState } from "react";
import { getSummary } from "../lib/api";
import { friendlyName, number } from "../lib/format";

const METRICS = [
  ["cold_start_rate", "Cold start rate", true, true],
  ["mean_latency_s", "Mean latency (s)", false, true],
  ["utilization", "Utilization", true, false],
];

const SCENARIO_TITLES = {
  moderate: "Moderate traffic",
  high_load: "High load",
  extreme: "Extreme spikes",
  periodic: "Periodic pattern",
  scheduled_bursts: "Scheduled bursts",
  daily_cycle: "Daily cycle",
};

function order(name) {
  if (name === "no_warming") return 0;
  if (name.startsWith("fixed")) return 1;
  if (name === "reactive") return 2;
  if (name.startsWith("wl") || name.startsWith("warmlambda")) return 3;
  return 4;
}

function display(stat, isPercent) {
  if (!stat || stat.mean === null || stat.mean === undefined) return "n/a";
  const scale = isPercent ? 100 : 1;
  return `${number(stat.mean * scale, isPercent ? 2 : 3)}${isPercent ? "%" : ""} +/- ${number((stat.std || 0) * scale, isPercent ? 2 : 3)}`;
}

export default function ExperimentSummary() {
  const [summary, setSummary] = useState(null);
  const [metric, setMetric] = useState("cold_start_rate");
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    getSummary(controller.signal)
      .then((data) => setSummary(data.summary || {}))
      .catch((requestError) => {
        if (requestError.message !== "Request cancelled.") setError(requestError.message);
      });
    return () => controller.abort();
  }, []);

  const selected = METRICS.find(([key]) => key === metric) || METRICS[0];
  const scenarios = useMemo(() => Object.entries(summary || {}), [summary]);

  return (
    <section className="document-page">
      <div className="page-head">
        <p className="eyebrow">Experiments</p>
        <h1>Experiment results</h1>
        <p className="lede">
          Multi-seed means and standard deviations aggregated from the benchmark output CSV.
          Green cells indicate the best value for the highlighted metric; Oracle is an unattainable upper bound.
        </p>
      </div>

      <div className="metric-switcher" role="group" aria-label="Highlight metric">
        {METRICS.map(([key, label]) => (
          <button
            className={`button ${metric === key ? "active-control" : ""}`}
            type="button"
            key={key}
            onClick={() => setMetric(key)}
          >
            {label}
          </button>
        ))}
      </div>

      {error && (
        <div className="notice" role="alert">
          {error}
        </div>
      )}
      {!summary && !error && (
        <div className="card loading-block" role="status">
          Loading experiment summary...
        </div>
      )}

      {summary && (
        <div className="scenario-stack">
          {scenarios.map(([scenario, policies]) => {
            const names = Object.keys(policies).sort(
              (a, b) => order(a) - order(b) || a.localeCompare(b, undefined, { numeric: true }),
            );
            const [selectedKey, , , lowerIsBetter] = selected;
            const values = names
              .map((name) => policies[name][selectedKey]?.mean)
              .filter((value) => Number.isFinite(value));
            const low = values.length ? Math.min(...values) : 0;
            const high = values.length ? Math.max(...values) : 1;
            const bestVal = lowerIsBetter ? low : high;

            return (
              <section className="card experiment-card" key={scenario}>
                <div className="card-head">
                  <div>
                    <h2>{SCENARIO_TITLES[scenario] || scenario.replaceAll("_", " ")}</h2>
                    <p className="card-sub">Scenario key: {scenario}</p>
                  </div>
                  <span className="chip">{names.length} strategies</span>
                </div>
                <div className="table-wrap">
                  <table className="data-table exp-table">
                    <thead>
                      <tr>
                        <th>Strategy</th>
                        {METRICS.map(([, label]) => (
                          <th key={label}>{label}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {names.map((name) => {
                        return (
                          <tr key={name}>
                            <th>{friendlyName(name)}</th>
                            {METRICS.map(([key, , isPercent]) => {
                              const val = policies[name][key]?.mean;
                              const isHighlighted = key === selectedKey && Number.isFinite(val);
                              let heatClass = "";
                              if (isHighlighted) {
                                const ratio = (val - low) / Math.max(high - low, 0.000001);
                                const normalized = lowerIsBetter ? ratio : 1 - ratio;
                                heatClass = `heat-${Math.min(4, Math.max(0, Math.round(normalized * 4)))}`;
                              }
                              const isBest =
                                isHighlighted && Math.abs(val - bestVal) <= 1e-9;
                              return (
                                <td
                                  className={`${heatClass} ${isBest ? "best-value" : ""}`.trim()}
                                  key={key}
                                >
                                  {display(policies[name][key], isPercent)}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </section>
            );
          })}
        </div>
      )}
    </section>
  );
}
