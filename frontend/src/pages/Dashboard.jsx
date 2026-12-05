import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Area,
  Bar,
  BarChart,
  Brush,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getBenchmarkSummary, getPolicies, getScenarios, postCompare } from "../lib/api";
import { durationLabel, friendlyName, number, percent, seconds, time } from "../lib/format";
import { clearHistory, loadHistory, saveHistory } from "../lib/history";
import { burstIndexes, littleLaw, normalizePlan } from "../lib/planMath";
import { defaults, readUrlState, writeUrlState } from "../lib/urlState";

const COLORS = {
  no_warming: "#8a97a3",
  fixed: "#4cb5d6",
  reactive: "#5cbf85",
  wl_full: "#f0a23b",
  target_tracking: "#c87571",
  scheduled: "#6d9ce8",
  hybrid_histogram: "#d08b52",
  wl_forecast_only: "#d9c35c",
  wl_correction_only: "#e0805a",
  wl_littles_law: "#8a97a3",
  wl_quantile_forecast_only: "#4cb5d6",
  wl_quantile_full: "#f0a23b",
  oracle: "#e8edf2",
};

const TAGS = {
  no_warming: "baseline",
  fixed: "baseline",
  reactive: "baseline",
  target_tracking: "baseline",
  scheduled: "baseline",
  hybrid_histogram: "baseline",
  wl_full: "proposed",
  wl_forecast_only: "ablation",
  wl_correction_only: "ablation",
  wl_littles_law: "baseline",
  wl_quantile_forecast_only: "quantile",
  wl_quantile_full: "proposed",
  oracle: "upper bound",
};

const LABELS = {
  scheduled_bursts: "Scheduled bursts",
  daily_cycle: "Daily cycle",
  moderate: "Moderate traffic",
  high_load: "High load",
  extreme: "Extreme spikes",
  periodic: "Repeating pattern",
};

const TAB_NAMES = ["Timeline", "Summary", "Compare", "Capacity plan", "Trust"];

function strategyColor(name) {
  return COLORS[name] || "#8a97a3";
}

function strategyLabel(name) {
  return friendlyName(name);
}

function requestPayload(state, policyList) {
  return {
    scenario: state.scenario,
    policies: policyList,
    duration_s: state.duration,
    seed: state.seed,
    init_time_s: state.initTime,
    mean_exec_s: state.meanExec,
    idle_timeout_s: state.idleTimeout,
    decision_interval_s: state.decisionInterval,
    epsilon: state.epsilon,
    headroom: state.headroom,
    fixed_n: state.fixedN,
    model: state.model,
  };
}

function TooltipBox({ active, payload, label, labelFormatter = time }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tooltip">
      <strong>{labelFormatter(label)}</strong>
      {payload.map((entry) => (
        <div key={entry.dataKey || entry.name}>
          <span>{entry.name}</span>
          <b>{number(entry.value, 2)}</b>
        </div>
      ))}
    </div>
  );
}

function MetricTile({ title, value, unit, compare, tone = "" }) {
  return (
    <article className={`metric-tile ${tone}`}>
      <p>{title}</p>
      <strong>
        {value}
        {unit ? <small>{unit}</small> : null}
      </strong>
      <span>{compare}</span>
    </article>
  );
}

class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { failed: false };
  }

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (this.state.failed) {
      return (
        <div className="notice" role="alert">
          This view could not be rendered. Select another tab and try again.
        </div>
      );
    }
    return this.props.children;
  }
}

function Controls({ state, setState, scenarios, policies, onRun, onCancel, running, error }) {
  const update = (key, value) => setState((current) => ({ ...current, [key]: value }));
  const available = policies.length
    ? policies
    : [
        "no_warming",
        "fixed",
        "reactive",
        "target_tracking",
        "scheduled",
        "hybrid_histogram",
        "wl_forecast_only",
        "wl_correction_only",
        "wl_full",
        "wl_littles_law",
        "wl_quantile_forecast_only",
        "wl_quantile_full",
        "oracle",
      ];

  const togglePolicy = (name) => {
    const next = state.policies.includes(name)
      ? state.policies.filter((item) => item !== name)
      : [...state.policies, name];
    update("policies", next);
  };

  return (
    <aside className="controls" aria-label="Simulation settings">
      <div className="controls-section">
        <p className="eyebrow">Traffic</p>
        <div className="field-group">
          <label className="field-label" htmlFor="traffic">
            Scenario
          </label>
          <select
            id="traffic"
            value={state.scenario}
            onChange={(event) => update("scenario", event.target.value)}
          >
            {scenarios.map((scenario) => (
              <option value={scenario.name} key={scenario.name}>
                {LABELS[scenario.name] || scenario.name}
              </option>
            ))}
          </select>
          <p className="field-help">
            {scenarios.find((item) => item.name === state.scenario)?.description ||
              "Choose a synthetic traffic pattern."}
          </p>
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="duration">
            Duration
          </label>
          <select
            id="duration"
            value={state.duration}
            onChange={(event) => update("duration", Number(event.target.value))}
          >
            <option value="600">10 minutes</option>
            <option value="1800">30 minutes</option>
            <option value="3600">1 hour</option>
          </select>
        </div>
      </div>

      <div className="controls-section">
        <div className="section-header-row">
          <p className="eyebrow">Strategies ({state.policies.length})</p>
          <div className="mini-actions">
            <button
              type="button"
              className="link-button"
              onClick={() => update("policies", defaults.policies)}
            >
              Defaults
            </button>
            <button
              type="button"
              className="link-button"
              onClick={() => update("policies", available)}
            >
              All
            </button>
            <button
              type="button"
              className="link-button"
              onClick={() => update("policies", [])}
            >
              Clear
            </button>
          </div>
        </div>

        <div className="strategy-list">
          {available.map((name) => {
            const selected = state.policies.includes(name);
            const tag = TAGS[name] || "strategy";
            const tagClass =
              tag === "proposed"
                ? "tag-proposed"
                : tag === "upper bound"
                  ? "tag-upper"
                  : "";
            return (
              <label
                className={`strategy-row ${selected ? "is-selected" : ""}`}
                key={name}
              >
                <input
                  type="checkbox"
                  checked={selected}
                  onChange={() => togglePolicy(name)}
                />
                <i className="swatch" style={{ background: strategyColor(name) }} />
                <span className="strategy-name" title={strategyLabel(name)}>
                  {strategyLabel(name)}
                </span>
                <small className={`strategy-tag ${tagClass}`}>{tag}</small>
              </label>
            );
          })}
        </div>
      </div>

      <div className="controls-section">
        <details>
          <summary>Advanced settings</summary>
          <div className="advanced-grid">
            <label>
              Seed
              <input
                type="number"
                value={state.seed}
                onChange={(event) => update("seed", Number(event.target.value))}
              />
            </label>
            <label>
              Cold start (s)
              <input
                type="number"
                step="0.1"
                value={state.initTime}
                onChange={(event) => update("initTime", Number(event.target.value))}
              />
            </label>
            <label>
              Run time (s)
              <input
                type="number"
                step="0.1"
                value={state.meanExec}
                onChange={(event) => update("meanExec", Number(event.target.value))}
              />
            </label>
            <label>
              Idle timeout (s)
              <input
                type="number"
                step="0.1"
                min="0.1"
                value={state.idleTimeout}
                onChange={(event) => update("idleTimeout", Number(event.target.value))}
              />
            </label>
            <label>
              Decision interval (s)
              <select
                value={state.decisionInterval}
                onChange={(event) =>
                  update("decisionInterval", Number(event.target.value))
                }
              >
                <option value="1">1</option>
                <option value="5">5</option>
                <option value="10">10</option>
                <option value="20">20</option>
              </select>
            </label>
            <label>
              Quantile epsilon
              <input
                type="number"
                min="0.001"
                max="0.999"
                step="0.01"
                value={state.epsilon}
                onChange={(event) => update("epsilon", Number(event.target.value))}
              />
            </label>
            <label>
              Headroom
              <input
                type="number"
                step="0.1"
                min="0"
                value={state.headroom}
                onChange={(event) => update("headroom", Number(event.target.value))}
              />
            </label>
            <label>
              Fixed instances
              <input
                type="number"
                min="0"
                value={state.fixedN}
                onChange={(event) => update("fixedN", Number(event.target.value))}
              />
            </label>
            <label className="wide">
              Forecast model
              <select
                value={state.model}
                onChange={(event) => update("model", event.target.value)}
              >
                <option value="hgb_q90">HGB q90</option>
                <option value="hgb">HGB</option>
                <option value="ewma">EWMA</option>
                <option value="ewma_trend">EWMA trend</option>
                <option value="seasonal">Seasonal</option>
                <option value="persistence">Persistence</option>
                <option value="gru">GRU (optional)</option>
              </select>
            </label>
          </div>
        </details>
      </div>

      {error && (
        <div className="error-box" role="alert">
          {error}
        </div>
      )}

      <div className="run-bar">
        <button
          className="button primary-button"
          type="button"
          onClick={onRun}
          disabled={running || !state.policies.length}
        >
          {running ? "Running simulation..." : "Run configuration"}
        </button>
        {running && (
          <button className="button" type="button" onClick={onCancel}>
            Cancel
          </button>
        )}
      </div>
    </aside>
  );
}

function ChartCard({ title, subtitle, legend, children }) {
  return (
    <section className="card chart-card">
      <div className="card-head">
        <div>
          <h2>{title}</h2>
          {subtitle ? <p className="card-sub">{subtitle}</p> : null}
        </div>
        {legend ? <div className="chart-legend">{legend}</div> : null}
      </div>
      {children}
    </section>
  );
}

function Timeline({ plan, onPin }) {
  const bursts = burstIndexes(plan);
  const data = plan.map((row, index) => ({
    ...row,
    time: row.t_start,
    predicted: row.predicted_requests,
    observed: row.observed_requests,
    recommended: row.recommended_warm_instances,
    ready: row.ready_instances,
    busy: row.busy ?? 0,
    cold: row.cold_starts,
    avg: row.avg_latency_s,
    p95: row.p95_latency_s,
    burst: bursts.has(index),
  }));

  const areas = data
    .filter((row) => row.shortfall_instances > 0 || row.burst)
    .map((row) => ({ ...row, kind: row.shortfall_instances > 0 ? "short" : "burst" }));

  const handleChartClick = (chartEvent) => {
    const payload = chartEvent?.activePayload?.[0]?.payload;
    if (payload) onPin(payload);
  };

  const common = {
    data,
    syncId: "timeline",
    margin: { top: 8, right: 12, left: 0, bottom: 4 },
    onClick: handleChartClick,
  };
  const axis = (
    <>
      <CartesianGrid stroke="#23303d" vertical={false} />
      <XAxis dataKey="time" tickFormatter={time} stroke="#687786" fontSize={11} />
      <YAxis stroke="#687786" width={44} fontSize={11} />
    </>
  );

  return (
    <div className="timeline">
      <ChartCard
        title="Observed and predicted requests"
        subtitle="Click anywhere on a chart to inspect an interval"
        legend={
          <>
            <span>
              <i style={{ background: "#4cb5d6" }} /> Observed
            </span>
            <span>
              <i className="dashed" style={{ color: "#f0a23b" }} /> Predicted
            </span>
          </>
        }
      >
        <ResponsiveContainer width="100%" height={220}>
          <ComposedChart {...common}>
            {axis}
            <Tooltip content={<TooltipBox />} />
            <Line
              type="monotone"
              dataKey="observed"
              name="Observed req"
              stroke="#4cb5d6"
              strokeWidth={1.75}
              dot={false}
              activeDot={{ r: 4 }}
            />
            <Line
              type="monotone"
              dataKey="predicted"
              name="Predicted req"
              stroke="#f0a23b"
              strokeWidth={1.75}
              strokeDasharray="5 4"
              dot={false}
              activeDot={{ r: 4 }}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </ChartCard>

      <ChartCard
        title="Warm and active instances"
        subtitle="Shaded bands highlight traffic bursts (amber) and capacity shortfalls (red)"
        legend={
          <>
            <span>
              <i style={{ background: "#f0a23b" }} /> Recommended
            </span>
            <span>
              <i style={{ background: "#4cb5d6" }} /> Ready
            </span>
            <span>
              <i className="dashed" style={{ color: "#96a4b3" }} /> Busy
            </span>
            <span>
              <i className="box" style={{ background: "#e5645f" }} /> Shortfall
            </span>
          </>
        }
      >
        <ResponsiveContainer width="100%" height={220}>
          <ComposedChart {...common}>
            {axis}
            {areas.map((row) => (
              <ReferenceArea
                key={`${row.time}-${row.kind}`}
                x1={row.t_start}
                x2={row.t_end}
                fill={row.kind === "short" ? "#e5645f" : "#f0a23b"}
                fillOpacity={0.14}
              />
            ))}
            <Tooltip content={<TooltipBox />} />
            <Line
              type="stepAfter"
              dataKey="recommended"
              name="Recommended"
              stroke="#f0a23b"
              strokeWidth={1.75}
              dot={false}
              activeDot={{ r: 4 }}
            />
            <Line
              type="monotone"
              dataKey="ready"
              name="Ready"
              stroke="#4cb5d6"
              strokeWidth={1.75}
              dot={false}
              activeDot={{ r: 4 }}
            />
            <Line
              type="monotone"
              dataKey="busy"
              name="Busy"
              stroke="#96a4b3"
              strokeDasharray="4 4"
              dot={false}
              activeDot={{ r: 4 }}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </ChartCard>

      <ChartCard
        title="Cold starts per interval"
        legend={
          <span>
            <i className="box" style={{ background: "#e0805a" }} /> Cold starts
          </span>
        }
      >
        <ResponsiveContainer width="100%" height={190}>
          <BarChart {...common}>
            {axis}
            <Tooltip content={<TooltipBox />} />
            <Bar dataKey="cold" name="Cold starts" fill="#e0805a" radius={[2, 2, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>

      <ChartCard
        title="Average and p95 latency"
        legend={
          <>
            <span>
              <i style={{ background: "#4cb5d6" }} /> Average (s)
            </span>
            <span>
              <i style={{ background: "#f0a23b" }} /> p95 (s)
            </span>
          </>
        }
      >
        <ResponsiveContainer width="100%" height={210}>
          <ComposedChart {...common}>
            {axis}
            <Tooltip content={<TooltipBox />} />
            <Line
              type="monotone"
              dataKey="avg"
              name="Average latency (s)"
              stroke="#4cb5d6"
              strokeWidth={1.75}
              dot={false}
              activeDot={{ r: 4 }}
            />
            <Line
              type="monotone"
              dataKey="p95"
              name="p95 latency (s)"
              stroke="#f0a23b"
              strokeWidth={1.75}
              dot={false}
              activeDot={{ r: 4 }}
            />
            <Brush dataKey="time" height={20} stroke="#f0a23b" fill="#0b1015" tickFormatter={time} />
          </ComposedChart>
        </ResponsiveContainer>
      </ChartCard>
    </div>
  );
}

function Inspector({ row, state, onClose, onMove }) {
  if (!row) return null;
  const math = littleLaw(row, state.meanExec, state.headroom);
  const fields = [
    "t_start",
    "t_end",
    "observed_requests",
    "predicted_requests",
    "recommended_warm_instances",
    "ready_instances",
    "cold_starts",
    "avg_latency_s",
    "p95_latency_s",
    "dropped_requests",
    "shortfall_instances",
  ];
  return (
    <aside className="inspector" aria-label="Interval inspector">
      <div className="inspector-head">
        <h2>
          Interval {time(row.t_start)} to {time(row.t_end)}
        </h2>
        <button className="button" type="button" onClick={onClose}>
          Close
        </button>
      </div>
      <dl>
        {fields.map((field) => (
          <div key={field}>
            <dt>{field.replaceAll("_", " ")}</dt>
            <dd>{number(row[field], field.includes("latency") ? 3 : 2)}</dd>
          </div>
        ))}
      </dl>
      <section className="worked-example">
        <h3>Capacity sizing breakdown</h3>
        <p>Forecast rate = {number(math.rate, 3)} req/s.</p>
        <p>
          Little's Law N = ceil({number(math.rate, 3)} x {number(state.meanExec, 3)} s x (1 +{" "}
          {number(state.headroom, 2)})) = <b>{math.calculated} instances</b>.
        </p>
        <p>
          Recommended warm = <b>{row.recommended_warm_instances} instances</b>.{" "}
          {math.difference === 0
            ? "The forecast calculation matches."
            : `Reactive correction changed it by ${math.difference} instances.`}
        </p>
      </section>
      <div className="inspector-nav">
        <button className="button" type="button" onClick={() => onMove(-1)}>
          Previous
        </button>
        <button className="button" type="button" onClick={() => onMove(1)}>
          Next
        </button>
      </div>
    </aside>
  );
}

function Summary({ results, selectedPolicy }) {
  const selected = results[selectedPolicy] || Object.values(results)[0];
  const baseline = results.no_warming?.metrics;
  const metrics = selected?.metrics || {};

  const comparison = (value, key, unit = "", higherIsBetter = false) => {
    if (
      !baseline ||
      value === null ||
      baseline[key] === null ||
      value === undefined ||
      baseline[key] === undefined
    ) {
      return { text: "Add No warming to compare", tone: "" };
    }
    const delta = Number(value) - Number(baseline[key]);
    if (Math.abs(delta) < 0.000001) return { text: "Same as No warming", tone: "" };
    const isGood = higherIsBetter ? delta > 0 : delta < 0;
    const scaled = key.includes("rate") || key === "utilization" ? Math.abs(delta) * 100 : Math.abs(delta);
    return {
      text: `${number(scaled, 2)}${unit} ${delta < 0 ? "lower" : "higher"} than No warming`,
      tone: isGood ? "good" : "bad",
    };
  };

  const shortCount = (selected?.capacity_plan || []).filter(
    (row) => row.shortfall_instances > 0,
  ).length;
  const busyS = Number(metrics.busy_instance_seconds || 0);
  const idleS = Number(metrics.idle_warm_instance_seconds || 0);
  const initS = Number(metrics.init_instance_seconds || 0);
  const totalS = Math.max(busyS + idleS + initS, 0.000001);

  const coldCmp = comparison(metrics.cold_start_rate, "cold_start_rate", " pts", false);
  const p95Cmp = comparison(metrics.p95_latency_s, "p95_latency_s", " s", false);
  const utilCmp = comparison(metrics.utilization, "utilization", " pts", true);

  return (
    <div className="tab-content">
      <div className="metric-grid">
        <MetricTile
          title="Cold start rate"
          value={percent(metrics.cold_start_rate)}
          compare={coldCmp.text}
          tone={coldCmp.tone}
        />
        <MetricTile
          title="p95 latency"
          value={seconds(metrics.p95_latency_s)}
          compare={p95Cmp.text}
          tone={p95Cmp.tone}
        />
        <MetricTile
          title="Utilization"
          value={percent(metrics.utilization)}
          compare={utilCmp.text}
          tone={utilCmp.tone}
        />
        <MetricTile
          title="Peak recommended warm"
          value={number(selected?.summary?.peak_recommended_warm, 0)}
          unit="instances"
          compare={`Average ${number(selected?.summary?.average_recommended_warm, 1)} instances`}
          tone="key"
        />
      </div>

      <div className="summary-split">
        <section className="card">
          <div className="card-head">
            <h2>Findings</h2>
            <span className="chip">{strategyLabel(selectedPolicy)}</span>
          </div>
          <ul className="findings-grid">
            <li>
              <i className="dot key" />
              <span>
                Served {number(metrics.n_requests, 0)} requests with{" "}
                <b>{number(metrics.cold_start_count, 0)}</b> cold starts.
              </span>
            </li>
            <li>
              <i className={`dot ${shortCount > 0 ? "bad" : "good"}`} />
              <span>
                <b>{shortCount}</b> intervals had a capacity shortfall.
              </span>
            </li>
            <li>
              <i className={`dot ${Number(metrics.dropped_rate || 0) > 0 ? "bad" : "good"}`} />
              <span>
                Dropped requests: <b>{number(metrics.n_dropped, 0)}</b> (
                {percent(metrics.dropped_rate)}).
              </span>
            </li>
            {baseline && (
              <li>
                <i
                  className={`dot ${
                    Number(metrics.cold_start_rate) < Number(baseline.cold_start_rate)
                      ? "good"
                      : "bad"
                  }`}
                />
                <span>
                  {Number(metrics.cold_start_rate) < Number(baseline.cold_start_rate)
                    ? "Cold start rate improved over No warming."
                    : "Cold start rate did not improve over No warming."}
                </span>
              </li>
            )}
          </ul>
        </section>

        <section className="card">
          <div className="card-head">
            <div>
              <h2>Instance-time breakdown</h2>
              <p className="card-sub">Total container time: {number(busyS + idleS + initS, 1)} s</p>
            </div>
          </div>
          <div className="stacked-bar" aria-label="Instance-time breakdown">
            <div className="seg-busy" style={{ width: `${(busyS / totalS) * 100}%` }} />
            <div className="seg-idle" style={{ width: `${(idleS / totalS) * 100}%` }} />
            <div className="seg-init" style={{ width: `${(initS / totalS) * 100}%` }} />
          </div>
          <div className="breakdown-legend">
            <div>
              <span>
                <i className="dot good" /> Busy
              </span>
              <strong>{number(busyS, 1)} s</strong>
            </div>
            <div>
              <span>
                <i className="dot" style={{ background: "#4cb5d6" }} /> Idle warm
              </span>
              <strong>{number(idleS, 1)} s</strong>
            </div>
            <div>
              <span>
                <i className="dot key" /> Initializing
              </span>
              <strong>{number(initS, 1)} s</strong>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}

function Compare({ results }) {
  const rows = Object.entries(results).map(([name, value]) => ({
    name,
    label: strategyLabel(name),
    cold_pct:
      value.metrics?.cold_start_rate !== null && value.metrics?.cold_start_rate !== undefined
        ? Number(value.metrics.cold_start_rate) * 100
        : 0,
    ...value.metrics,
  }));

  const fields = [
    ["cold_start_count", "Cold starts", false, true],
    ["cold_start_rate", "Cold start rate", true, true],
    ["mean_latency_s", "Mean latency (s)", false, true],
    ["p95_latency_s", "p95 latency (s)", false, true],
    ["p99_latency_s", "p99 latency (s)", false, true],
    ["utilization", "Utilization", true, false],
    ["dropped_rate", "Dropped rate", true, true],
  ];

  const causalRows = rows.filter((row) => row.name !== "oracle");
  const bestByField = Object.fromEntries(
    fields.map(([key, , , lowerIsBetter]) => {
      const nums = causalRows
        .map((row) => row[key])
        .filter((val) => val !== null && val !== undefined && Number.isFinite(Number(val)))
        .map(Number);
      if (!nums.length) return [key, null];
      return [key, lowerIsBetter ? Math.min(...nums) : Math.max(...nums)];
    }),
  );

  return (
    <div className="tab-content">
      <section className="card">
        <div className="card-head">
          <div>
            <h2>Strategy comparison</h2>
            <p className="card-sub">
              Best causal strategy per column is highlighted in green; Oracle is an unattainable bound.
            </p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Strategy</th>
                {fields.map(([, label]) => (
                  <th key={label}>{label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.name}>
                  <th>
                    <span className="strategy-cell">
                      <i className="swatch" style={{ background: strategyColor(row.name) }} />
                      {row.label}
                    </span>
                  </th>
                  {fields.map(([field, , isPercent]) => {
                    const val = row[field];
                    const best = bestByField[field];
                    const isBest =
                      row.name !== "oracle" &&
                      best !== null &&
                      val !== null &&
                      val !== undefined &&
                      Math.abs(Number(val) - best) <= 1e-9;
                    const text = isPercent
                      ? percent(val)
                      : field === "cold_start_count"
                        ? number(val, 0)
                        : number(val, 3);
                    return (
                      <td className={isBest ? "best-value" : ""} key={field}>
                        {text}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="compare-charts">
        <ChartCard title="Cold start rate by strategy (%)" subtitle="Lower is better">
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 28 }}>
              <CartesianGrid stroke="#23303d" vertical={false} />
              <XAxis
                dataKey="label"
                stroke="#687786"
                fontSize={11}
                height={56}
                interval={0}
                angle={-20}
                textAnchor="end"
              />
              <YAxis stroke="#687786" fontSize={11} width={42} />
              <Tooltip content={<TooltipBox labelFormatter={(v) => String(v)} />} />
              <Bar dataKey="cold_pct" name="Cold start rate (%)" radius={[2, 2, 0, 0]}>
                {rows.map((row) => (
                  <Cell key={row.name} fill={strategyColor(row.name)} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>

        <ChartCard title="p95 latency by strategy (s)" subtitle="Lower is better">
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 28 }}>
              <CartesianGrid stroke="#23303d" vertical={false} />
              <XAxis
                dataKey="label"
                stroke="#687786"
                fontSize={11}
                height={56}
                interval={0}
                angle={-20}
                textAnchor="end"
              />
              <YAxis stroke="#687786" fontSize={11} width={42} />
              <Tooltip content={<TooltipBox labelFormatter={(v) => String(v)} />} />
              <Bar dataKey="p95_latency_s" name="p95 latency (s)" radius={[2, 2, 0, 0]}>
                {rows.map((row) => (
                  <Cell key={row.name} fill={strategyColor(row.name)} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>
      </div>
    </div>
  );
}

function CapacityPlan({ results, selectedPolicy, state, onPin }) {
  const [onlyShort, setOnlyShort] = useState(false);
  const [onlyCold, setOnlyCold] = useState(false);
  const [page, setPage] = useState(0);
  const rows = (results[selectedPolicy]?.capacity_plan || []).map((row) =>
    normalizePlan(row, state.meanExec),
  );
  const filtered = rows.filter(
    (row) => (!onlyShort || row.shortfall_instances > 0) && (!onlyCold || row.cold_starts > 0),
  );
  const pageSize = 40;
  const visible = filtered.slice(page * pageSize, page * pageSize + pageSize);

  const download = () => {
    const keys = [
      "t_start",
      "t_end",
      "observed_requests",
      "predicted_requests",
      "recommended_warm_instances",
      "ready_instances",
      "cold_starts",
      "avg_latency_s",
      "p95_latency_s",
      "shortfall_instances",
    ];
    const csv = [
      keys.join(","),
      ...filtered.map((row) => keys.map((key) => row[key] ?? "").join(",")),
    ].join("\n");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    link.download = `capacity_plan_${selectedPolicy}.csv`;
    link.click();
    URL.revokeObjectURL(link.href);
  };

  const startRow = filtered.length ? page * pageSize + 1 : 0;
  const endRow = Math.min(filtered.length, (page + 1) * pageSize);

  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>Capacity plan</h2>
          <p className="card-sub">Click any row to open the interval sizing inspector</p>
        </div>
        <div className="toolbar">
          <label className="check-filter">
            <input
              type="checkbox"
              checked={onlyShort}
              onChange={(event) => {
                setOnlyShort(event.target.checked);
                setPage(0);
              }}
            />
            Shortfall only
          </label>
          <label className="check-filter">
            <input
              type="checkbox"
              checked={onlyCold}
              onChange={(event) => {
                setOnlyCold(event.target.checked);
                setPage(0);
              }}
            />
            Cold starts only
          </label>
          <button className="button" type="button" onClick={download}>
            Download CSV
          </button>
          <button className="button" type="button" onClick={() => window.print()}>
            Print report
          </button>
        </div>
      </div>

      <div className="table-scroll">
        <table className="data-table plan-table">
          <thead>
            <tr>
              <th>Interval</th>
              <th>Requests</th>
              <th>Predicted</th>
              <th>Recommended</th>
              <th>Ready</th>
              <th>Cold starts</th>
              <th>Avg latency</th>
              <th>p95 latency</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {visible.map((row) => (
              <tr
                tabIndex="0"
                key={row.t_start}
                onClick={() => onPin(row)}
                onKeyDown={(event) => event.key === "Enter" && onPin(row)}
              >
                <td>
                  {time(row.t_start)} to {time(row.t_end)}
                </td>
                <td>{number(row.observed_requests, 0)}</td>
                <td>{number(row.predicted_requests, 0)}</td>
                <td>{number(row.recommended_warm_instances, 0)}</td>
                <td>{number(row.ready_instances, 0)}</td>
                <td>{number(row.cold_starts, 0)}</td>
                <td>{seconds(row.avg_latency_s)}</td>
                <td>{seconds(row.p95_latency_s)}</td>
                <td
                  className={
                    row.status === "Short" ? "bad-text" : row.status === "OK" ? "good-text" : ""
                  }
                >
                  {row.status}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="pager">
        <span>
          Showing {startRow}-{endRow} of {filtered.length} intervals
        </span>
        <button
          className="button"
          type="button"
          disabled={page === 0}
          onClick={() => setPage((value) => value - 1)}
        >
          Previous
        </button>
        <button
          className="button"
          type="button"
          disabled={(page + 1) * pageSize >= filtered.length}
          onClick={() => setPage((value) => value + 1)}
        >
          Next
        </button>
      </div>
    </section>
  );
}

function formatCI(interval, formatter) {
  if (interval?.estimate === null || interval?.estimate === undefined) return "Unavailable";
  return `${formatter(interval.estimate)} [${formatter(interval.ci_low)}, ${formatter(interval.ci_high)}]`;
}

function Trust({ results, selectedPolicy, scenario, benchmarkSummary, benchmarkError }) {
  const [copied, setCopied] = useState(false);
  const selected = results[selectedPolicy] || Object.values(results)[0];
  const plan = selected?.capacity_plan || [];
  const chartData = plan.map((row) => {
    const predicted = row.predicted_requests ?? null;
    const q90 = row.predicted_q90_requests ?? null;
    return {
      ...row,
      time: row.t_start,
      actual: row.observed_requests,
      predicted,
      q90_spread: predicted === null || q90 === null ? null : Math.max(0, q90 - predicted),
    };
  });
  const comparisons = (benchmarkSummary?.comparisons || []).filter(
    (item) => item.scenario === scenario && item.baseline === "no_warming",
  );
  const assumptions = selected?.assumption_set || {};
  const summary = selected?.summary || {};
  const assumptionsJson = JSON.stringify(assumptions, null, 2);

  const copyJson = async () => {
    try {
      await navigator.clipboard.writeText(assumptionsJson);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="tab-content">
      <section className="card trust-card">
        <div className="card-head">
          <div>
            <h2>Trust and calibration</h2>
            <p className="card-sub">Simulated estimates; not production telemetry.</p>
          </div>
          <span className="simulated-badge">SIMULATED</span>
        </div>
        <div className="trust-metrics">
          <div>
            <span>Active forecaster</span>
            <strong>{selected?.active_forecaster || "None (policy does not forecast)"}</strong>
          </div>
          <div>
            <span>q90 coverage</span>
            <strong>{percent(summary.forecast_q90_coverage)}</strong>
            <small>
              {summary.forecast_q90_windows || 0} forecast windows |{" "}
              {summary.forecast_q90_method || "No forecast available"}
            </small>
          </div>
        </div>
        <p className="chart-caption">
          Coverage is the observed fraction of forecast windows whose request count did not exceed
          the predicted q90. The Poisson-based quantile is an assumption-driven diagnostic, not a
          calibrated guarantee.
        </p>
      </section>

      <ChartCard
        title="Forecast versus actual with q90 band"
        legend={
          <>
            <span>
              <i style={{ background: "#4cb5d6" }} /> Actual
            </span>
            <span>
              <i className="dashed" style={{ color: "#f0a23b" }} /> Forecast
            </span>
            <span>
              <i style={{ background: "#e5645f" }} /> Predicted q90
            </span>
          </>
        }
      >
        {chartData.length ? (
          <ResponsiveContainer width="100%" height={290}>
            <ComposedChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
              <CartesianGrid stroke="#23303d" vertical={false} />
              <XAxis dataKey="time" tickFormatter={time} stroke="#687786" fontSize={11} />
              <YAxis stroke="#687786" width={48} fontSize={11} />
              <Tooltip content={<TooltipBox />} />
              <Area
                dataKey="predicted"
                name="Forecast lower edge"
                stackId="q90-band"
                stroke="none"
                fill="#4cb5d6"
                fillOpacity={0}
                connectNulls={false}
              />
              <Area
                dataKey="q90_spread"
                name="q90 band"
                stackId="q90-band"
                stroke="none"
                fill="#f0a23b"
                fillOpacity={0.22}
                connectNulls={false}
              />
              <Line
                type="monotone"
                dataKey="actual"
                name="Actual requests"
                stroke="#4cb5d6"
                strokeWidth={1.75}
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="predicted"
                name="Forecast"
                stroke="#f0a23b"
                strokeWidth={1.75}
                strokeDasharray="5 4"
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="predicted_q90_requests"
                name="Predicted q90"
                stroke="#e5645f"
                dot={false}
              />
              <Brush dataKey="time" height={20} stroke="#f0a23b" fill="#0b1015" tickFormatter={time} />
            </ComposedChart>
          </ResponsiveContainer>
        ) : (
          <p className="chart-caption">No forecast intervals are available for this policy.</p>
        )}
      </ChartCard>

      <section className="card">
        <div className="card-head">
          <div>
            <h2>Gap closed with 95% confidence intervals</h2>
            <p className="card-sub">
              Paired benchmark-v2 estimates; positive values favor the candidate.
            </p>
          </div>
        </div>
        {benchmarkError ? (
          <p className="notice-box">{benchmarkError}</p>
        ) : comparisons.length ? (
          <div className="table-scroll">
            <table className="data-table trust-table">
              <thead>
                <tr>
                  <th>Candidate vs no warming</th>
                  <th>Cold-start gap closed</th>
                  <th>Verdict</th>
                  <th>p99 latency gap closed</th>
                  <th>Verdict</th>
                  <th>Clusters</th>
                </tr>
              </thead>
              <tbody>
                {comparisons.map((item) => (
                  <tr key={`${item.scenario}-${item.candidate}-${item.baseline}`}>
                    <th>{strategyLabel(item.candidate)}</th>
                    <td>{formatCI(item.cold_start_gap_closed, percent)}</td>
                    <td>{item.cold_start_gap_closed_verdict}</td>
                    <td>{formatCI(item.p99_latency_gap_closed, percent)}</td>
                    <td>{item.p99_latency_gap_closed_verdict}</td>
                    <td>{item.n_clusters}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="chart-caption">
            No benchmark-v2 summary for this scenario. Generate it with{" "}
            <code>python -m experiments.run_benchmark_v2</code>.
          </p>
        )}
      </section>

      <section className="card">
        <div className="card-head">
          <h2>Assumption set used for this run</h2>
          <button className="button" type="button" onClick={copyJson}>
            {copied ? "Copied" : "Copy JSON"}
          </button>
        </div>
        <details className="assumption-details">
          <summary>Show configuration and modeling assumptions</summary>
          <pre className="assumption-json">{assumptionsJson}</pre>
        </details>
      </section>
    </div>
  );
}

export default function Dashboard() {
  const [state, setState] = useState(() => ({ ...defaults, ...readUrlState() }));
  const [scenarios, setScenarios] = useState([]);
  const [policies, setPolicies] = useState([]);
  const [results, setResults] = useState(null);
  const [selectedPolicy, setSelectedPolicy] = useState("wl_full");
  const [tab, setTab] = useState("Timeline");
  const [pinned, setPinned] = useState(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState(() => loadHistory());
  const [benchmarkSummary, setBenchmarkSummary] = useState(null);
  const [benchmarkError, setBenchmarkError] = useState("");
  const controller = useRef(null);

  useEffect(() => {
    const ctrl = new AbortController();
    Promise.all([getScenarios(ctrl.signal), getPolicies(ctrl.signal)])
      .then(([scenarioData, policyData]) => {
        setScenarios(scenarioData.scenarios || []);
        setPolicies((policyData.policies || []).map((item) => item.name));
        setState((current) => ({
          ...current,
          scenario: scenarioData.scenarios?.some((item) => item.name === current.scenario)
            ? current.scenario
            : scenarioData.scenarios?.some((item) => item.name === "scheduled_bursts")
              ? "scheduled_bursts"
              : "extreme",
        }));
      })
      .catch((requestError) => {
        if (requestError.message !== "Request cancelled.") setError(requestError.message);
      });
    return () => ctrl.abort();
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    getBenchmarkSummary(ctrl.signal)
      .then(setBenchmarkSummary)
      .catch((requestError) => {
        if (requestError.message !== "Request cancelled.") {
          setBenchmarkError(requestError.message);
        }
      });
    return () => ctrl.abort();
  }, []);

  useEffect(() => {
    writeUrlState(state);
  }, [state]);

  const run = async () => {
    if (!state.policies.length) {
      setError("Select at least one strategy.");
      return;
    }
    controller.current = new AbortController();
    setRunning(true);
    setError("");
    try {
      const data = await postCompare(
        requestPayload(state, state.policies),
        controller.current.signal,
      );
      setResults(data.results);
      setSelectedPolicy(data.results.wl_full ? "wl_full" : state.policies[0]);
      setPinned(null);
      const item = {
        id: Date.now(),
        timestamp: new Date().toISOString(),
        state,
        metrics: Object.fromEntries(
          Object.entries(data.results).map(([key, value]) => [key, value.metrics]),
        ),
      };
      setHistory(saveHistory(item));
    } catch (requestError) {
      if (requestError.message !== "Request cancelled.") setError(requestError.message);
    } finally {
      setRunning(false);
    }
  };

  useEffect(() => {
    const handler = (event) => {
      if (event.key === "r" && !["INPUT", "SELECT"].includes(document.activeElement?.tagName)) {
        run();
      }
      if (event.key >= "1" && event.key <= String(TAB_NAMES.length)) {
        setTab(TAB_NAMES[Number(event.key) - 1]);
      }
      if (event.key === "Escape") setPinned(null);
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  });

  const selected = results?.[selectedPolicy] || (results ? Object.values(results)[0] : null);
  const plan = useMemo(
    () => (selected?.capacity_plan || []).map((row) => normalizePlan(row, state.meanExec)),
    [selected, state.meanExec],
  );
  const movePinned = (direction) => {
    const index = plan.findIndex((row) => row.t_start === pinned?.t_start);
    setPinned(plan[Math.max(0, Math.min(plan.length - 1, index + direction))]);
  };

  return (
    <>
      <section className="workspace-heading">
        <div>
          <p className="eyebrow">Analysis workbench</p>
          <h1>Serverless concurrency simulator</h1>
          <p>
            Replay identical arrival traces against competing warm-capacity policies and inspect
            cold starts, latency, and container utilization.
          </p>
        </div>
        <span className={`workspace-status ${running ? "is-running" : ""}`}>
          <i /> {running ? "RUNNING" : results ? "RESULTS READY" : "READY FOR INPUT"}
        </span>
      </section>

      <div className="workbench">
        <Controls
          state={state}
          setState={setState}
          scenarios={scenarios}
          policies={policies}
          onRun={run}
          onCancel={() => controller.current?.abort()}
          running={running}
          error={error}
        />

        <main className="results-shell">
          {running && <div className="loading-line" aria-hidden="true" />}

          {!results ? (
            <section className="card empty-state">
              <div className="empty-head">
                <div>
                  <h2>Configure and run a simulation</h2>
                  <p>
                    Choose a traffic scenario and policies in the left panel, then launch a run to
                    compare interval timelines, latency percentiles, and capacity plans.
                  </p>
                </div>
                <button
                  className="button primary-button compact"
                  type="button"
                  onClick={run}
                  disabled={running || !state.policies.length}
                >
                  {running ? "Running..." : "Run selected policies"}
                </button>
              </div>
              <div className="pipeline">
                <div className="pipe-step">
                  <b>01 TRAFFIC</b>
                  <h3>NHPP arrivals</h3>
                  <p>Lewis-Shedler thinning generates reproducible seeded request arrivals.</p>
                </div>
                <div className="pipe-step">
                  <b>02 SIMULATION</b>
                  <h3>Container lifecycle</h3>
                  <p>Models cold initialization, idle warm reuse, eviction, and queueing.</p>
                </div>
                <div className="pipe-step">
                  <b>03 SIZING</b>
                  <h3>Causal forecasting</h3>
                  <p>Predicts demand from completed windows using Little's Law or quantiles.</p>
                </div>
                <div className="pipe-step">
                  <b>04 COMPARE</b>
                  <h3>Paired evaluation</h3>
                  <p>Inspect cold starts, p95/p99 latency, and utilization on identical traces.</p>
                </div>
              </div>
            </section>
          ) : (
            <>
              <div className="run-head">
                <div>
                  <h2 className="run-title">{LABELS[state.scenario] || state.scenario}</h2>
                  <div className="chip-row">
                    <span className="chip chip-accent">SIMULATED</span>
                    <span className="chip">{durationLabel(state.duration)}</span>
                    <span className="chip">seed {state.seed}</span>
                    <span className="chip">idle timeout {state.idleTimeout} s</span>
                    <span className="chip">{state.policies.length} strategies</span>
                  </div>
                </div>
                <label className="strategy-switcher">
                  Inspect strategy
                  <select
                    value={selectedPolicy}
                    onChange={(event) => setSelectedPolicy(event.target.value)}
                  >
                    {Object.keys(results).map((name) => (
                      <option value={name} key={name}>
                        {strategyLabel(name)}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <div className="tab-list" role="tablist">
                {TAB_NAMES.map((name) => (
                  <button
                    className={`tab ${tab === name ? "active" : ""}`}
                    role="tab"
                    aria-selected={tab === name}
                    key={name}
                    onClick={() => setTab(name)}
                  >
                    {name}
                  </button>
                ))}
              </div>

              <div aria-live="polite" className="sr-only">
                {running ? "Simulation running" : ""}
              </div>

              <ErrorBoundary>
                {tab === "Timeline" && <Timeline plan={plan} onPin={setPinned} />}
                {tab === "Summary" && (
                  <Summary results={results} selectedPolicy={selectedPolicy} />
                )}
                {tab === "Compare" && <Compare results={results} />}
                {tab === "Capacity plan" && (
                  <CapacityPlan
                    results={results}
                    selectedPolicy={selectedPolicy}
                    state={state}
                    onPin={setPinned}
                  />
                )}
                {tab === "Trust" && (
                  <Trust
                    results={results}
                    selectedPolicy={selectedPolicy}
                    scenario={state.scenario}
                    benchmarkSummary={benchmarkSummary}
                    benchmarkError={benchmarkError}
                  />
                )}
              </ErrorBoundary>
            </>
          )}
        </main>
      </div>

      {history.length > 0 && (
        <section className="history-strip">
          <span>Saved local run history: {history.length} runs</span>
          <button
            className="button"
            type="button"
            onClick={() => {
              clearHistory();
              setHistory([]);
            }}
          >
            Clear history
          </button>
        </section>
      )}

      {pinned && (
        <Inspector
          row={pinned}
          state={state}
          onClose={() => setPinned(null)}
          onMove={movePinned}
        />
      )}
    </>
  );
}
