import React from "react";

const steps = [
  ["Traffic generator", "A non-homogeneous Poisson process samples arrivals from a scenario rate function using Lewis-Shedler thinning."],
  ["Discrete-event simulator", "Requests move through initializing, idle, and busy instance states with concurrency limits and queue timeouts."],
  ["Forecaster", "A causal estimator predicts upcoming arrival rates using completed interval counts only. No future arrivals enter a decision."],
  ["Little's Law & quantile sizing", "Target instances are sized from predicted arrival rate, mean execution time, and either headroom or a Poisson overflow bound."],
  ["Reactive correction", "The hybrid full policy takes the maximum of proactive forecast capacity and instantaneous busy plus queued load."],
];

export default function Method() {
  return (
    <section className="document-page">
      <div className="page-head">
        <p className="eyebrow">Method</p>
        <h1>How the simulator works</h1>
        <p className="lede">
          This overview describes the implemented discrete-event simulation path and its explicit modeling assumptions.
        </p>
      </div>

      <div className="method-list">
        {steps.map(([title, body], index) => (
          <article className="method-step" key={title}>
            <span className="step-number">{String(index + 1).padStart(2, "0")}</span>
            <div>
              <h2>{title}</h2>
              <p>{body}</p>
            </div>
          </article>
        ))}
      </div>

      <section className="card">
        <h2>Assumptions and limitations</h2>
        <ul className="plain-list">
          <li>
            One invocation runs per instance at a time by default (
            <code>concurrency_per_instance = 1</code>).
          </li>
          <li>Cold-start initialization latency is fixed by the simulation configuration.</li>
          <li>Known seasonal periods are passed explicitly for seasonal benchmark configurations.</li>
          <li>Oracle uses future trace arrivals and instant provisioning strictly as an unattainable upper bound.</li>
          <li>Synthetic traffic experiments do not establish production performance guarantees.</li>
        </ul>
      </section>
    </section>
  );
}
