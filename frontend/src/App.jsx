import React from "react";
import { BrowserRouter, Routes, Route, NavLink, Link } from "react-router-dom";
import Dashboard from "./pages/Dashboard";
import ExperimentSummary from "./pages/ExperimentSummary";
import Privacy from "./pages/Privacy";
import Terms from "./pages/Terms";
import NotFound from "./pages/NotFound";
import Method from "./pages/Method";

function BrandMark() {
  return (
    <svg className="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" fill="#f0a23b" rx="4" />
      <rect x="6" y="19" width="5" height="7" fill="#080c10" />
      <rect x="13.5" y="13" width="5" height="13" fill="#080c10" />
      <rect x="21" y="6" width="5" height="20" fill="#080c10" />
    </svg>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <header className="site-header">
        <div className="header-inner">
          <Link to="/" className="brand">
            <BrandMark />
            <span>
              WarmLambda <b>AI</b>
            </span>
          </Link>
          <nav className="site-nav" aria-label="Primary navigation">
            <NavLink to="/" end>
              Simulator
            </NavLink>
            <NavLink to="/experiment-results">Experiments</NavLink>
            <NavLink to="/method">Method</NavLink>
          </nav>
          <span className="sim-note">
            <i />
            Simulated estimates, not real AWS measurements
          </span>
        </div>
      </header>

      <main className="main-content">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/experiment-results" element={<ExperimentSummary />} />
          <Route path="/method" element={<Method />} />
          <Route path="/privacy" element={<Privacy />} />
          <Route path="/terms" element={<Terms />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>

      <footer className="site-footer">
        <div className="footer-inner">
          <div className="footer-links">
            <Link to="/privacy">Privacy Policy</Link>
            <Link to="/terms">Terms and Conditions</Link>
          </div>
          <span>WarmLambda AI | Academic serverless capacity simulation</span>
        </div>
      </footer>
    </BrowserRouter>
  );
}
