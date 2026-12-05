import React from "react";
import { Link } from "react-router-dom";

export default function NotFound() {
  return (
    <div className="text-page">
      <p className="eyebrow">404</p>
      <h1>Page not found</h1>
      <p>The requested route does not exist in this application.</p>
      <Link to="/" className="button">
        Back to simulator
      </Link>
    </div>
  );
}
