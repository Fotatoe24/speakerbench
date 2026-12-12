import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App.jsx";

// SpeakerBench was originally built as a Claude.ai artifact, where
// `window.storage` is a built-in key/value API. That API doesn't exist
// outside Claude.ai, so this polyfill backs it with localStorage instead.
// The component code itself needs no changes.
window.storage = {
  async get(key) {
    const raw = localStorage.getItem(key);
    if (raw === null) {
      throw new Error(`Key "${key}" not found`);
    }
    return { key, value: raw, shared: false };
  },
  async set(key, value) {
    localStorage.setItem(key, value);
    return { key, value, shared: false };
  },
  async delete(key) {
    localStorage.removeItem(key);
    return { key, deleted: true, shared: false };
  },
  async list(prefix = "") {
    const keys = Object.keys(localStorage).filter((k) => k.startsWith(prefix));
    return { keys, prefix, shared: false };
  },
};

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
