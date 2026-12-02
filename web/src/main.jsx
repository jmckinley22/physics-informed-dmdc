import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App";

if (import.meta.env.DEV || import.meta.env.VITE_TEST_HOOKS === "true") {
  const worker = new Worker(new URL("./mujoco.worker.js", import.meta.url), {
      type: "module",
    }),
    pending = new Map();
  let id = 0;
  worker.onmessage = ({ data }) => {
    const item = pending.get(data.id);
    if (!item) return;
    pending.delete(data.id);
    data.error ? item.reject(Error(data.error)) : item.resolve(data.result);
  };
  worker.onerror = (event) => {
    for (const item of pending.values())
      item.reject(Error(event.message || "Worker failed"));
    pending.clear();
  };
  window.__mujocoTest = {
    simulate: (op, payload = {}) =>
      new Promise((resolve, reject) => {
        const requestId = ++id;
        pending.set(requestId, { resolve, reject });
        worker.postMessage({ id: requestId, op, ...payload });
      }),
  };
}
createRoot(document.getElementById("root")).render(<App />);
