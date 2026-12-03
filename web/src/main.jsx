import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { runCompute } from "./computeClient";

if (import.meta.env.DEV || import.meta.env.VITE_TEST_HOOKS === "true") {
  const pending = new Map();
  const workers = {
    "InvertedPendulum-v5": new Worker(new URL("./mujoco.worker.js", import.meta.url), { type: "module" }),
    "Pendulum-v1": new Worker(new URL("./pendulum.worker.js", import.meta.url), { type: "module" }),
  };
  let id = 0;
  for (const worker of Object.values(workers)) {
    worker.onmessage = ({ data }) => {
      const item = pending.get(data.id);
      if (!item) return;
      pending.delete(data.id);
      data.error ? item.reject(Error(data.error)) : item.resolve(data.result);
    };
    worker.onerror = (event) => {
      for (const item of pending.values()) item.reject(Error(event.message || "Worker failed"));
      pending.clear();
    };
  }
  window.__mujocoTest = {
    simulate: (op, payload = {}, environment = "InvertedPendulum-v5") =>
      new Promise((resolve, reject) => {
        const requestId = ++id;
        pending.set(requestId, { resolve, reject });
        workers[environment].postMessage({ id: requestId, op, ...payload });
      }),
  };
  window.__computeTest = runCompute;
}
createRoot(document.getElementById("root")).render(<App />);
