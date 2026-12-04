let worker;
let nextId = 0;
const pending = new Map();

function ensureWorker() {
  if (worker) return worker;
  worker = new Worker(new URL("./compute.worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => {
    const task = pending.get(data.id);
    if (!task) return;
    pending.delete(data.id);
    if (data.runtimeUnavailable) {
      worker?.terminate();
      worker = null;
      for (const task of pending.values()) task.reject(Error(data.error));
      pending.clear();
    }
    data.ok ? task.resolve(data.result) : task.reject(Error(data.error));
  };
  worker.onerror = (event) => {
    const failed = worker;
    worker = null;
    failed?.terminate();
    for (const task of pending.values()) task.reject(Error(event.message || "Compute worker failed"));
    pending.clear();
  };
  return worker;
}

/** Keep Pyodide warm and serialize the project's existing NumPy/SciPy routines. */
export function runCompute(op, input) {
  return new Promise((resolve, reject) => {
    const id = ++nextId;
    pending.set(id, { resolve, reject });
    try { ensureWorker().postMessage({ id, op, input }); }
    catch (error) { pending.delete(id); reject(error); }
  });
}
