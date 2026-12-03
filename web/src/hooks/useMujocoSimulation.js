import { useCallback, useEffect, useRef, useState } from "react";

const CONTROL_DT = 0.04;

export function useMujocoSimulation() {
  const worker = useRef(null),
    pending = useRef(new Map()),
    requestId = useRef(0);
  const runId = useRef(0),
    timer = useRef(null),
    busy = useRef(false),
    stepPending = useRef(false),
    pauseRequested = useRef(false);
  const initialized = useRef(false),
    mounted = useRef(true),
    actionRef = useRef(0),
    learnedGain = useRef(null);
  const historyRef = useRef([]),
    disturbanceRef = useRef(0),
    stepRef = useRef(0),
    stateRef = useRef(null);
  const metricsRef = useRef({
    angleSquaredSum: 0,
    stateCost: 0,
    controlEffort: 0,
    samples: 0,
    maxAbsAngle: 0,
    disturbanceCount: 0,
    saturationCount: 0,
    recoveries: 0,
    recoveryTimes: [],
    disturbedAt: null,
  });
  const [status, setStatus] = useState("idle"),
    [message, setMessage] = useState(
      "Ready · choose a mode and start when ready",
    );
  const [state, setState] = useState(null),
    [history, setHistory] = useState([]),
    [step, setStep] = useState(0);
  const [action, setActionState] = useState(0),
    [mode, setModeState] = useState("stabilized");
  const [controller, setController] = useState("reference"),
    [speed, setSpeed] = useState(1);
  const [traceSeconds, setTraceSeconds] = useState(30),
    [metrics, setMetrics] = useState(metricsRef.current),
    [disturbanceMagnitude, setDisturbanceMagnitude] = useState(25),
    [sensorNoise, setSensorNoise] = useState(0);
  const traceSecondsRef = useRef(traceSeconds);
  traceSecondsRef.current = traceSeconds;
  const [thresholdCrossings, setThresholdCrossings] = useState(0);
  const speedRef = useRef(speed);
  const lastRender = useRef(0);
  speedRef.current = speed;
  const setAction = useCallback((value) => {
    actionRef.current = value;
    setActionState(value);
  }, []);

  const request = useCallback(
    (op, payload = {}) =>
      new Promise((resolve, reject) => {
        if (!worker.current) {
          const w = new Worker(
            new URL("../mujoco.worker.js", import.meta.url),
            { type: "module" },
          );
          w.onmessage = ({ data }) => {
            const task = pending.current.get(data.id);
            if (!task) return;
            pending.current.delete(data.id);
            data.error
              ? task.reject(Error(data.error))
              : task.resolve(data.result);
          };
          w.onerror = (event) => {
            w.terminate();
            if (worker.current === w) worker.current = null;
            initialized.current = false;
            stepPending.current = false;
            for (const task of pending.current.values())
              task.reject(Error(event.message || "Simulation worker failed"));
            pending.current.clear();
            setStatus("error");
            setMessage(
              "Simulation worker failed. Reload the page to try again.",
            );
          };
          worker.current = w;
        }
        const id = ++requestId.current;
        pending.current.set(id, { resolve, reject });
        try {
          worker.current.postMessage({ id, op, ...payload });
        } catch (error) {
          pending.current.delete(id);
          reject(error);
        }
      }),
    [],
  );

  const clearMetrics = useCallback(() => {
    const next = {
      angleSquaredSum: 0,
      stateCost: 0,
      controlEffort: 0,
      samples: 0,
      maxAbsAngle: 0,
      disturbanceCount: 0,
      saturationCount: 0,
      recoveries: 0,
      recoveryTimes: [],
      disturbedAt: null,
    };
    metricsRef.current = next;
    setMetrics(next);
    setThresholdCrossings(0);
    disturbanceRef.current = 0;
  }, []);
  const ensureInitialized = useCallback(async () => {
    if (initialized.current) return null;
    const info = await request("init");
    initialized.current = true;
    return info;
  }, [request]);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      runId.current++;
      clearTimeout(timer.current);
      worker.current?.terminate();
      for (const task of pending.current.values())
        task.reject(Error("Simulation stopped"));
      pending.current.clear();
    };
  }, []);

  const start = useCallback(async () => {
    if (
      busy.current ||
      ["running", "initializing", "resetting", "terminated", "error"].includes(
        status,
      )
    )
      return;
    busy.current = true;
    const thisRun = ++runId.current;
    setStatus(initialized.current ? "running" : "initializing");
    setMessage(
      initialized.current
        ? "Running simulation"
        : "Loading MuJoCo and designing the reference LQR in this browser…",
    );
    try {
      const info = await ensureInitialized();
      if (!mounted.current || runId.current !== thisRun) return;
      if (info) {
        stateRef.current = info.state;
        stepRef.current = 0;
        setState(info.state);
        historyRef.current = [{ state: info.state, time: 0 }];
        setHistory(historyRef.current);
      }
      setStatus("running");
      setMessage(
        mode === "research"
          ? "Research mode · original Gymnasium protocol"
          : mode === "free"
            ? "Free mode · exploratory dynamics, task threshold disabled"
            : controller === "reference"
              ? "Stabilized mode · physics-reference LQR feedback"
              : controller === "learned"
                ? "Stabilized mode · learned DMDc LQR feedback on MuJoCo"
                : controller === "nonlinear"
                  ? "Stabilized mode · nonlinear-regression LQR feedback on MuJoCo"
                  : controller === "structured"
                    ? "Stabilized mode · physics-structured LQR feedback on MuJoCo"
              : "Open-loop comparison · controller off",
      );
      const tick = async () => {
        if (runId.current !== thisRun || !mounted.current) return;
        const currentSpeed = speedRef.current;
        const count = currentSpeed === 2 ? 2 : 1;
        const disturbance = disturbanceRef.current;
        disturbanceRef.current = 0;
        stepPending.current = true;
        const result = await request("advance", {
          count,
          mode,
          controller,
          gain: learnedGain.current?.[controller] ?? null,
          sensor_noise: sensorNoise,
          action: actionRef.current,
          disturbance,
        });
        stepPending.current = false;
        if (runId.current !== thisRun || !mounted.current) return;
        const samples = result.samples || [result];
        for (const sample of samples) {
          stepRef.current = sample.steps;
          stateRef.current = sample.state;
          const angle = sample.state[1];
          if (Number.isFinite(angle)) {
            const m = metricsRef.current;
            m.angleSquaredSum += angle * angle;
            m.samples++;
            m.maxAbsAngle = Math.max(m.maxAbsAngle, Math.abs(angle));
            const x = sample.state;
            m.stateCost += x[0] ** 2 + 100 * x[1] ** 2 + x[2] ** 2 + 10 * x[3] ** 2;
            m.controlEffort += 0.1 * (sample.action || 0) ** 2;
            if (Math.abs(sample.action || 0) >= 3 - 1e-8) m.saturationCount++;
          }
          if (sample.thresholdCrossed) setThresholdCrossings((n) => n + 1);
          if (
            metricsRef.current.disturbedAt !== null &&
            Math.abs(sample.state[0]) < 0.05 &&
            Math.abs(sample.state[1]) < 0.01 &&
            Math.abs(sample.state[2]) < 0.1 &&
            Math.abs(sample.state[3]) < 0.1
          ) {
            const m = metricsRef.current;
            m.recoveries++;
            m.recoveryTimes.push(sample.steps * CONTROL_DT - m.disturbedAt);
            m.disturbedAt = null;
          }
          const sampleTime = sample.steps * CONTROL_DT;
          historyRef.current.push({ state: sample.state, time: sampleTime });
          if (sample.disturbance) {
            const m = metricsRef.current;
            m.disturbanceCount++;
            m.disturbedAt = sampleTime;
          }
        }
        const maxPoints = Math.floor(traceSecondsRef.current / CONTROL_DT) + 1;
        if (historyRef.current.length > maxPoints)
          historyRef.current.splice(0, historyRef.current.length - maxPoints);
        const last = samples.at(-1);
        if (
          performance.now() - lastRender.current >= 80 ||
          last.terminated ||
          last.truncated
        ) {
          setState(last.state);
          setStep(last.steps);
          setHistory([...historyRef.current]);
          setMetrics({
            ...metricsRef.current,
            recoveryTimes: [...metricsRef.current.recoveryTimes],
          });
          lastRender.current = performance.now();
        }
        if (last.terminated || last.truncated) {
          busy.current = false;
          pauseRequested.current = false;
          setState(last.state);
          setStep(last.steps);
          setHistory([...historyRef.current]);
          setMetrics({
            ...metricsRef.current,
            recoveryTimes: [...metricsRef.current.recoveryTimes],
          });
          setStatus("terminated");
          setMessage(
            last.terminated
              ? mode === "research"
                ? `Research episode terminated: ${last.terminationReason}. Final state retained.`
                : `Simulation stopped: ${last.terminationReason}. Final state retained.`
              : "Research episode truncated at 1,000 control steps. Final state retained.",
          );
          setHistory([...historyRef.current]);
          return;
        }
        if (pauseRequested.current) {
          pauseRequested.current = false;
          busy.current = false;
          setStatus("paused");
          setMessage("Paused · state retained");
          setState(last.state);
          setStep(last.steps);
          setHistory([...historyRef.current]);
          setMetrics({
            ...metricsRef.current,
            recoveryTimes: [...metricsRef.current.recoveryTimes],
          });
          return;
        }
        timer.current = setTimeout(tick, 40 / speedRef.current);
      };
      lastRender.current = performance.now();
      await tick();
    } catch (error) {
      stepPending.current = false;
      if (runId.current !== thisRun) return;
      busy.current = false;
      if (mounted.current) {
        setStatus("error");
        setMessage(`Simulation error: ${error.message}`);
      }
    }
  }, [controller, ensureInitialized, mode, request, sensorNoise, status]);
  const pause = useCallback(() => {
    if (!busy.current && status !== "running" && status !== "initializing")
      return;
    clearTimeout(timer.current);
    if (stepPending.current) {
      pauseRequested.current = true;
      setMessage("Pausing after the current MuJoCo step…");
      return;
    }
    runId.current++;
    busy.current = false;
    pauseRequested.current = false;
    setStatus("paused");
    setMessage("Paused · state retained");
    if (stateRef.current) setState(stateRef.current);
    setStep(stepRef.current);
    setHistory([...historyRef.current]);
    setMetrics({
      ...metricsRef.current,
      recoveryTimes: [...metricsRef.current.recoveryTimes],
    });
  }, [status]);
  const toggle = useCallback(() => {
    if (busy.current || status === "running" || status === "initializing")
      pause();
    else void start();
  }, [pause, start, status]);
  const reset = useCallback(async () => {
    runId.current++;
    clearTimeout(timer.current);
    busy.current = false;
    pauseRequested.current = false;
    const thisReset = runId.current;
    setStatus("resetting");
    setMessage("Resetting original environment…");
    clearMetrics();
    try {
      const info = await ensureInitialized();
      if (!mounted.current || runId.current !== thisReset) return;
      const result = await request("reset");
      if (!mounted.current || runId.current !== thisReset) return;
      const initial = result.state || info?.state;
      stateRef.current = initial;
      stepRef.current = 0;
      setState(initial);
      setHistory([{ state: initial, time: 0 }]);
      historyRef.current = [{ state: initial, time: 0 }];
      setStep(0);
      setStatus("idle");
      setMessage("Reset · ready to start");
    } catch (error) {
      if (mounted.current) {
        setStatus("error");
        setMessage(`Reset failed: ${error.message}`);
      }
    }
  }, [clearMetrics, ensureInitialized, request]);
  const selectMode = useCallback(
    (value) => {
      setModeState(value);
      if (initialized.current && status !== "running") void reset();
      else {
        historyRef.current = [];
        setHistory([]);
        setStep(0);
        clearMetrics();
      }
    },
    [clearMetrics, reset, status],
  );
  const disturb = useCallback((magnitude) => {
    disturbanceRef.current += magnitude;
    setMessage(
      `External cart-force pulse queued: ${magnitude > 0 ? "+" : ""}${magnitude} N`,
    );
  }, []);
  const collect = useCallback(async (options) => {
    await ensureInitialized();
    return request("collect", options);
  }, [ensureInitialized, request]);
  const setLearnedGain = useCallback((controllerName, gain, equilibrium = [0, 0, 0, 0], inputEquilibrium = 0) => {
    learnedGain.current = { ...learnedGain.current, [controllerName]: { K: gain, x0: equilibrium, u0: inputEquilibrium } };
  }, []);
  const time = step * CONTROL_DT;
  const rmsAngle = metrics.samples
    ? Math.sqrt(metrics.angleSquaredSum / metrics.samples)
    : 0;
  return {
    status,
    message,
    state,
    history,
    step,
    time,
    action,
    setAction,
    mode,
    setMode: selectMode,
    controller,
    setController,
    speed,
    setSpeed,
    traceSeconds,
    setTraceSeconds,
    disturbanceMagnitude,
    setDisturbanceMagnitude,
    sensorNoise,
    setSensorNoise,
    metrics: { ...metrics, rmsAngle },
    thresholdCrossings,
    start,
    pause,
    toggle,
    reset,
    disturb,
    collect,
    setLearnedGain,
  };
}
