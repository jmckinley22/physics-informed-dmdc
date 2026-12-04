import { useCallback, useEffect, useRef, useState } from "react";
import { getEnvironment } from "../environments/catalog";

const CONTROL_DT = 0.04;

export function useMujocoSimulation(environmentId = "InvertedPendulum-v5") {
  const environment = getEnvironment(environmentId);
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
    learnedGain = useRef(null),
    timeStepRef = useRef(environment.timestep),
    initialStateRef = useRef([...environment.initialState]),
    environmentInfoRef = useRef(null),
    environmentOptionsRef = useRef({ drag: 0 });
  const historyRef = useRef([]),
    disturbanceRef = useRef(0),
    disturbanceTypeRef = useRef("process"),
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
  const [initialState, setInitialStateState] = useState([...environment.initialState]);
  const [environmentInfo, setEnvironmentInfo] = useState(null);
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
          const w = environment.worker();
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
    [environment],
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
    const info = await request("init", environmentOptionsRef.current);
    initialized.current = true;
    timeStepRef.current = info.control_dt || environment.timestep;
    environmentInfoRef.current = info;
    setEnvironmentInfo(info);
    return info;
  }, [environment.timestep, request]);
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

  useEffect(() => {
    runId.current++;
    clearTimeout(timer.current);
    worker.current?.terminate();
    worker.current = null;
    for (const task of pending.current.values()) task.reject(Error("Environment changed"));
    pending.current.clear();
    initialized.current = false;
    environmentInfoRef.current = null;
    timeStepRef.current = environment.timestep;
    initialStateRef.current = [...environment.initialState];
    environmentOptionsRef.current = { drag: 0 };
    learnedGain.current = null;
    actionRef.current = 0;
    setActionState(0);
    setInitialStateState([...environment.initialState]);
    setEnvironmentInfo(null);
    stateRef.current = null;
    historyRef.current = [];
    setState(null); setHistory([]); setStep(0);
    setStatus("idle"); setMessage(`Ready · ${environment.label}`);
    clearMetrics();
  }, [clearMetrics, environment, environmentId]);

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
    setMessage(initialized.current ? "Running simulation" : `Loading ${environment.label} in this browser…`);
    try {
      const info = await ensureInitialized();
      if (!mounted.current || runId.current !== thisRun) return;
      if (info) {
        const initializedState = await request("set-state", { state: initialStateRef.current });
        if (!mounted.current || runId.current !== thisRun) return;
        stateRef.current = initializedState.state || info.state;
        stepRef.current = 0;
        setState(stateRef.current);
        historyRef.current = [{ state: stateRef.current, time: 0 }];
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
          disturbance, disturbance_type: disturbanceTypeRef.current,
        });
        stepPending.current = false;
        if (runId.current !== thisRun || !mounted.current) return;
        const samples = result.samples || [result];
        for (const sample of samples) {
          stepRef.current = sample.steps;
          stateRef.current = sample.state;
          const angle = sample.state[environmentId === "Pendulum-v1" ? 0 : 1];
          if (Number.isFinite(angle)) {
            const m = metricsRef.current;
            m.angleSquaredSum += angle * angle;
            m.samples++;
            m.maxAbsAngle = Math.max(m.maxAbsAngle, Math.abs(angle));
            const x = sample.state;
            m.stateCost += environmentId === "Pendulum-v1"
              ? 100 * x[0] ** 2 + 10 * x[1] ** 2
              : x[0] ** 2 + 100 * x[1] ** 2 + x[2] ** 2 + 10 * x[3] ** 2;
            m.controlEffort += 0.1 * (sample.action || 0) ** 2;
            if (Math.abs(sample.action || 0) >= Math.max(...environment.actionBounds.map(Math.abs)) - 1e-8) m.saturationCount++;
          }
          if (sample.thresholdCrossed) setThresholdCrossings((n) => n + 1);
          if (
            metricsRef.current.disturbedAt !== null && (environmentId === "Pendulum-v1"
              ? Math.abs(((sample.state[0] + Math.PI) % (2 * Math.PI)) - Math.PI) < 0.05 && Math.abs(sample.state[1]) < 0.1
              : Math.abs(sample.state[0]) < 0.05 && Math.abs(sample.state[1]) < 0.01 && Math.abs(sample.state[2]) < 0.1 && Math.abs(sample.state[3]) < 0.1)
          ) {
            const m = metricsRef.current;
            m.recoveries++;
            m.recoveryTimes.push(sample.steps * timeStepRef.current - m.disturbedAt);
            m.disturbedAt = null;
          }
          const sampleTime = sample.steps * timeStepRef.current;
          historyRef.current.push({ state: sample.state, time: sampleTime });
          if (sample.disturbance) {
            const m = metricsRef.current;
            m.disturbanceCount++;
            m.disturbedAt = sampleTime;
          }
        }
        const maxPoints = Math.floor(traceSecondsRef.current / timeStepRef.current) + 1;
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
        timer.current = setTimeout(tick, 1000 * timeStepRef.current / speedRef.current);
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
  }, [controller, ensureInitialized, environment, environmentId, mode, request, sensorNoise, status]);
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
      const result = await request("reset", { initial: initialStateRef.current });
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
  const setInitialState = useCallback((value) => {
    const next = [...value].map(Number);
    if (next.length !== environment.initialState.length || !next.every(Number.isFinite))
      throw new RangeError(`Initial state must contain ${environment.initialState.length} finite values`);
    initialStateRef.current = next;
    setInitialStateState(next);
  }, [environment]);
  const setEnvironmentParameters = useCallback((options) => {
    environmentOptionsRef.current = { ...environmentOptionsRef.current, ...options };
    if (initialized.current && environmentId === "Pendulum-v1") void request("configure", environmentOptionsRef.current);
  }, [environmentId, request]);
  const disturb = useCallback((magnitude, type = "process") => {
    disturbanceRef.current += magnitude;
    disturbanceTypeRef.current = type;
    setMessage(`External pulse queued: ${magnitude > 0 ? "+" : ""}${magnitude} ${environment.disturbanceUnits}`);
  }, [environment]);
  const advanceOne = useCallback(async (actionValue = actionRef.current, options = {}) => {
    const info = await ensureInitialized();
    if (info) await request("set-state", { state: initialStateRef.current });
    const result = await request("step", {
      mode, controller, gain: learnedGain.current?.[options.controller ?? controller] ?? null,
      sensor_noise: sensorNoise, action: actionValue, ...options,
    });
    const sampleTime = result.steps * timeStepRef.current;
    stateRef.current = result.state; stepRef.current = result.steps;
    historyRef.current.push({ state: result.state, time: sampleTime });
    setState(result.state); setStep(result.steps); setHistory([...historyRef.current]);
    return result;
  }, [controller, ensureInitialized, mode, request, sensorNoise]);
  const extractState = useCallback(async () => {
    const result = await request("state");
    return result.state;
  }, [request]);
  const collect = useCallback(async (options) => {
    await ensureInitialized();
    return request("collect", { ...environmentOptionsRef.current, ...options });
  }, [ensureInitialized, request]);
  const setLearnedGain = useCallback((controllerName, gain, equilibrium = environment.initialState, inputEquilibrium = 0) => {
    learnedGain.current = { ...learnedGain.current, [controllerName]: { K: gain, x0: equilibrium, u0: inputEquilibrium } };
  }, [environment]);
  const time = step * timeStepRef.current;
  const rmsAngle = metrics.samples
    ? Math.sqrt(metrics.angleSquaredSum / metrics.samples)
    : 0;
  return {
    status,
    message,
    state,
    environmentId,
    environment,
    environmentInfo,
    initialState,
    setInitialState,
    setEnvironmentParameters,
    actionBounds: environment.actionBounds,
    timestep: timeStepRef.current,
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
    advanceOne,
    extractState,
    initialize: ensureInitialized,
    setLearnedGain,
  };
}
