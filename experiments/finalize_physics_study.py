"""Recompute clean metrics, comparison tables, and paper figures from saved data."""
from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import pandas as pd
from data_collection import snapshots_from_records
from dmdc import OriginalDMDcModel
from physics_informed import (PhysicsInformedPendulum,PhysicsInformedCartPole,
    NonlinearFeatureRegressionModel)
from physics_informed_comparison import (_prediction_metrics,_plot_prediction_examples,
    _plot_spectra,_plot_control_summaries)


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/physics_informed"


def _paired_ci(frame,seed_col,metric):
    pivot=frame.pivot_table(index=seed_col,columns="model",values=metric,aggfunc="mean").dropna()
    if not {"Original DMDc","Physics-informed"}.issubset(pivot.columns): return (np.nan,np.nan,np.nan,np.nan,np.nan,0)
    diff=(pivot["Physics-informed"]-pivot["Original DMDc"]).to_numpy();rng=np.random.default_rng(18110)
    boots=np.mean(rng.choice(diff,(10000,len(diff)),replace=True),axis=1)
    return (float(pivot["Original DMDc"].mean()),float(pivot["Physics-informed"].mean()),
            float(diff.mean()),float(np.quantile(boots,.025)),float(np.quantile(boots,.975)),len(diff))


def run():
    rows=[];episode_rows=[]
    for kind,regimes,dt,envname in (("pendulum",("local","broad"),.05,"Pendulum-v1"),
                                     ("cartpole",("local",),.04,"InvertedPendulum-v5")):
        for regime in regimes:
            train=pd.read_pickle(OUT/f"trajectories/{kind}_{regime}_train.pkl")
            validation=pd.read_pickle(OUT/f"trajectories/{kind}_{regime}_validation.pkl")
            test=pd.read_pickle(OUT/f"trajectories/{kind}_{regime}_test.pkl")
            X,Xn,U=snapshots_from_records(train)
            models={"Original DMDc":OriginalDMDcModel().fit(X,Xn,U)}
            models["Nonlinear features"]=NonlinearFeatureRegressionModel(kind,dt).fit(X,Xn,U)
            pi=PhysicsInformedPendulum(dt) if kind=="pendulum" else PhysicsInformedCartPole(dt)
            models["Physics-informed"]=pi.fit(X,Xn,U)
            for name,model in models.items():
                met=_prediction_metrics(model,test,kind,train,include_multistep=True)
                val=_prediction_metrics(model,validation,kind,train,include_multistep=False)
                A,B=model.linearize(np.zeros(X.shape[0]),0.)
                rows.append({"environment":envname,"regime":regime,"model":name,
                    "training_transitions":len(train),"validation_transitions":len(validation),
                    "test_transitions":len(test),"validation_one_step_rmse":val["one_step_rmse"],
                    "fit_seconds":model.fit_seconds,"condition_number":model.condition_number,
                    "fitted_parameters":model.n_parameters,
                    "fitted_coefficients":({"A":model.A.tolist(),"B":model.B.tolist()}
                        if isinstance(model,OriginalDMDcModel) else np.asarray(model.coefficients).tolist()),
                    "eigenvalues":np.linalg.eigvals(A).tolist(),**met})
                for eid,ep in test.groupby("episode_id",sort=False):
                    em=_prediction_metrics(model,ep,kind,train,include_multistep=False)
                    episode_rows.append({"environment":envname,"regime":regime,"episode_id":eid,"model":name,**em})
            _plot_prediction_examples(kind,regime,models,test,OUT/"figures")
            _plot_spectra(kind,regime,models,OUT/"figures")
    clean=pd.DataFrame(rows);clean.to_json(OUT/"tables/clean_prediction_metrics.json",orient="records",indent=2)
    episodes=pd.DataFrame(episode_rows);episodes.to_csv(OUT/"tables/clean_per_episode_metrics.csv",index=False)
    clean.pivot_table(index=["environment","regime"],columns="model",values=["one_step_rmse","multi_step_rmse","fit_seconds","fitted_parameters"]).to_csv(OUT/"tables/clean_model_comparison.csv")
    controls=pd.read_csv(OUT/"tables/closed_loop_metrics.csv")
    state_arrays=[];action_arrays=[]
    for r in controls.itertuples():
        if not bool(r.available):
            state_arrays.append(np.empty((0,4)));action_arrays.append(np.empty((0,1)));continue
        fname=f"rollout_{r.environment}_{str(r.controller).replace(' ','_')}_{r.seed}.npz"
        with np.load(OUT/"trajectories"/fname) as roll:
            state_arrays.append(roll["states"]);action_arrays.append(roll["actions"])
    controls["states"]=state_arrays;controls["actions"]=action_arrays
    _plot_control_summaries(controls,OUT/"figures")
    _write_paired_summaries(episodes)
    return clean,episodes


def _write_paired_summaries(clean_episode):
    source=pd.read_csv(OUT/"tables/noise_sample_efficiency.csv");summaries=[]
    for exp in ("training_measurement_noise","sample_efficiency"):
        f=source[source.experiment==exp]
        grouper=["environment","level"] if exp=="training_measurement_noise" else ["environment","sample_count"]
        for key,g in f.groupby(grouper):
            env,setting=key
            for metric in ("one_step_rmse",):
                vals=_paired_ci(g,"seed",metric)
                summaries.append({"experiment":exp,"environment":env,"setting":setting,"metric":metric,
                    "original_mean":vals[0],"physics_informed_mean":vals[1],"paired_difference_PI_minus_DMDc":vals[2],
                    "paired_bootstrap_95_low":vals[3],"paired_bootstrap_95_high":vals[4],"paired_n":vals[5]})
    # Paired controller sensor-noise deltas for state cost and success.
    c=source[source.experiment=="controller_sensor_noise"]
    c=c[c.controller.isin(["Original DMDc","Physics-informed"])]
    for (env,level),g in c.groupby(["environment","level"]):
        for metric in ("mean_state_cost","success"):
            p=g.pivot_table(index="seed",columns="controller",values=metric,aggfunc="mean").dropna()
            if len(p):
                d=(p["Physics-informed"]-p["Original DMDc"]).to_numpy();rng=np.random.default_rng(2019)
                b=np.mean(rng.choice(d,(10000,len(d)),replace=True),axis=1)
                summaries.append({"experiment":"controller_sensor_noise","environment":env,"setting":level,"metric":metric,
                    "original_mean":p["Original DMDc"].mean(),"physics_informed_mean":p["Physics-informed"].mean(),
                    "paired_difference_PI_minus_DMDc":d.mean(),"paired_bootstrap_95_low":np.quantile(b,.025),
                    "paired_bootstrap_95_high":np.quantile(b,.975),"paired_n":len(d)})
    for (env,regime),g in clean_episode.groupby(["environment","regime"]):
        for metric in ("one_step_rmse",):
            vals=_paired_ci(g,"episode_id",metric)
            summaries.append({"experiment":"clean_heldout_episodes","environment":env,"setting":regime,"metric":metric,
                "original_mean":vals[0],"physics_informed_mean":vals[1],"paired_difference_PI_minus_DMDc":vals[2],
                "paired_bootstrap_95_low":vals[3],"paired_bootstrap_95_high":vals[4],"paired_n":vals[5]})
    pd.DataFrame(summaries).to_csv(OUT/"tables/paired_comparison_summary.csv",index=False)


if __name__=="__main__": run()
