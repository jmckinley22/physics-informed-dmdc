"""Paired observation-noise and sample-efficiency tests for both model classes."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from data_collection import snapshots_from_records
from dmdc import OriginalDMDcModel
from physics_informed import PhysicsInformedPendulum, PhysicsInformedCartPole
from physics_informed_comparison import _prediction_metrics, _evaluate_controllers


def _noise_records(records, relative, seed):
    """Noise each observation once, keyed by episode and timestep."""
    rng=np.random.default_rng(seed)
    left=np.vstack(records.state_t.to_list());right=np.vstack(records.state_t_plus_1.to_list())
    clean=left
    scale=np.sqrt(np.mean(clean**2,axis=0)); scale=np.maximum(scale,1e-4)
    sigma=relative*scale
    episodes=records.episode_id.astype(str).to_numpy();steps=records.step.to_numpy(dtype=np.int64);n=len(records)
    key_index=pd.MultiIndex.from_arrays((np.r_[episodes,episodes],np.r_[steps,steps+1]))
    codes,uniques=pd.factorize(key_index,sort=False)
    observed=np.vstack((left,right)); lookup=np.empty((len(uniques),left.shape[1]),dtype=float)
    lookup[codes]=observed
    noisy=lookup+rng.normal(size=lookup.shape)*sigma
    out=records.copy(deep=True)
    out["state_t"]=[v.copy() for v in noisy[codes[:n]]]
    out["state_t_plus_1"]=[v.copy() for v in noisy[codes[n:]]]
    return out,sigma


def _fit(kind, train, dt):
    X,Xn,U=snapshots_from_records(train)
    models={"Original DMDc":OriginalDMDcModel().fit(X,Xn,U)}
    pi=PhysicsInformedPendulum(dt=dt) if kind=="pendulum" else PhysicsInformedCartPole(dt=dt)
    models["Physics-informed"]=pi.fit(X,Xn,U)
    return models


def _episode_subset(records,count):
    pieces=[]; used=0
    for _,ep in records.groupby("episode_id",sort=False):
        if used>=count: break
        take=min(len(ep),count-used); pieces.append(ep.iloc[:take].copy());used+=take
    if used<count: raise ValueError(f"requested {count} transitions, only {used} available")
    return pd.concat(pieces,ignore_index=True)


def run(data_dir="results/physics_informed", output="results/physics_informed", levels=(0,.01,.02,.05,.10), sample_counts=(100,250,500,1000,2500)):
    data_dir=Path(data_dir); out=Path(output); (out/"tables").mkdir(parents=True,exist_ok=True)
    rows=[]
    setups=[("pendulum","local",.05),("cartpole","local",.04)]
    for kind,regime,dt in setups:
        train=pd.read_pickle(data_dir/f"trajectories/{kind}_{regime}_train.pkl")
        validation=pd.read_pickle(data_dir/f"trajectories/{kind}_{regime}_validation.pkl")
        test=pd.read_pickle(data_dir/f"trajectories/{kind}_{regime}_test.pkl")
        # Test noise during identification; every model gets the identical corrupted transitions.
        for level in levels:
            for seed in range(10):
                noisy,sigma=_noise_records(train,level,70000+seed)
                models=_fit(kind,noisy,dt)
                for name,model in models.items():
                    metrics=_prediction_metrics(model,test,kind,train,include_multistep=False)
                    rows.append({"environment":kind,"experiment":"training_measurement_noise",
                        "level":level,"seed":seed,"model":name,"noise_sigma":sigma.tolist(),**metrics})
        # Paired sample-efficiency runs with deterministic episode/truncation order.
        for count in sample_counts:
            for seed in range(10):
                # Seed-specific deterministic random ordering, identical for each model.
                ids=np.array(sorted(train.episode_id.unique()));rng=np.random.default_rng(seed+9000);rng.shuffle(ids)
                shuffled=pd.concat([train[train.episode_id==eid] for eid in ids],ignore_index=True)
                subset=_episode_subset(shuffled,count)
                models=_fit(kind,subset,dt)
                for name,model in models.items():
                    metrics=_prediction_metrics(model,test,kind,subset,include_multistep=False)
                    rows.append({"environment":kind,"experiment":"sample_efficiency","level":0.,
                        "sample_count":count,"seed":seed,"model":name,**metrics})
        # Sensor-noise experiment: fit once on clean data, then perturb only
        # controller observations; physical-state scoring remains uncorrupted.
        clean_models=_fit(kind,train,dt)
        if kind=="pendulum": scale=np.maximum(np.sqrt(np.mean(np.vstack(train.state_t.to_list())**2,axis=0)),1e-4)
        else: scale=np.maximum(np.sqrt(np.mean(np.vstack(train.state_t.to_list())**2,axis=0)),1e-4)
        for level in levels:
            std=level*scale
            outcomes,_=_evaluate_controllers(kind,clean_models,range(300,310),
                horizon=200 if kind=="pendulum" else 250,
                sensor_noise_std=std if level else None,sensor_noise_level=level)
            for r in outcomes.to_dict("records"):
                r.pop("states",None);r.pop("actions",None)
                rows.append({"environment":kind,"experiment":"controller_sensor_noise",
                             "level":level,**r})
    df=pd.DataFrame(rows);df.to_csv(out/"tables/noise_sample_efficiency.csv",index=False)
    _plot(df,out/"figures")
    return df


def _plot(df,directory):
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True,exist_ok=True)
    n=df[df.experiment=="training_measurement_noise"]
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,(env,g) in zip(axs,n.groupby("environment")):
        for name,gg in g.groupby("model"):
            x=[];med=[];lo=[];hi=[]
            for level,ss in gg.groupby("level"):
                q=np.quantile(ss.one_step_rmse,[.1,.5,.9]);x.append(level*100);lo.append(q[0]);med.append(q[1]);hi.append(q[2])
            ax.plot(x,med,marker="o",label=name);ax.fill_between(x,lo,hi,alpha=.2)
        ax.set(title=env, xlabel="Training observation noise (% coordinate RMS)",ylabel="Clean held-out one-step RMSE");ax.grid(alpha=.25);ax.legend()
    fig.suptitle("Measurement-noise robustness (10 paired refits per noise level)");fig.tight_layout();fig.savefig(directory/"physics_noise_rmse.png",dpi=180);plt.close(fig)
    d=df[df.experiment=="sample_efficiency"]
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,(env,g) in zip(axs,d.groupby("environment")):
        for name,gg in g.groupby("model"):
            x=[];med=[];lo=[];hi=[]
            for count,ss in gg.groupby("sample_count"):
                q=np.quantile(ss.one_step_rmse,[.1,.5,.9]);x.append(count);lo.append(q[0]);med.append(q[1]);hi.append(q[2])
            ax.plot(x,med,marker="o",label=name);ax.fill_between(x,lo,hi,alpha=.2)
        ax.set(title=env,xlabel="Training transitions",ylabel="Clean held-out one-step RMSE");ax.grid(alpha=.25);ax.legend()
    fig.suptitle("Paired sample efficiency (10 seeds; 10th–90th percentile)");fig.tight_layout();fig.savefig(directory/"physics_sample_efficiency.png",dpi=180);plt.close(fig)
    c=df[df.experiment=="controller_sensor_noise"]
    if len(c):
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        for ax,(env,g) in zip(axs,c.groupby("environment")):
            for name,gg in g.groupby("controller"):
                s=gg.groupby("level").success.mean();ax.plot(100*s.index,s.values,marker="o",label=name)
            ax.set(title=env,xlabel="Controller observation noise (% coordinate RMS)",ylabel="Horizon survival fraction",ylim=(-.05,1.05));ax.grid(alpha=.25);ax.legend(fontsize=8)
        fig.suptitle("Closed-loop survival under noisy state observations");fig.tight_layout();fig.savefig(directory/"physics_controller_noise_success.png",dpi=180);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        for ax,(env,g) in zip(axs,c.groupby("environment")):
            for name,gg in g.groupby("controller"):
                s=gg.groupby("level").mean_state_cost.mean();ax.plot(100*s.index,s.values,marker="o",label=name)
            ax.set(title=env,xlabel="Controller observation noise (% coordinate RMS)",ylabel="Mean quadratic state cost");ax.grid(alpha=.25);ax.legend(fontsize=8)
        fig.suptitle("Closed-loop state cost under noisy observations");fig.tight_layout();fig.savefig(directory/"physics_controller_noise_cost.png",dpi=180);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default="results/physics_informed");p.add_argument("--output",default="results/physics_informed");a=p.parse_args();run(a.data,a.output)
