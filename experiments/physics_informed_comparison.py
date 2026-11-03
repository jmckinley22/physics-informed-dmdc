"""Paired original-DMDc vs physics-structured identification experiments.

This first version runs clean-data system identification, held-out prediction,
and learned/reference LQR comparisons for Gymnasium Pendulum-v1 and
InvertedPendulum-v5. Raw episode transitions and per-episode metrics are saved.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import gymnasium as gym
import numpy as np
import pandas as pd
from data_collection import snapshots_from_records
from dmdc import OriginalDMDcModel
from lqr_controller import design_lqr
from physics_informed import (PhysicsInformedPendulum, PhysicsInformedCartPole,
                              MultiStepPhysicsInformed, NonlinearFeatureRegressionModel,
                              wrap_angle, wrapped_difference)
from simulation import make_environment, linearize_gymnasium


def pendulum_coordinates(obs):
    obs = np.asarray(obs, float)
    return np.array([np.arctan2(obs[1], obs[0]), obs[2]])


def _collect_pendulum(seeds, episodes_per_seed, horizon, regime, action_scale=1.5):
    rows=[]
    for seed in seeds:
        env=gym.make("Pendulum-v1")
        try:
            for ep in range(episodes_per_seed):
                es=int(seed*1000+ep); obs,_=env.reset(seed=es); env.action_space.seed(es+12345)
                rng=np.random.default_rng(es+76543)
                if regime=="local":
                    env.unwrapped.state=np.array([rng.uniform(-.18,.18),rng.uniform(-.8,.8)])
                else:
                    env.unwrapped.state=np.array([rng.uniform(-np.pi,np.pi),rng.uniform(-2.,2.)])
                x=np.asarray(env.unwrapped.state,float).copy()
                for k in range(horizon):
                    # Fixed, independent excitation, with distinct local and broad data regimes.
                    if regime=="local":
                        u=float(np.clip(-12.0*x[0]-4.5*x[1]+env.action_space.sample()[0]*action_scale,-2,2))
                    else:
                        u=float(env.action_space.sample()[0]*2.0)
                    nxt,_,term,trunc,_=env.step(np.array([u],dtype=np.float32))
                    xn=pendulum_coordinates(nxt)
                    rows.append({"state_t":x,"action_t":np.array([u]),"state_t_plus_1":xn,
                        "episode_id":f"{seed}:{ep}","seed":es,"step":k,
                        "terminated":bool(term),"truncated":bool(trunc)})
                    x=xn
                    if term or trunc: break
        finally: env.close()
    return pd.DataFrame(rows)


def _cartpole_dt():
    env=make_environment("InvertedPendulum-v5")
    try:
        plant=env.unwrapped
        return float(plant.model.opt.timestep*plant.frame_skip)
    finally: env.close()


def _collect_cartpole(seeds, episodes_per_seed=30, horizon=500, excitation=0.65):
    # A finite-difference reference LQR is a collection teacher only. Its
    # matrices are never passed into either estimator.
    Aref,Bref,_,_=linearize_gymnasium("InvertedPendulum",np.zeros(4),np.zeros(1),seed=8201)
    Q=np.diag([1.,100.,1.,10.]); R=np.array([[.1]])
    teacher=design_lqr(Aref,Bref,Q,R)
    rows=[]
    for seed in seeds:
        env=make_environment("InvertedPendulum-v5")
        try:
            for ep in range(episodes_per_seed):
                es=int(seed*1000+ep); obs,_=env.reset(seed=es); env.action_space.seed(es+23456)
                x=np.asarray(obs,float)
                for k in range(horizon):
                    perturb=float(env.action_space.sample()[0]*excitation)
                    u=float(np.clip((-teacher.K@x)[0]+perturb,-3,3))
                    nxt,_,term,trunc,_=env.step(np.array([u]))
                    xn=np.asarray(nxt,float)
                    rows.append({"state_t":x,"action_t":np.array([u]),"state_t_plus_1":xn,
                        "episode_id":f"{seed}:{ep}","seed":es,"step":k,
                        "terminated":bool(term),"truncated":bool(trunc)})
                    x=xn
                    if term or trunc: break
        finally: env.close()
    return pd.DataFrame(rows)


def _split_episodes(records, validation_fraction=.2):
    ids=np.array(sorted(records.episode_id.unique()))
    rng=np.random.default_rng(39172); rng.shuffle(ids)
    nval=max(1,int(round(len(ids)*validation_fraction)))
    va=set(ids[:nval]); tr=set(ids[nval:])
    return records[records.episode_id.isin(tr)].copy(), records[records.episode_id.isin(va)].copy()


def _fit_pair(train, kind, dt):
    X,Xn,U=snapshots_from_records(train)
    models={"Original DMDc":OriginalDMDcModel().fit(X,Xn,U)}
    models["Nonlinear features"]=NonlinearFeatureRegressionModel(kind,dt).fit(X,Xn,U)
    if kind=="pendulum": models["Physics-informed"]=PhysicsInformedPendulum(dt=dt).fit(X,Xn,U)
    else: models["Physics-informed"]=PhysicsInformedCartPole(dt=dt).fit(X,Xn,U)
    return models


def _prediction_metrics(model, records, kind, scale_source=None, include_multistep=True):
    errors=[]; normerrors=[]; multi=[]; divergent=0; rollouts=0
    scale_records=records if scale_source is None else scale_source
    scales=np.sqrt(np.mean(np.vstack(scale_records.state_t.to_list())**2,axis=0))
    scales=np.maximum(scales,1e-6)
    X,Xn,U=snapshots_from_records(records)
    base=model.base if isinstance(model,MultiStepPhysicsInformed) else model
    if isinstance(base,OriginalDMDcModel):
        Y=base.A@X+base.B@U
    elif isinstance(base,PhysicsInformedPendulum):
        theta,omega=X; torque=np.clip(U[0],-base.torque_limit,base.torque_limit)
        a,b,c=base.coefficients
        wn=np.clip(omega+base.dt*(a*np.sin(theta)+b*torque+c*omega),-base.velocity_limit,base.velocity_limit)
        Y=np.vstack((wrap_angle(theta+base.dt*wn),wn))
    elif isinstance(base,NonlinearFeatureRegressionModel):
        output=base.coefficients@base._features(X,U)
        if kind=="pendulum":
            Y=np.vstack((np.arctan2(output[1],output[0]),output[2]))
        else:
            Y=output
    else:
        Phi=base._features(X,U); acc=base.coefficients@Phi.T
        vn=X[2]+base.dt*acc[0]; wn=X[3]+base.dt*acc[1]
        Y=np.vstack((X[0]+.5*base.dt*(X[2]+vn),X[1]+.5*base.dt*(X[3]+wn),vn,wn))
    e=Xn-Y
    if kind=="pendulum": e[0]=wrap_angle(e[0])
    errors=e.T; normerrors=(e/scales[:,None]).T
    horizon_errors={h:[] for h in (1,5,10,20,50)}
    horizon_rollouts={h:0 for h in horizon_errors}
    operating_region_exits=0;eligible_operating_rollouts=0
    if include_multistep:
        for _,ep in records.groupby("episode_id",sort=False):
            ep=ep.sort_values("step"); x=np.asarray(ep.iloc[0].state_t,float); trajerr=[]; failed=False;region_exit=False
            episode_horizon_errors={}
            for step,row in enumerate(ep.itertuples(),start=1):
                pred=model.predict_step(x,row.action_t);target=np.asarray(row.state_t_plus_1,float)
                if not np.all(np.isfinite(pred)) or np.max(np.abs(pred))>1e6:
                    failed=True;break
                err=target-pred
                if kind=="pendulum": err[0]=wrap_angle(err[0])
                trajerr.append(err/scales);x=pred
                if kind=="cartpole" and abs(float(pred[1]))>0.2: region_exit=True
                if step in horizon_errors:
                    episode_horizon_errors[step]=float(np.sqrt(np.mean((err/scales)**2)))
                if len(trajerr)>=50:break
            rollouts+=1
            if failed: divergent+=1
            elif trajerr: multi.extend(trajerr)
            for h,value in episode_horizon_errors.items():
                horizon_errors[h].append(value);horizon_rollouts[h]+=1
            if kind=="cartpole" and len(ep)>=50:
                eligible_operating_rollouts+=1
                operating_region_exits+=int(region_exit)
    me=np.asarray(multi) if multi else np.empty((0,))
    result={"one_step_rmse":float(np.sqrt(np.mean(errors**2))),
            "normalized_one_step_rmse":float(np.sqrt(np.mean(normerrors**2))),
            "multi_step_rmse":float(np.sqrt(np.mean(me**2))) if me.size else np.nan,
            "multi_step_divergence_rate":float(divergent/rollouts) if rollouts else np.nan,
            "per_state_normalized_rmse":np.sqrt(np.mean(normerrors**2,axis=0)).tolist(),
            "test_transitions":len(errors)}
    for h,values in horizon_errors.items():
        result[f"normalized_rmse_at_{h}_steps"]=float(np.sqrt(np.mean(np.square(values)))) if values else np.nan
        result[f"horizon_{h}_episodes"]=horizon_rollouts[h]
    if kind=="cartpole":
        result["cartpole_operating_region_exit_rate_50"]=(
            float(operating_region_exits/eligible_operating_rollouts) if eligible_operating_rollouts else np.nan)
        result["cartpole_operating_region_rollouts_50"]=eligible_operating_rollouts
    return result


def _evaluate_controllers(kind, models, seeds, horizon=250, perturbation=.04,
                          sensor_noise_std=None, sensor_noise_level=0.0):
    if kind=="pendulum":
        Q=np.diag([100.,10.]); R=np.array([[.1]])
        envname="Pendulum-v1"; low,high=-2.,2.
        dt=.05
    else:
        Q=np.diag([1.,100.,1.,10.]); R=np.array([[.1]])
        envname="InvertedPendulum-v5"; low,high=-3.,3.
        dt=_cartpole_dt()
    learned={}
    for name,model in models.items():
        A,B=model.linearize(np.zeros(Q.shape[0]),0.)
        try: learned[name]=design_lqr(A,B,Q,R,require_stable=True)
        except Exception as exc: learned[name]=exc
    if kind=="pendulum":
        # Gym's own one-step map is differenced at the target equilibrium.
        refA,refB=_pendulum_reference_linearization(dt)
    else:
        refA,refB,_,_=linearize_gymnasium("InvertedPendulum",np.zeros(4),np.zeros(1),seed=8201)
    try: refctl=design_lqr(refA,refB,Q,R,require_stable=True)
    except Exception as exc: refctl=exc
    controllers={"Zero":None,"Random": "random",**learned,"Physics-reference LQR":refctl}
    results=[]
    for seed in seeds:
        for name,ctl in controllers.items():
            if isinstance(ctl,Exception):
                results.append({"seed":seed,"controller":name,"available":False,"reason":str(ctl)}); continue
            env=gym.make(envname) if kind=="pendulum" else make_environment(envname)
            try:
                obs,_=env.reset(seed=int(seed));
                if kind=="pendulum":
                    theta=float((int(seed)%7-3)*perturbation); omega=float(((int(seed)//7)%5-2)*perturbation)
                    # Set exact initial condition in classic control environment.
                    env.unwrapped.state=np.array([theta,omega]); obs=env.unwrapped._get_obs()
                    x=np.array([theta,omega])
                else:
                    x=np.array(obs,float); x[:2]*=0.
                    x[1]=float((int(seed)%7-3)*perturbation)
                    plant=env.unwrapped; plant.set_state(x[:2],x[2:]); obs=plant._get_obs()
                rng=np.random.default_rng(int(seed)+711)
                sensor_rng=np.random.default_rng(int(seed)+811)
                states=[]; actions=[]; costs=[]; success=False
                for k in range(horizon):
                    x_obs=x.copy() if sensor_noise_std is None else x+sensor_rng.normal(0,sensor_noise_std,size=x.shape)
                    if ctl is None: u=np.zeros(1)
                    elif ctl=="random": u=np.array([rng.uniform(low,high)])
                    else: u=np.clip(-ctl.K@x_obs,low,high)
                    if kind=="pendulum":
                        nxt,_,term,trunc,_=env.step(u.astype(np.float32)); xn=pendulum_coordinates(nxt)
                    else:
                        nxt,_,term,trunc,_=env.step(u); xn=np.asarray(nxt,float)
                    states.append(x.copy()); actions.append(u.copy())
                    costs.append(float(x@Q@x+u@R@u)); x=xn
                    if term or trunc: break
                success=len(states)==horizon
                results.append({"seed":seed,"controller":name,"available":True,"sensor_noise_level":sensor_noise_level,"steps":len(states),
                    "success":success,"mean_state_cost":float(np.mean(costs)),
                    "control_effort":float(np.mean(np.square(actions))),
                    "initial_abs_angle":float(abs(states[0][1])),
                    "states":np.asarray(states),"actions":np.asarray(actions)})
            finally: env.close()
    return pd.DataFrame(results),learned


def _pendulum_reference_linearization(dt,eps=1e-6):
    env=gym.make("Pendulum-v1")
    try:
        env.reset(seed=123)
        def f(x,u):
            env.unwrapped.state=np.asarray(x,float).copy()
            obs,_,_,_,_=env.step(np.array([u],dtype=np.float32))
            return pendulum_coordinates(obs)
        A=np.empty((2,2))
        for j in range(2):
            d=np.zeros(2);d[j]=eps
            yp,ym=f(d,0.),f(-d,0.)
            A[:,j]=[wrapped_difference(yp[0],ym[0])/(2*eps),(yp[1]-ym[1])/(2*eps)]
        yp,ym=f(np.zeros(2),eps),f(np.zeros(2),-eps)
        B=np.array([[wrapped_difference(yp[0],ym[0])/(2*eps)],[(yp[1]-ym[1])/(2*eps)]])
        return A,B
    finally: env.close()


def _run_one(kind, out, seeds, controller_seeds):
    if kind=="pendulum":
        dt=.05
        records={r:{"train":_collect_pendulum(seeds,episodes_per_seed=5,horizon=200,regime=r),
                    "validation":_collect_pendulum([s+500 for s in seeds],episodes_per_seed=2,horizon=200,regime=r),
                    "test":_collect_pendulum([s+1000 for s in seeds],episodes_per_seed=2,horizon=200,regime=r)}
                 for r in ("local","broad")}
        envname="Pendulum-v1"
    else:
        dt=_cartpole_dt(); envname="InvertedPendulum-v5"
        records={"local":{"train":_collect_cartpole(seeds,episodes_per_seed=40,horizon=500,excitation=.65),
                           "validation":_collect_cartpole([s+500 for s in seeds],episodes_per_seed=4,horizon=500,excitation=.65),
                           "test":_collect_cartpole([s+1000 for s in seeds],episodes_per_seed=4,horizon=500,excitation=.65)}}
    allrows=[]; controller_rows=[]
    for regime,parts in records.items():
        train,validation,test=parts["train"],parts["validation"],parts["test"]
        models=_fit_pair(train,kind,dt)
        for name,model in models.items():
            metrics=_prediction_metrics(model,test,kind,train)
            val_metrics=_prediction_metrics(model,validation,kind,train)
            # Linearized open-loop spectrum reported for the identified state model.
            A,B=model.linearize(np.zeros(len(models["Original DMDc"].A)),0.)
            row={"environment":envname,"regime":regime,"model":name,"training_transitions":len(train),
                 "validation_transitions":len(validation),"test_transitions":len(test),
                 "validation_one_step_rmse":val_metrics["one_step_rmse"],
                 "fit_seconds":model.fit_seconds,
                 "condition_number":model.condition_number,"fitted_parameters":model.n_parameters,
                 "fitted_coefficients":({"A":model.A.tolist(),"B":model.B.tolist()}
                    if isinstance(model,OriginalDMDcModel) else np.asarray(model.coefficients).tolist()),
                 "eigenvalues":np.linalg.eigvals(A).tolist(),**metrics}
            if isinstance(model,OriginalDMDcModel):
                X,Xn,U=snapshots_from_records(train); singular=np.linalg.svd(np.vstack((X,U)),compute_uv=False)
                row["augmented_rank"]=int(np.linalg.matrix_rank(np.vstack((X,U))))
                row["augmented_condition_number"]=float(singular[0]/singular[-1])
                row["svd_rank"]=int(model.result.p)
            allrows.append(row)
        _plot_prediction_examples(kind,regime,models,test,out/"figures")
        _plot_spectra(kind,regime,models,out/"figures")
        if regime=="local":
            outcomes,_=_evaluate_controllers(kind,models,controller_seeds,horizon=200 if kind=="pendulum" else 250)
            if len(outcomes):
                outcomes["environment"]=envname
                controller_rows.extend(outcomes.to_dict("records"))
        data=pd.concat([train,validation,test],ignore_index=True)
        data.to_pickle(out/f"trajectories/{kind}_{regime}_all.pkl")
        train.to_pickle(out/f"trajectories/{kind}_{regime}_train.pkl")
        validation.to_pickle(out/f"trajectories/{kind}_{regime}_validation.pkl")
        test.to_pickle(out/f"trajectories/{kind}_{regime}_test.pkl")
        train.to_pickle(out/f"trajectories/{kind}_{regime}_train.pkl")
        test.to_pickle(out/f"trajectories/{kind}_{regime}_test.pkl")
    return allrows,controller_rows


def _plot_prediction_examples(kind,regime,models,test,figure_dir):
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep=next(iter(test.groupby("episode_id",sort=False)))[1].sort_values("step").iloc[:50]
    actual=np.vstack([ep.iloc[0].state_t]+ep.state_t_plus_1.to_list())
    fig,ax=plt.subplots(figsize=(7,4))
    coordinate=1 if kind=="pendulum" else 1
    ax.plot(np.arange(len(actual)),actual[:,coordinate],color="black",lw=2,label="Simulator")
    for name,model in models.items():
        x=np.asarray(ep.iloc[0].state_t,float);pred=[x.copy()]
        for row in ep.itertuples():
            x=model.predict_step(x,row.action_t);pred.append(x.copy())
        pred=np.asarray(pred)
        if kind=="pendulum": pred[:,0]=wrap_angle(pred[:,0])
        ax.plot(np.arange(len(pred)),pred[:,coordinate],label=name,alpha=.85)
    ax.set(xlabel="Step",ylabel="Angle (rad)",title=f"{kind.title()} {regime} test trajectory: 50-step open-loop prediction")
    ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(figure_dir/f"{kind}_{regime}_trajectory_prediction.png",dpi=180);plt.close(fig)


def _plot_spectra(kind,regime,models,figure_dir):
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5,5));t=np.linspace(0,2*np.pi,400);ax.plot(np.cos(t),np.sin(t),"k--",lw=1,label="unit circle")
    for name,model in models.items():
        A,_=model.linearize(np.zeros(len(models["Original DMDc"].A)),0.)
        eig=np.linalg.eigvals(A);ax.scatter(eig.real,eig.imag,label=name,s=40)
    ax.axhline(0,color="gray",lw=.5);ax.axvline(0,color="gray",lw=.5)
    ax.set(aspect="equal",xlabel="Real",ylabel="Imaginary",title=f"{kind.title()} {regime}: learned eigenvalues")
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(figure_dir/f"{kind}_{regime}_eigenvalues.png",dpi=180);plt.close(fig)


def run(output="results/physics_informed", seeds=range(10,20), controller_seeds=range(100,110)):
    out=Path(output)
    for folder in ("tables","figures","trajectories"): (out/folder).mkdir(parents=True,exist_ok=True)
    metrics=[]; controls=[]
    for kind in ("pendulum","cartpole"):
        rows,cr=_run_one(kind,out,list(seeds),list(controller_seeds)); metrics.extend(rows);controls.extend(cr)
    df=pd.DataFrame(metrics); df.to_json(out/"tables/clean_prediction_metrics.json",orient="records",indent=2)
    pd.DataFrame([{k:v for k,v in r.items() if k not in {"states","actions"}} for r in controls]).to_csv(out/"tables/closed_loop_metrics.csv",index=False)
    for i,r in enumerate(controls):
        if "states" in r:
            np.savez_compressed(out/f"trajectories/rollout_{r['environment']}_{r['controller'].replace(' ','_')}_{r['seed']}.npz",states=r["states"],actions=r["actions"])
    _plot_control_summaries(pd.DataFrame(controls),out/"figures")
    return df,pd.DataFrame(controls)


def _plot_control_summaries(controls,figure_dir):
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure_dir.mkdir(parents=True,exist_ok=True)
    for env,g in controls.groupby("environment"):
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        for ax,metric,title in zip(axs,["mean_state_cost","control_effort"],["Mean state cost","Mean squared control"]):
            vals=g.groupby("controller")[metric].agg(["mean","std"]).sort_values("mean")
            ax.bar(np.arange(len(vals)),vals["mean"],yerr=vals["std"],capsize=3)
            ax.set_xticks(np.arange(len(vals)),vals.index,rotation=35,ha="right");ax.set_title(title);ax.grid(axis="y",alpha=.25)
        fig.suptitle(f"{env}: paired clean closed-loop controller costs (n=10)");fig.tight_layout();fig.savefig(figure_dir/f"{env}_control_costs.png",dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,4))
        for name in ("Original DMDc","Physics-informed","Physics-reference LQR"):
            r=g[g.controller==name].sort_values("seed")
            if r.empty:continue
            states=np.asarray(r.iloc[0].states);ax.plot(np.arange(len(states)),states[:,1],label=name)
        ax.set(xlabel="Step",ylabel="Angle (rad)",title=f"{env}: learned LQR stabilization rollout")
        ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figure_dir/f"{env}_stabilization_trajectory.png",dpi=180);plt.close(fig)
        learned=g[g.controller.isin(["Original DMDc","Physics-informed","Physics-reference LQR"])]
        fig,ax=plt.subplots(figsize=(6,4))
        for name,gg in learned.groupby("controller"):
            ax.scatter(gg.initial_abs_angle,gg.mean_state_cost,label=name,alpha=.8)
        ax.set(xlabel="Initial absolute angle (rad)",ylabel="Mean quadratic state cost",title=f"{env}: control cost vs. initial perturbation")
        ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figure_dir/f"{env}_initial_perturbation.png",dpi=180);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",default="results/physics_informed");p.add_argument("--seeds",type=int,default=10);a=p.parse_args()
    run(a.output,range(10,10+a.seeds),range(100,110))
