"""Physical disturbance and multi-step noise-aware identification extension.

State disturbances are velocity impulses applied to the simulator state after
each physical step. Actuator disturbances perturb the command before clipping;
the applied action is recorded and supplied to each estimator. Multi-step
physics fitting matches short observed state trajectories without finite-
differencing adjacent noisy velocities.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import gymnasium as gym
import numpy as np
import pandas as pd
from data_collection import snapshots_from_records
from dmdc import OriginalDMDcModel
from lqr_controller import design_lqr
from physics_informed import (PhysicsInformedPendulum,PhysicsInformedCartPole,
                              MultiStepPhysicsInformed)
from physics_informed_comparison import (pendulum_coordinates,_cartpole_dt,
    _cartpole_dt as cartpole_dt,linearize_gymnasium,_pendulum_reference_linearization,
    _prediction_metrics)
from physics_informed_robustness import _noise_records
from simulation import make_environment


LEVELS=(.05,.10,.20)
ROOT=Path(__file__).resolve().parents[1]


def _clean_scale(records,kind):
    X,_,_=snapshots_from_records(records)
    if kind=="pendulum": return np.array([np.sqrt(np.mean(X[1]**2))])
    return np.sqrt(np.mean(X[2:4]**2,axis=1))


def _collect(kind,seeds,episodes,horizon,process_std=None,actuator_std=0.,scale=None,regime="local"):
    """Collect episode-contained transitions with physical state/action disturbances."""
    rows=[]
    if kind=="pendulum":
        dt=.05; action_limit=2.;
        for seed in seeds:
            env=gym.make("Pendulum-v1")
            try:
                for ep in range(episodes):
                    es=int(seed*1000+ep);env.reset(seed=es);env.action_space.seed(es+12345)
                    explore_rng=np.random.default_rng(es+20001);proc_rng=np.random.default_rng(es+30001);act_rng=np.random.default_rng(es+40001)
                    if regime=="local": env.unwrapped.state=np.array([explore_rng.uniform(-.18,.18),explore_rng.uniform(-.8,.8)])
                    else: env.unwrapped.state=np.array([explore_rng.uniform(-np.pi,np.pi),explore_rng.uniform(-2,2)])
                    x=np.asarray(env.unwrapped.state,float).copy()
                    for k in range(horizon):
                        if regime=="local": command=float(np.clip(-12*x[0]-4.5*x[1]+env.action_space.sample()[0]*1.5,-2,2))
                        else: command=float(env.action_space.sample()*2.)
                        applied=float(np.clip(command+act_rng.normal(0,actuator_std),-action_limit,action_limit))
                        nxt,_,term,trunc,_=env.step(np.array([applied],dtype=np.float32));xn=pendulum_coordinates(nxt)
                        if process_std is not None:
                            impulse=float(proc_rng.normal(0,process_std[0]));state=env.unwrapped.state.copy()
                            state[1]=np.clip(state[1]+impulse,-8,8);env.unwrapped.state=state;xn=pendulum_coordinates(env.unwrapped._get_obs())
                        rows.append({"state_t":x.copy(),"action_t":np.array([applied]),"command_t":np.array([command]),
                            "state_t_plus_1":xn.copy(),"episode_id":f"{seed}:{ep}","seed":es,"step":k,
                            "terminated":bool(term),"truncated":bool(trunc),"process_impulse":float(0 if process_std is None else impulse),
                            "actuator_disturbance":float(applied-command)})
                        x=xn
                        if term or trunc:break
            finally:env.close()
    else:
        dt=_cartpole_dt();action_limit=3.
        Aref,Bref,_,_=linearize_gymnasium("InvertedPendulum",np.zeros(4),np.zeros(1),seed=8201)
        teacher=design_lqr(Aref,Bref,np.diag([1.,100.,1.,10.]),np.array([[.1]]))
        for seed in seeds:
            env=make_environment("InvertedPendulum-v5")
            try:
                for ep in range(episodes):
                    es=int(seed*1000+ep);obs,_=env.reset(seed=es);env.action_space.seed(es+23456)
                    proc_rng=np.random.default_rng(es+30001);act_rng=np.random.default_rng(es+40001)
                    x=np.asarray(obs,float)
                    for k in range(horizon):
                        exploration=float(env.action_space.sample()[0]*.65)
                        command=float(np.clip((-teacher.K@x)[0]+exploration,-3,3))
                        applied=float(np.clip(command+act_rng.normal(0,actuator_std),-action_limit,action_limit))
                        nxt,_,term,trunc,_=env.step(np.array([applied]));xn=np.asarray(nxt,float)
                        impulse=np.zeros(2)
                        if process_std is not None and not term:
                            impulse=proc_rng.normal(0,process_std,size=2)
                            plant=env.unwrapped;plant.data.qvel[:]+=impulse;xn=np.asarray(plant._get_obs(),float)
                            term=bool(not np.all(np.isfinite(xn)) or abs(xn[1])>.2)
                        rows.append({"state_t":x.copy(),"action_t":np.array([applied]),"command_t":np.array([command]),
                            "state_t_plus_1":xn.copy(),"episode_id":f"{seed}:{ep}","seed":es,"step":k,
                            "terminated":bool(term),"truncated":bool(trunc),"process_impulse":np.asarray(impulse),
                            "actuator_disturbance":float(applied-command)})
                        x=xn
                        if term or trunc:break
            finally:env.close()
    return pd.DataFrame(rows)


def _fit_three(kind,records,dt,seed=0,max_windows=1000):
    X,Xn,U=snapshots_from_records(records)
    models={"Original DMDc":OriginalDMDcModel().fit(X,Xn,U)}
    base=PhysicsInformedPendulum(dt) if kind=="pendulum" else PhysicsInformedCartPole(dt)
    models["Physics-structured LS"]=base.fit(X,Xn,U)
    multi_base=PhysicsInformedPendulum(dt) if kind=="pendulum" else PhysicsInformedCartPole(dt)
    models["Physics-structured multi-step"]=MultiStepPhysicsInformed(
        multi_base,horizon=5,max_windows=max_windows,seed=seed,max_nfev=80).fit_records(records)
    return models


def _identify_disturbed(kind,train_base,test_clean,out,dt,process_scale,levels=LEVELS,reuse_collected=False):
    rows=[];episodes=[]
    for mechanism in ("process","actuator","combined"):
        for level in levels:
            proc_std=level*process_scale if mechanism in ("process","combined") else None
            act_std=level*(2. if kind=="pendulum" else 3.) if mechanism in ("actuator","combined") else 0.
            paths={part:out/f"trajectories/{kind}_{mechanism}_{level:.2f}_{part}.pkl"
                   for part in ("train","validation","test")}
            if reuse_collected and all(p.exists() for p in paths.values()):
                train,validation,test_disturbed=(pd.read_pickle(paths[p]) for p in ("train","validation","test"))
            else:
                train=_collect(kind,range(20,30),episodes=5 if kind=="pendulum" else 12,
                               horizon=200 if kind=="pendulum" else 500,
                               process_std=proc_std,actuator_std=act_std,scale=process_scale)
                validation=_collect(kind,range(520,530),episodes=1 if kind=="pendulum" else 3,
                                    horizon=200 if kind=="pendulum" else 500,
                                    process_std=proc_std,actuator_std=act_std,scale=process_scale)
                test_disturbed=_collect(kind,range(1020,1030),episodes=2 if kind=="pendulum" else 3,
                                        horizon=200 if kind=="pendulum" else 500,
                                        process_std=proc_std,actuator_std=act_std,scale=process_scale)
                train.to_pickle(paths["train"]);validation.to_pickle(paths["validation"]);test_disturbed.to_pickle(paths["test"])
            models=_fit_three(kind,train,dt,seed=int(level*1000)+5)
            for name,model in models.items():
                for evaluation,test in (("matched_disturbance",test_disturbed),("clean_nominal",test_clean)):
                    metric=_prediction_metrics(model,test,kind,train,include_multistep=True)
                    row={"environment":kind,"mechanism":mechanism,"level":level,"evaluation":evaluation,
                         "model":name,"train_transitions":len(train),"validation_transitions":len(validation),
                         "test_transitions":len(test),"fit_seconds":model.fit_seconds,
                         "condition_number":model.condition_number,"parameters":model.n_parameters,**metric}
                    rows.append(row)
                    for eid,ep in test.groupby("episode_id",sort=False):
                        em=_prediction_metrics(model,ep,kind,train,include_multistep=True)
                        episodes.append({"environment":kind,"mechanism":mechanism,"level":level,
                            "evaluation":evaluation,"model":name,"episode_id":eid,**em})
    return rows,episodes


def _measurement_noise_aware(kind,train,test,out,dt,levels=(0,.05,.10,.20),seeds=range(10)):
    rows=[]
    for level in levels:
        for seed in seeds:
            noisy,sigma=_noise_records(train,float(level),50000+int(seed))
            models=_fit_three(kind,noisy,dt,seed=int(seed)+31,max_windows=1000)
            for name,model in models.items():
                metric=_prediction_metrics(model,test,kind,train,include_multistep=True)
                rows.append({"environment":kind,"experiment":"measurement_noise_estimator",
                    "level":level,"seed":seed,"model":name,"noise_sigma":sigma.tolist(),
                    "fit_windows":getattr(model,"n_windows",np.nan),"optimizer_success":getattr(model,"optimization_success",True),**metric})
    return rows


def _controller_trials(kind,clean_train,dt,process_scale,out,levels=LEVELS,seeds=range(700,710)):
    models=_fit_three(kind,clean_train,dt,seed=40,max_windows=1000)
    Q=np.diag([100.,10.]) if kind=="pendulum" else np.diag([1.,100.,1.,10.]);R=np.array([[.1]])
    limit=2. if kind=="pendulum" else 3.
    learned={}
    for name,model in models.items():
        A,B=model.linearize(np.zeros(Q.shape[0]),0.)
        try:learned[name]=design_lqr(A,B,Q,R,require_stable=True)
        except Exception as e:learned[name]=e
    if kind=="pendulum":refA,refB=_pendulum_reference_linearization(dt)
    else:refA,refB,_,_=linearize_gymnasium("InvertedPendulum",np.zeros(4),np.zeros(1),seed=8201)
    try:refctl=design_lqr(refA,refB,Q,R,require_stable=True)
    except Exception as e:refctl=e
    controllers={**learned,"Physics-reference LQR":refctl}
    conditions=[("clean",0.,0.,False)]
    conditions += [("process",x,0.,False) for x in levels]
    conditions += [("actuator",0.,x,False) for x in levels]
    conditions += [("combined",x,x,False) for x in levels]
    conditions += [("impulse_shock",0.,0.,True)]
    rows=[]
    envname="Pendulum-v1" if kind=="pendulum" else "InvertedPendulum-v5"
    horizon=200 if kind=="pendulum" else 250
    tolerance=np.array([.05,.03]) if kind=="pendulum" else np.array([.10,.04,.20,.20])
    for condition,proc_level,act_level,shock in conditions:
        process_std=proc_level*process_scale
        actuator_std=act_level*limit
        for seed in seeds:
            for name,ctl in controllers.items():
                if isinstance(ctl,Exception):
                    rows.append({"environment":kind,"condition":condition,"process_level":proc_level,
                        "actuator_level":act_level,"seed":seed,"controller":name,"available":False,"reason":str(ctl)})
                    continue
                env=gym.make(envname) if kind=="pendulum" else make_environment(envname)
                try:
                    obs,_=env.reset(seed=int(seed))
                    if kind=="pendulum":
                        theta=float((int(seed)%9-4)*.06);omega=float(((int(seed)//9)%5-2)*.04)
                        env.unwrapped.state=np.array([theta,omega]);x=np.array([theta,omega])
                    else:
                        x=np.asarray(obs,float);x[:2]*=0.;x[0]=float((int(seed)%5-2)*.02);x[1]=float((int(seed)%9-4)*.02)
                        env.unwrapped.set_state(x[:2],x[2:])
                    process_rng=np.random.default_rng(int(seed)+91001)
                    actuator_rng=np.random.default_rng(int(seed)+92001)
                    shock_rng=np.random.default_rng(int(seed)+93001)
                    shock_impulse=shock_rng.normal(0,process_scale*.20,size=1 if kind=="pendulum" else 2)
                    states=[];commands=[];requested_actions=[];applieds=[];costs=[];terminated=False
                    shock_step=60
                    for k in range(horizon):
                        if ctl is None:requested=np.zeros(1)
                        else:requested=-ctl.K@x
                        command=np.clip(requested,-limit,limit)
                        actual=np.clip(command+actuator_rng.normal(0,actuator_std,size=1),-limit,limit)
                        if kind=="pendulum":
                            nxt,_,term,trunc,_=env.step(actual.astype(np.float32));xn=pendulum_coordinates(nxt)
                        else:
                            nxt,_,term,trunc,_=env.step(actual);xn=np.asarray(nxt,float)
                        if shock and k==shock_step:
                            if kind=="pendulum":
                                state=env.unwrapped.state.copy();state[1]=np.clip(state[1]+shock_impulse[0],-8,8);env.unwrapped.state=state
                                xn=pendulum_coordinates(env.unwrapped._get_obs())
                            else:
                                plant=env.unwrapped;plant.data.qvel[:]+=shock_impulse;xn=np.asarray(plant._get_obs(),float)
                                term=bool(not np.all(np.isfinite(xn)) or abs(xn[1])>.2)
                        if proc_level>0:
                            impulse=process_rng.normal(0,process_std)
                            if kind=="pendulum":
                                state=env.unwrapped.state.copy();state[1]=np.clip(state[1]+impulse[0],-8,8);env.unwrapped.state=state
                                xn=pendulum_coordinates(env.unwrapped._get_obs())
                            else:
                                plant=env.unwrapped;plant.data.qvel[:]+=impulse;xn=np.asarray(plant._get_obs(),float)
                                term=bool(not np.all(np.isfinite(xn)) or abs(xn[1])>.2)
                        states.append(x.copy());commands.append(command.copy());requested_actions.append(requested.copy());applieds.append(actual.copy())
                        costs.append(float(x@Q@x+actual@R@actual));x=xn
                        if term:
                            terminated=True;break
                        if trunc:break
                    states=np.asarray(states);commands=np.asarray(commands);requested_actions=np.asarray(requested_actions);applieds=np.asarray(applieds)
                    survived=len(states)==horizon and not terminated
                    stable=bool(len(states)>=25 and np.all(np.abs(states[-25:])<=tolerance))
                    recovery=np.nan
                    if shock:
                        run=0
                        for i in range(shock_step+1,len(states)):
                            if np.all(np.abs(states[i])<=tolerance):run+=1
                            else:run=0
                            if run>=10:
                                recovery=float(i-shock_step-9);break
                    angle_index=0 if kind=="pendulum" else 1
                    max_angle=float(np.max(np.abs(states[:,angle_index]))) if len(states) else np.nan
                    post_shock=states[shock_step+1:,angle_index] if shock and len(states)>shock_step+1 else np.array([])
                    max_post_shock=float(np.max(np.abs(post_shock))) if len(post_shock) else np.nan
                    recovery_success=bool(np.isfinite(recovery) and recovery<=50) if shock else np.nan
                    saturation_fraction=float(np.mean(np.abs(requested_actions)>limit)) if len(requested_actions) else np.nan
                    rows.append({"environment":kind,"condition":condition,"process_level":proc_level,
                        "actuator_level":act_level,"seed":seed,"controller":name,"available":True,
                        "steps":len(states),"survived_horizon":survived,"stable_at_end":stable,
                        "mean_quadratic_cost":float(np.mean(costs)),"applied_action_effort":float(np.mean(applieds**2)),
                        "recovery_steps_after_shock":recovery,"recovery_success_within_50_steps":recovery_success,
                        "maximum_abs_angle":max_angle,"maximum_abs_angle_after_shock":max_post_shock,
                        "control_saturation_fraction":saturation_fraction,"shock_step":shock_step if shock else np.nan,
                        "states":states,"commands":commands,"applied_actions":applieds})
                    np.savez_compressed(out/f"trajectories/controller_{kind}_{condition}_{proc_level:.2f}_{act_level:.2f}_{name.replace(' ','_')}_{seed}.npz",
                        states=states,commands=commands,requested_actions=requested_actions,
                        applied_actions=applieds,shock_impulse=shock_impulse if shock else np.array([]))
                finally:env.close()
    return pd.DataFrame(rows)


def run(output="results/disturbance_extension", measurement_replicates=10,reuse_collected=False):
    out=Path(output)
    for sub in ("trajectories","tables","figures"): (out/sub).mkdir(parents=True,exist_ok=True)
    all_ident=[];all_episode=[];all_measure=[];all_control=[]
    for kind,dt,regime in (("pendulum",.05,"local"),("cartpole",_cartpole_dt(),"local")):
        base=Path("results/physics_informed/trajectories")
        clean_train=pd.read_pickle(base/f"{kind}_{regime}_train.pkl")
        clean_val=pd.read_pickle(base/f"{kind}_{regime}_validation.pkl")
        clean_test=pd.read_pickle(base/f"{kind}_{regime}_test.pkl")
        vscale=_clean_scale(clean_train,kind)
        for part,data in (("clean_train",clean_train),("clean_validation",clean_val),("clean_test",clean_test)):
            data.to_pickle(out/f"trajectories/{kind}_{part}.pkl")
        ident,eps=_identify_disturbed(kind,clean_train,clean_test,out,dt,vscale,reuse_collected=reuse_collected)
        all_ident.extend(ident);all_episode.extend(eps)
        all_measure.extend(_measurement_noise_aware(kind,clean_train,clean_test,out,dt,
            levels=(0,.05,.10,.20),seeds=range(measurement_replicates)))
        all_control.append(_controller_trials(kind,clean_train,dt,vscale,out))
    ident_df=pd.DataFrame(all_ident);ident_df.to_csv(out/"tables/physical_disturbance_prediction.csv",index=False)
    pd.DataFrame(all_episode).to_csv(out/"tables/physical_disturbance_per_episode.csv",index=False)
    pd.DataFrame(all_measure).to_csv(out/"tables/noise_aware_measurement_fit.csv",index=False)
    control_df=pd.concat(all_control,ignore_index=True)
    small=control_df.drop(columns=["states","commands","applied_actions"],errors="ignore")
    small.to_csv(out/"tables/physical_disturbance_control.csv",index=False)
    _plot(ident_df,pd.DataFrame(all_measure),small,out/"figures")
    return ident_df,pd.DataFrame(all_measure),small


def _plot(ident,measurement,control,figdir):
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir.mkdir(parents=True,exist_ok=True)
    f=ident[ident.evaluation=="matched_disturbance"]
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,(env,g) in zip(axs,f.groupby("environment")):
        for (mech,model),gg in g.groupby(["mechanism","model"]):
            s=gg.groupby("level").one_step_rmse.median();ax.plot(100*s.index,s.values,marker="o",label=f"{mech}: {model}")
        ax.set(title=env,xlabel="Physical disturbance level (%)",ylabel="Held-out one-step RMSE");ax.grid(alpha=.25);ax.legend(fontsize=6)
    fig.suptitle("Prediction under actuator and process disturbances");fig.tight_layout();fig.savefig(figdir/"physical_disturbance_prediction.png",dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,(env,g) in zip(axs,measurement.groupby("environment")):
        for name,gg in g.groupby("model"):
            s=gg.groupby("level").one_step_rmse.median();ax.plot(100*s.index,s.values,marker="o",label=name)
        ax.set(title=env,xlabel="Training measurement noise (% RMS)",ylabel="Clean-test one-step RMSE");ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.suptitle("Differenced least squares vs. multi-step trajectory fitting");fig.tight_layout();fig.savefig(figdir/"noise_aware_identification.png",dpi=180);plt.close(fig)
    c=control[control.available==True]
    for metric,ylabel,fn in (("mean_quadratic_cost","Mean quadratic cost","physical_disturbance_control_cost.png"),
                             ("survived_horizon","Horizon survival fraction","physical_disturbance_survival.png")):
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        for ax,(env,g) in zip(axs,c.groupby("environment")):
            keep=g[g.condition.isin(["clean","process","actuator","combined"])]
            for (condition,model),gg in keep.groupby(["condition","controller"]):
                x=gg.groupby(["process_level","actuator_level"])[metric].mean()
                levels=[];vals=[]
                for (pr,ac),v in x.items():
                    levels.append(max(pr,ac)*100);vals.append(v)
                if condition=="clean":ax.axhline(vals[0],ls=":",alpha=.35)
                else:ax.plot(levels,vals,marker="o",label=f"{condition}: {model}")
            ax.set(title=env,xlabel="Disturbance level (%)",ylabel=ylabel);ax.grid(alpha=.25);ax.legend(fontsize=5)
        fig.suptitle(ylabel+" with noisy actuator/process dynamics");fig.tight_layout();fig.savefig(figdir/fn,dpi=180);plt.close(fig)
    shock=c[c.condition=="impulse_shock"]
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,(env,g) in zip(axs,shock.groupby("environment")):
        s=g.groupby("controller").recovery_steps_after_shock.agg(["median",lambda x:x.quantile(.9)])
        ax.bar(np.arange(len(s)),s["median"],yerr=np.maximum(0,s.iloc[:,1]-s["median"]),capsize=3)
        ax.set_xticks(np.arange(len(s)),s.index,rotation=30,ha="right");ax.set(title=env,xlabel="Controller",ylabel="Recovery steps (median, 90th percentile)");ax.grid(axis="y",alpha=.25)
    fig.suptitle("Recovery after a matched velocity impulse");fig.tight_layout();fig.savefig(figdir/"impulse_recovery.png",dpi=180);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",default="results/disturbance_extension");p.add_argument("--measurement-replicates",type=int,default=10);p.add_argument("--reuse-collected",action="store_true")
    a=p.parse_args();run(a.output,a.measurement_replicates,a.reuse_collected)
