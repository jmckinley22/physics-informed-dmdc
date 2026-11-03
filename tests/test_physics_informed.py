import numpy as np
import pandas as pd
from physics_informed import (PhysicsInformedPendulum, PhysicsInformedCartPole,
                              wrap_angle, wrapped_difference)
from dmdc import OriginalDMDcModel


def test_wrapped_difference_crosses_branch_cut():
    assert abs(float(wrapped_difference(-np.pi + .01, np.pi - .01)) - .02) < 1e-12
    assert -np.pi <= float(wrap_angle(9.0)) < np.pi


def test_physics_pendulum_recovers_coefficients_and_kinematics():
    rng=np.random.default_rng(4); dt=.05
    theta=rng.uniform(-1.2,1.2,2000); omega=rng.uniform(-5,5,2000); u=rng.uniform(-1.8,1.8,2000)
    coef=np.array([9.1,2.7,-.42]); alpha=coef[0]*np.sin(theta)+coef[1]*u+coef[2]*omega
    on=omega+dt*alpha; tn=(theta+dt*on+np.pi)%(2*np.pi)-np.pi
    X=np.vstack((theta,omega)); Xn=np.vstack((tn,on)); U=u[None,:]
    model=PhysicsInformedPendulum(dt=dt).fit(X,Xn,U)
    np.testing.assert_allclose(model.coefficients,coef,atol=1e-12)
    np.testing.assert_allclose(model.predict_step(X[:,0],U[:,0]),Xn[:,0],atol=1e-12)
    A,B=model.linearize()
    assert A.shape==(2,2) and B.shape==(2,1)


def test_cartpole_physical_kinematics_and_actual_timestep():
    dt=.02; rng=np.random.default_rng(12); n=1000
    X=rng.normal(size=(4,n)); U=rng.uniform(-1,1,size=(1,n))
    phi=np.vstack((np.sin(X[1]),X[2],X[3],X[3]**2*np.sin(X[1]),U[0]))
    W=np.array([[.5,-.2,.1,.3,1.2],[-9.,.1,-.7,2.,.4]])
    acc=W@phi; Xn=X.copy(); Xn[2:4]+=dt*acc
    Xn[0]=X[0]+.5*dt*(X[2]+Xn[2]); Xn[1]=X[1]+.5*dt*(X[3]+Xn[3])
    model=PhysicsInformedCartPole(dt=dt).fit(X,Xn,U)
    np.testing.assert_allclose(model.coefficients,W,atol=1e-11)
    np.testing.assert_allclose(model.predict_step(X[:,0],U[:,0]),Xn[:,0],atol=1e-11)
    A,B=model.linearize()
    assert A.shape==(4,4) and B.shape==(4,1)


def test_cartpole_uses_gymnasium_step_duration():
    from experiments.physics_informed_comparison import _cartpole_dt
    from simulation import make_environment
    env=make_environment("InvertedPendulum-v5")
    try: expected=env.unwrapped.frame_skip*env.unwrapped.model.opt.timestep
    finally: env.close()
    assert _cartpole_dt()==expected==.04


def test_pendulum_reference_linearization_uses_environment_map():
    from experiments.physics_informed_comparison import _pendulum_reference_linearization
    A,B=_pendulum_reference_linearization(.05)
    assert A.shape==(2,2) and B.shape==(2,1)
    assert np.all(np.isfinite(A)) and np.all(np.isfinite(B))


def test_multistep_fit_uses_episode_windows_and_returns_finite_coefficients():
    from physics_informed import MultiStepPhysicsInformed
    from experiments.physics_informed_robustness import _noise_records
    rng=np.random.default_rng(71);rows=[];dt=.05
    for episode in range(3):
        x=np.array([rng.uniform(-.1,.1),rng.uniform(-.2,.2)])
        for step in range(60):
            u=float(np.clip(-7*x[0]-2*x[1]+rng.uniform(-.8,.8),-2,2))
            wn=x[1]+dt*(15*np.sin(x[0])+3*u)
            xn=np.array([float(wrap_angle(x[0]+dt*wn)),wn])
            rows.append({"state_t":x.copy(),"action_t":np.array([u]),"state_t_plus_1":xn.copy(),
                         "episode_id":str(episode),"step":step})
            x=xn
    noisy,_=_noise_records(pd.DataFrame(rows),.1,seed=19)
    model=MultiStepPhysicsInformed(PhysicsInformedPendulum(dt),horizon=4,max_windows=100).fit_records(noisy)
    assert model.n_windows==100 and model.optimization_success
    assert np.all(np.isfinite(model.coefficients)) and model.fit_seconds>0
    assert model.predict_step(np.zeros(2),[0]).shape==(2,)


def test_differencing_white_measurement_noise_amplifies_acceleration_variance():
    rng=np.random.default_rng(88);sigma=.03;dt=.05
    measurement=rng.normal(0,sigma,size=500_000)
    error=(measurement[1:]-measurement[:-1])/dt
    np.testing.assert_allclose(np.var(error),2*sigma**2/dt**2,rtol=.02)


def test_process_noise_changes_pendulum_physical_velocity_and_applied_action_is_recorded():
    from experiments.disturbance_robustness import _collect
    clean=_collect("pendulum",[44],1,20,process_std=None,actuator_std=0.)
    disturbed=_collect("pendulum",[44],1,20,process_std=np.array([.1]),actuator_std=0.)
    impulse=float(disturbed.iloc[0].process_impulse)
    clean_next=np.asarray(clean.iloc[0].state_t_plus_1)
    disturbed_next=np.asarray(disturbed.iloc[0].state_t_plus_1)
    assert abs(impulse)>0
    np.testing.assert_allclose(disturbed_next[1]-clean_next[1],impulse,atol=1e-7)
    row=disturbed.iloc[0]
    assert abs(row.action_t[0])<=2.
    actuated=_collect("pendulum",[44],1,20,process_std=None,actuator_std=.2)
    row=actuated.iloc[0]
    assert abs(float(row.action_t[0]-row.command_t[0])-row.actuator_disturbance)<1e-12
    assert abs(row.action_t[0])<=2.


def test_process_noise_changes_cartpole_simulator_state():
    from experiments.disturbance_robustness import _collect
    clean=_collect("cartpole",[44],1,20,process_std=None,actuator_std=0.)
    disturbed=_collect("cartpole",[44],1,20,process_std=np.array([.01,.01]),actuator_std=0.)
    assert len(clean)>0 and len(disturbed)>0
    impulse=np.asarray(disturbed.iloc[0].process_impulse)
    clean_next=np.asarray(clean.iloc[0].state_t_plus_1)
    disturbed_next=np.asarray(disturbed.iloc[0].state_t_plus_1)
    np.testing.assert_allclose(disturbed_next[2:4]-clean_next[2:4],impulse,atol=1e-8)


def test_original_dmdc_named_interface():
    rng=np.random.default_rng(8); A=np.array([[.8,.1],[-.1,.7]]);B=np.array([[.2],[.3]])
    X=rng.normal(size=(2,100));U=rng.normal(size=(1,100));Xn=A@X+B@U
    model=OriginalDMDcModel().fit(X,Xn,U)
    np.testing.assert_allclose(model.predict_step(X[:,0],U[:,0]),Xn[:,0],atol=1e-12)
    np.testing.assert_allclose(model.linearize()[0],A,atol=1e-12)


def test_measurement_noise_is_shared_by_adjacent_transitions():
    from experiments.physics_informed_robustness import _noise_records
    records=pd.DataFrame([{"state_t":np.array([float(i),2.]),
        "state_t_plus_1":np.array([float(i+1),3.]),"episode_id":"ep","step":i}
        for i in range(5)])
    noisy,_=_noise_records(records,.05,seed=13)
    for i in range(4):
        np.testing.assert_array_equal(noisy.iloc[i].state_t_plus_1,noisy.iloc[i+1].state_t)


def test_pendulum_data_collection_repeats_and_splits_by_seed():
    from experiments.physics_informed_comparison import _collect_pendulum
    train=_collect_pendulum([3],1,20,"local")
    repeat=_collect_pendulum([3],1,20,"local")
    validation=_collect_pendulum([503],1,20,"local")
    assert train.episode_id.nunique()==1
    np.testing.assert_allclose(np.vstack(train.state_t),np.vstack(repeat.state_t))
    assert set(train.episode_id).isdisjoint(validation.episode_id)
