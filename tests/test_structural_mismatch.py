import numpy as np
from gymnasium.envs.classic_control.pendulum import PendulumEnv
from structural_mismatch import (DragPendulumEnv,fit_models,reliability_from_errors,evaluate,DEPLOYABLE)


def test_zero_drag_preserves_gymnasium_transition():
    original=PendulumEnv();changed=DragPendulumEnv(0)
    original.reset(seed=7);changed.reset(seed=7)
    for action in [1.2,-1.7,.4,2.5,-3.]:
        a=original.step(np.array([action]));b=changed.step(np.array([action]))
        np.testing.assert_allclose(a[0],b[0],atol=1e-7)
        np.testing.assert_allclose(a[1],b[1],atol=1e-10)
    original.close();changed.close()


def test_drag_is_applied_inside_acceleration_before_integration():
    env=DragPendulumEnv(.5);env.reset(seed=4);env.state=np.array([.2,1.3]);u=.4
    wn=1.3+.05*(15*np.sin(.2)+3*u-.5*1.3**2)
    env.step([u]);np.testing.assert_allclose(env.state,[.2+.05*wn,wn],atol=1e-12)
    env.close()


def test_reliability_requires_every_prefix_step_and_counts_failures():
    e=np.array([[.01,.06,.01],[.01,.01,.01],[.01,.01,np.inf],[.01,.01,.01]])
    m=reliability_from_errors(e,epsilon=.05,coverage=.9)
    assert m['reliable_horizon']==1
    np.testing.assert_allclose(m['prefix_coverage'],[1,.75,.5])
    assert reliability_from_errors(np.ones((20,5)))['reliable_horizon']==0
    assert reliability_from_errors(np.zeros((40,50)))['reliable_horizon']==50


def test_corrected_model_recovers_drag_and_all_models_share_transition_mask():
    rng=np.random.default_rng(123);env=DragPendulumEnv(.7);env.reset(seed=1)
    states=[];actions=[]
    for ep in range(8):
        env.state=np.array([rng.uniform(-.2,.2),rng.uniform(-1.5,1.5)])
        xs=[env.observed_state()];us=[]
        for k in range(50):
            u=rng.uniform(-2,2);env.step([u]);xs.append(env.observed_state());us.append([u])
        states.append(xs);actions.append(us)
    env.close();states=np.array(states);actions=np.array(actions)
    models,meta=fit_models(states,actions)
    np.testing.assert_allclose(models['Corrected physics'].coefficients,[15,3,0,-.7],atol=2e-5)
    assert meta['fit_transitions']+meta['excluded_saturated']==400
    assert 'Corrected physics' not in DEPLOYABLE
    m=evaluate(models['Corrected physics'],states,actions,meta['state_rms'])
    assert m['reliable_horizon']==50
    assert m['numerical_failure_rate']==0


def test_numerical_failures_cannot_improve_reliability_or_rollout_score():
    class Failed:
        def predict_batch(self,x,u):return np.full_like(x,np.inf)
    m=evaluate(Failed(),np.zeros((40,51,2)),np.zeros((40,50,1)),np.ones(2))
    assert m['reliable_horizon']==0 and m['numerical_failure_rate']==1
    assert m['penalized_rollout_rmse']==1000


def _experiment_functions():
    import runpy
    from pathlib import Path
    return runpy.run_path(str(Path(__file__).resolve().parents[1]/'experiments/structural_mismatch.py'))


def test_unavailable_controller_retains_every_trial_with_failure_penalty(monkeypatch):
    functions=_experiment_functions()
    run=functions['control_trials']
    monkeypatch.setitem(run.__globals__,'local_linearization',lambda model:(np.eye(2),np.zeros((2,1))))
    def reject(*args,**kwargs):
        raise ValueError('unstabilizable')
    monkeypatch.setitem(run.__globals__,'design_lqr',reject)
    trials=[]
    metrics=run(None,drag=0,seed=1,episodes=3,trial_rows=trials)
    assert not metrics['control_available'] and metrics['control_success']==0
    assert len(trials)==3 and all(not t['success'] for t in trials)
    assert all(t['cumulative_state_cost']==metrics['cumulative_state_cost'] for t in trials)


def test_validation_selection_excludes_oracle_and_breaks_horizon_ties_by_rollout():
    select=_experiment_functions()['select_models']
    validation={
        'DMDc':dict(normalized_one_step_rmse=.1,penalized_rollout_rmse=5,reliable_horizon=10),
        'Nonlinear features':dict(normalized_one_step_rmse=.2,penalized_rollout_rmse=2,reliable_horizon=30),
        'Incomplete physics':dict(normalized_one_step_rmse=.3,penalized_rollout_rmse=3,reliable_horizon=30),
        'Corrected physics':dict(normalized_one_step_rmse=0,penalized_rollout_rmse=0,reliable_horizon=50),
    }
    assert select(validation)=={'one_step':'DMDc','rollout':'Nonlinear features','reliability':'Nonlinear features'}
