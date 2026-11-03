try:
    import pytest
    gym=pytest.importorskip("gymnasium")
    pytest.importorskip("mujoco")
except ImportError:
    pytest=None
    gym=None

def test_environment_imports():
    if gym is None: raise RuntimeError("Gymnasium and MuJoCo are needed for simulator tests")
    for env_id in ["InvertedPendulum-v5","Reacher-v5"]:
        env=gym.make(env_id); obs,_=env.reset(seed=2)
        nxt,_,terminated,truncated,_=env.step(env.action_space.sample())
        assert obs.shape==nxt.shape
        assert isinstance(terminated,bool) and isinstance(truncated,bool)
        env.close()
