"""Gymnasium simulation helpers and independent finite-difference model reference."""
import gymnasium as gym
import numpy as np

def make_environment(name,render=False):
    env_id=name if name.endswith("-v5") else f"{name}-v5"
    return gym.make(env_id,render_mode="human" if render else None)

def step_transition(env,action):
    observation,reward,terminated,truncated,info=env.step(action)
    return observation,reward,bool(terminated),bool(truncated),info

def linearize_gymnasium(env_name, equilibrium_state=None, input_equilibrium=None, epsilon=1e-5, seed=0):
    """Numerically linearize the one-step simulator map around equilibrium.

    This reference benchmark uses Gymnasium's state vector directly and is not
    used by DMDc fitting. It perturbs qpos/qvel and MuJoCo controls.
    """
    env=make_environment(env_name); plant=env.unwrapped
    try:
        env.reset(seed=seed)
        model=plant.model; data=plant.data
        nq,nv,nu=model.nq,model.nv,model.nu
        if equilibrium_state is None:
            x0=np.r_[data.qpos.copy(),data.qvel.copy()]
        else: x0=np.asarray(equilibrium_state,float)
        if x0.size!=nq+nv: raise ValueError("equilibrium state must match qpos and qvel dimensions")
        u0=np.zeros(nu) if input_equilibrium is None else np.asarray(input_equilibrium,float).reshape(nu)
        def f(x,u):
            plant.set_state(x[:nq],x[nq:]); plant.data.ctrl[:]=u
            # MuJoCo model timestep/control substeps are faithfully applied.
            import mujoco
            mujoco.mj_step(plant.model,plant.data,nstep=plant.frame_skip)
            return np.r_[plant.data.qpos.copy(),plant.data.qvel.copy()]
        state_dim=nq+nv; A=np.empty((state_dim,state_dim)); B=np.empty((state_dim,nu))
        for i in range(state_dim):
            delta=np.zeros(state_dim); delta[i]=epsilon
            A[:,i]=(f(x0+delta,u0)-f(x0-delta,u0))/(2*epsilon)
        for j in range(nu):
            delta=np.zeros(nu); delta[j]=epsilon
            B[:,j]=(f(x0,u0+delta)-f(x0,u0-delta))/(2*epsilon)
        return A,B,x0,u0
    finally: env.close()
