"""Seed-separated trajectory collection with episode-safe transitions."""
import numpy as np
import pandas as pd
from state_transforms import pendulum_state, reacher_state

def collect_trajectories(env_factory, env_name, seeds, episodes=4, horizon=250, action_scale=.7):
    """Collect transitions; each episode gets a seeded environment reset.

    Gymnasium environments are recreated per seed because `reset(seed=...)`
    provides deterministic streams, while resetting with the same seed every
    episode could repeat the same initial conditions.
    """
    records=[]
    transform=pendulum_state if "InvertedPendulum" in env_name else reacher_state
    for seed in seeds:
        env=env_factory(env_name)
        try:
            for episode in range(episodes):
                # Disjoint deterministic episode seeds for different base seeds.
                episode_seed=int(seed*1000+episode)
                obs,_=env.reset(seed=episode_seed)
                # Seed the action space separately so action excitation is reproducible.
                env.action_space.seed(episode_seed+100000)
                state=transform(obs)
                for step in range(horizon):
                    action=env.action_space.sample()*action_scale
                    next_obs,_,terminated,truncated,_=env.step(action)
                    next_state=transform(next_obs,state[:2]) if transform is reacher_state else transform(next_obs)
                    records.append({"state_t":state,"action_t":np.asarray(action).reshape(-1),
                        "state_t_plus_1":next_state,"episode_id":f"{seed}:{episode}","seed":episode_seed,
                        "terminated":bool(terminated),"truncated":bool(truncated),"step":step})
                    state=next_state
                    if terminated or truncated: break
        finally: env.close()
    return pd.DataFrame.from_records(records)

def snapshots_from_records(records):
    """Return column-oriented arrays; episode boundaries are excluded on collection."""
    if records.empty: raise ValueError("no transitions were collected")
    return (np.column_stack(records.state_t.to_list()),
            np.column_stack(records.state_t_plus_1.to_list()),
            np.column_stack(records.action_t.to_list()))

def add_measurement_noise(records, relative_rms, seed):
    """Apply independent Gaussian measurement noise once per episode observation."""
    if relative_rms<0: raise ValueError("noise level must be nonnegative")
    rng=np.random.default_rng(seed); states=np.vstack(records.state_t.to_list())
    scale=float(np.sqrt(np.mean(states**2)))
    sigma=relative_rms*scale
    noisy=records.copy(deep=True); cache={}
    for idx,row in noisy.iterrows():
        left_key=(row.episode_id,int(row.step)); right_key=(row.episode_id,int(row.step)+1)
        if left_key not in cache: cache[left_key]=row.state_t+rng.normal(0,sigma,size=len(row.state_t))
        if right_key not in cache: cache[right_key]=row.state_t_plus_1+rng.normal(0,sigma,size=len(row.state_t_plus_1))
        noisy.at[idx,"state_t"]=cache[left_key]; noisy.at[idx,"state_t_plus_1"]=cache[right_key]
    return noisy,sigma
