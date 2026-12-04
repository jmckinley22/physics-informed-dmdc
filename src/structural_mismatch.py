"""Controlled omitted-drag models and finite-sample prediction diagnostics.

Reliability horizons are empirical validation statistics, not control guarantees.
"""
from __future__ import annotations
import numpy as np
from gymnasium.envs.classic_control.pendulum import PendulumEnv, angle_normalize
from dmdc import OriginalDMDcModel
from physics_informed import wrap_angle

MODEL_ORDER=('DMDc','Nonlinear features','Incomplete physics','Corrected physics')
DEPLOYABLE=MODEL_ORDER[:3]

class DragPendulumEnv(PendulumEnv):
    """Adapt Gymnasium v1.2.0 Pendulum-v1 with quadratic drag before integration.

    https://github.com/Farama-Foundation/Gymnasium/blob/v1.2.0/gymnasium/envs/classic_control/pendulum.py
    The Gymnasium MIT notice is recorded in web/public/THIRD_PARTY_NOTICES.txt.
    """
    def __init__(self,drag=0.):
        super().__init__(render_mode=None)
        if not np.isfinite(drag) or drag<0:raise ValueError('drag must be finite and nonnegative')
        self.drag=float(drag)

    def step(self,u):
        theta,omega=self.state
        torque=float(np.clip(np.asarray(u).reshape(-1)[0],-self.max_torque,self.max_torque))
        self.last_u=torque
        cost=angle_normalize(theta)**2+.1*omega**2+.001*torque**2
        acceleration=3*self.g/(2*self.l)*np.sin(theta)+3*torque/(self.m*self.l**2)-self.drag*omega*abs(omega)
        wn=float(np.clip(omega+self.dt*acceleration,-self.max_speed,self.max_speed))
        self.state=np.array([theta+self.dt*wn,wn])
        return self._get_obs(),-float(cost),False,False,{}

    def observed_state(self):
        obs=self._get_obs()
        return np.array([np.arctan2(obs[1],obs[0]),obs[2]],dtype=float)

class StructuredDragModel:
    def __init__(self,include_drag=False,dt=.05):
        self.include_drag=include_drag;self.dt=dt;self.n_parameters=4 if include_drag else 3

    def features(self,x,u):
        theta,omega=np.asarray(x).T
        values=[np.sin(theta),np.asarray(u).reshape(-1),omega]
        if self.include_drag:values.append(omega*np.abs(omega))
        return np.column_stack(values)

    def fit(self,X,Xn,U):
        F=self.features(X.T,U.T);target=(Xn[1]-X[1])/self.dt
        self.coefficients,_,self.feature_rank,_=np.linalg.lstsq(F,target,rcond=None)
        self.condition_number=float(np.linalg.cond(F))
        return self

    def predict_batch(self,x,u):
        x=np.asarray(x);wn=np.clip(x[:,1]+self.dt*(self.features(x,u)@self.coefficients),-8,8)
        return np.column_stack((wrap_angle(x[:,0]+self.dt*wn),wn))

    def predict_step(self,x,u):return self.predict_batch(np.asarray(x).reshape(1,2),np.asarray(u).reshape(1,1))[0]

class ExpandedNonlinearModel:
    """Direct next-state LS, with drag and interaction candidates; no kinematic update."""
    def features(self,x,u):
        t,w=np.asarray(x).T;u=np.asarray(u).reshape(-1);s=np.sin(t);c=np.cos(t);q=w*np.abs(w)
        return np.column_stack([np.ones(len(t)),s,c,w,u,q,w*s,w*c,u*s,u*c,q*s,q*c,w*w*s,w*w*c,w*u*s,w*u*c,u*u*s,u*u*c])

    def fit(self,X,Xn,U):
        F=self.features(X.T,U.T);self.scales=np.maximum(np.sqrt(np.mean(F**2,axis=0)),1e-12)
        F=F/self.scales;Y=np.column_stack((np.cos(Xn[0]),np.sin(Xn[0]),Xn[1]))
        self.coefficients,_,self.feature_rank,_=np.linalg.lstsq(F,Y,rcond=1e-10)
        self.condition_number=float(np.linalg.cond(F));self.n_parameters=int(self.coefficients.size)
        return self

    def predict_batch(self,x,u):
        Y=(self.features(x,u)/self.scales)@self.coefficients
        return np.column_stack((np.arctan2(Y[:,1],Y[:,0]),Y[:,2]))

    def predict_step(self,x,u):return self.predict_batch(np.asarray(x).reshape(1,2),np.asarray(u).reshape(1,1))[0]


def fit_models(states,actions):
    """Every model receives exactly the same unsaturated transition subset."""
    X=states[:,:-1].reshape(-1,2).T;Xn=states[:,1:].reshape(-1,2).T;U=actions.reshape(-1,1).T
    valid=(np.abs(X[1])<8-1e-6)&(np.abs(Xn[1])<8-1e-6)
    X,Xn,U=X[:,valid],Xn[:,valid],U[:,valid]
    if X.shape[1]<100:raise ValueError('insufficient unsaturated training transitions')
    models={'DMDc':OriginalDMDcModel().fit(X,Xn,U),'Nonlinear features':ExpandedNonlinearModel().fit(X,Xn,U),
            'Incomplete physics':StructuredDragModel().fit(X,Xn,U),'Corrected physics':StructuredDragModel(True).fit(X,Xn,U)}
    return models,{'fit_transitions':int(valid.sum()),'collected_transitions':len(valid),'excluded_saturated':int((~valid).sum()),
                   'state_rms':np.maximum(np.sqrt(np.mean(X**2,axis=1)),1e-6).tolist()}


def predict_batch(model,x,u):
    if isinstance(model,OriginalDMDcModel):return x@model.A.T+np.asarray(u).reshape(-1,1)@model.B.T
    return model.predict_batch(x,u)


def local_linearization(model,epsilon=1e-6):
    A=np.empty((2,2));B=np.empty((2,1));zero=np.zeros(2)
    for j in range(2):
        delta=zero.copy();delta[j]=epsilon
        y=predict_batch(model,np.vstack([delta,-delta]),np.zeros((2,1)))
        difference=y[0]-y[1];difference[0]=wrap_angle(difference[0]);A[:,j]=difference/(2*epsilon)
    y=predict_batch(model,np.zeros((2,2)),np.array([[epsilon],[-epsilon]]))
    difference=y[0]-y[1];difference[0]=wrap_angle(difference[0]);B[:,0]=difference/(2*epsilon)
    return A,B


def reliability_from_errors(angle_errors,epsilon=.05,coverage=.9):
    """Prefix coverage with failed forecasts encoded as infinity, H=0 allowed.

    The Wilson diagnostic is pointwise one-sided 95%, not a uniform confidence bound.
    """
    errors=np.asarray(angle_errors,float)
    if errors.ndim!=2 or not len(errors):raise ValueError('need nonempty episodes-by-horizon errors')
    good=np.maximum.accumulate(np.abs(errors),axis=1)<=epsilon
    n=len(good);rate=good.mean(axis=0);z=1.6448536269514722
    lower=(rate+z*z/(2*n)-z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n)))/(1+z*z/n)
    def horizon(values):
        ids=np.flatnonzero(values>=coverage-1e-12)
        return int(ids[-1]+1) if len(ids) else 0
    return {'reliable_horizon':horizon(rate),'wilson_horizon':horizon(lower),'prefix_coverage':rate.tolist(),
            'pointwise_wilson_lower':lower.tolist(),'episode_count':n,'epsilon':epsilon,'coverage':coverage,
            'horizon_cap':errors.shape[1]}


def evaluate(model,states,actions,scales,epsilon=.05,coverage=.9,failure_penalty=1000., *, include_episodes=False):
    n,H=actions.shape[:2];scales=np.asarray(scales)
    pred=predict_batch(model,states[:,:-1].reshape(-1,2),actions.reshape(-1,1))
    error=states[:,1:].reshape(-1,2)-pred;error[:,0]=wrap_angle(error[:,0])
    one=float(np.sqrt(np.mean((error/scales)**2))) if np.isfinite(error).all() else float('inf')
    x=states[:,0].copy();alive=np.ones(n,bool);angles=np.full((n,H),np.inf);squared=np.full((n,H,2),failure_penalty**2)
    for h in range(H):
        with np.errstate(over='ignore',invalid='ignore'):
            y=predict_batch(model,x,actions[:,h])
        alive &= np.isfinite(y).all(axis=1)&(np.max(np.abs(y),axis=1)<1e6)
        e=states[:,h+1]-y;e[:,0]=wrap_angle(e[:,0])
        angles[alive,h]=np.abs(e[alive,0]);squared[alive,h]=np.minimum((e[alive]/scales)**2,failure_penalty**2)
        x=np.where(alive[:,None],y,0.)
    rel=reliability_from_errors(angles,epsilon,coverage)
    episodes = {}
    if include_episodes:
        finite_prefix = np.maximum.accumulate(angles, axis=1)
        one_step_errors = (error.reshape(n, H, 2) / scales)**2
        episodes['episodes'] = [
            {'episode': i, 'tolerance_prefix': int(np.sum(finite_prefix[i] <= epsilon)),
             'finite_steps': int(np.isfinite(angles[i]).sum()),
             'normalized_one_step_rmse': float(np.sqrt(one_step_errors[i].mean())),
             'penalized_rollout_rmse': float(np.sqrt(squared[i].mean()))}
            for i in range(n)
        ]
    return {'normalized_one_step_rmse':one,'penalized_rollout_rmse':float(np.sqrt(np.mean(squared))),
            'numerical_failure_rate':float((~alive).mean()),**rel,**episodes}
