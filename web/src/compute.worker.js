// Lazy-loaded only when the laboratory opens. Python source mirrors the project's DMDc,
// SciPy LQR, nonlinear drag transition and metrics interfaces.
import dmdPython from "../../src/dmd.py?raw";
import dmdcPython from "../../src/dmdc.py?raw";
import physicsPython from "../../src/physics_informed.py?raw";
import lqrPython from "../../src/lqr_controller.py?raw";
import metricsPython from "../../src/metrics.py?raw";
let pyodidePromise;
const pySource = String.raw`
import numpy as np, time
from scipy.linalg import solve_discrete_are
from scipy.optimize import root
def fit_dmdc(X,Xn,U,p=None,r=None,affine=False):
 t=time.perf_counter(); X=np.asarray(X,float); Xn=np.asarray(Xn,float); U=np.asarray(U,float)
 if X.ndim!=2 or Xn.shape!=X.shape or U.ndim!=2 or U.shape[1]!=X.shape[1] or X.shape[1]==0: raise ValueError('X, Xn, U must share a nonzero snapshot count')
 Om=np.vstack((X,U,np.ones((1,X.shape[1]))) if affine else (X,U))
 if p is not None and (not isinstance(p,(int,np.integer)) or p<1 or p>min(Om.shape)): raise ValueError('p must be an integer in the augmented snapshot range')
 u,s,vh=np.linalg.svd(Om,full_matrices=False)
 tol=np.finfo(float).eps*max(Om.shape)*s[0]; numerical=int(np.sum(s>tol)); p=numerical if p is None else p
 if p<1 or p>numerical: raise ValueError('p outside numerical rank')
 G=(Xn@vh[:p].T/s[:p])@u[:,:p].T
 n=X.shape[0]; A=G[:,:n]; B=G[:,n:]; err=Xn-A@X-B@U
 offset=G[:,-1] if affine else None
 if offset is not None: err=err-offset[:,None]
 uo,so,_=np.linalg.svd(Xn,full_matrices=False)
 if r is not None and (not isinstance(r,(int,np.integer)) or r<1 or r>min(Xn.shape)): raise ValueError('r must be an integer in the output snapshot range')
 rtol=np.finfo(float).eps*max(Xn.shape)*so[0]; rmax=int(np.sum(so>rtol)); rr=rmax if r is None else r
 if rr<1 or rr>rmax: raise ValueError('r outside numerical rank')
 basis=uo[:,:rr]; Ar=basis.T@A@basis; Br=basis.T@B; vals=np.linalg.eigvals(Ar)
 return {'A':A.tolist(),'B':B.tolist(),'A_reduced':Ar.tolist(),'B_reduced':Br.tolist(),'basis':basis.tolist(),'offset':None if offset is None else offset.tolist(),'eigenvalues':[{'real':float(v.real),'imag':float(v.imag)} for v in vals],'singular_values':s.tolist(),'output_singular_values':so.tolist(),'numerical_rank':numerical,'p':p,'r':rr,'condition_number':float(s[0]/s[p-1]),'rmse':float(np.sqrt(np.mean(err**2))),'seconds':time.perf_counter()-t}
def dmdc_evaluate(model, X, Xn, U):
 A=np.asarray(model['A']);B=np.asarray(model['B']);X=np.asarray(X,float);Xn=np.asarray(Xn,float);U=np.asarray(U,float)
 offset=np.zeros((X.shape[0],1)) if model.get('offset') is None else np.asarray(model['offset'])[:,None]
 residual=Xn-(A@X+B@U+offset)
 return {'prediction_rmse':float(np.sqrt(np.mean(residual**2))),'samples':int(X.shape[1])}
def original_2d_demo(snapshots=8,feedback_gain=1.,excitation=.35,seed=0,initial_state=(4.,7.)):
 A=np.diag([1.5,.1]);B=np.array([[1.],[0.]])
 def collect(noise):
  rng=np.random.default_rng(seed);x=np.asarray(initial_state,float).reshape(2).copy();xs=[];xns=[];us=[]
  for _ in range(int(snapshots)):
   u=-float(feedback_gain)*x[0]+(float(rng.uniform(-noise,noise)) if noise>0 else 0.)
   xn=A@x+B[:,0]*u;xs.append(x.copy());xns.append(xn.copy());us.append([u]);x=xn
  return np.asarray(xs).T,np.asarray(xns).T,np.asarray(us).T
 X,Xn,U=collect(0.)
 ordinary=fit_dmd(X,Xn); known=fit_dmdc_known_B(X,Xn,U,B)
 joint_fixed=fit_dmdc(X,Xn,U,p=min(2,min(X.shape)+1))
 Xi,Xni,Ui=collect(excitation)
 joint_excited=fit_dmdc(Xi,Xni,Ui)
 def predict_linear(A0,x0,actions=None,B0=None):
  x=np.asarray(x0,float).copy();path=[x.tolist()]
  for i in range(int(snapshots)):
   x=A0@x if actions is None else A0@x+B0@np.asarray(actions[:,i],float)
   path.append(x.tolist())
  return path
 def info(matrix,vals=None):
  v=np.linalg.eigvals(matrix) if vals is None else vals
  return {'A':np.asarray(matrix).tolist(),'eigenvalues':[{'real':float(z.real),'imag':float(z.imag)} for z in v]}
 def rank_info(matrix):
  sv=np.linalg.svd(matrix,compute_uv=False);tol=np.finfo(float).eps*max(matrix.shape)*sv[0]
  return int(np.sum(sv>tol)),float(sv[0]/sv[np.sum(sv>tol)-1]) if np.sum(sv>tol) else float('inf')
 augmented=np.vstack((X,U));aug_rank,aug_cond=rank_info(augmented);state_rank,state_cond=rank_info(X)
 return {'true_A':A.tolist(),'true_B':B.tolist(),'ordinary':{**info(ordinary.A,ordinary.eigenvalues),'rank':ordinary.rank,'condition_number':ordinary.condition_number,'prediction_rmse':ordinary.prediction_rmse},'known_B':{**info(known),'rank':state_rank,'condition_number':state_cond,'matrix_error':float(np.linalg.norm(known-A))},'joint_fixed':{'A':joint_fixed.A.tolist(),'B':joint_fixed.B.tolist(),'rank':aug_rank,'required_rank':3,'condition_number':aug_cond,'matrix_error':float(np.linalg.norm(joint_fixed.A-A)+np.linalg.norm(joint_fixed.B-B)),'eigenvalues':[{'real':float(z.real),'imag':float(z.imag)} for z in joint_fixed.eigenvalues]},'joint_excited':{'A':joint_excited.A.tolist(),'B':joint_excited.B.tolist(),'rank':joint_excited.p,'required_rank':3,'condition_number':joint_excited.condition_number,'matrix_error':float(np.linalg.norm(joint_excited.A-A)+np.linalg.norm(joint_excited.B-B)),'eigenvalues':[{'real':float(z.real),'imag':float(z.imag)} for z in joint_excited.eigenvalues]},'fixed_states':np.column_stack((X,Xn[:,-1])).T.tolist(),'excited_states':np.column_stack((Xi,Xni[:,-1])).T.tolist(),'open_loop_states':predict_linear(A,np.asarray(initial_state,float)),'known_B_open_loop_trajectory':predict_linear(known,np.asarray(initial_state,float)),'ordinary_trajectory':predict_linear(ordinary.A,np.asarray(initial_state,float)),'known_B_trajectory':predict_linear(known,np.asarray(initial_state,float),U,B),'joint_fixed_trajectory':predict_linear(joint_fixed.A,np.asarray(initial_state,float),U,joint_fixed.B),'joint_excited_trajectory':predict_linear(joint_excited.A,np.asarray(initial_state,float),Ui,joint_excited.B),'fixed_inputs':U[0].tolist(),'excited_inputs':Ui[0].tolist(),'closed_loop_matrix':(A-B@np.array([[feedback_gain,0.]])).tolist(),'feedback_gain':float(feedback_gain),'excitation':float(excitation)}
def dmdc_rollout(model, state, actions):
 A=np.asarray(model['A']);B=np.asarray(model['B']);x=np.asarray(state,float).reshape(-1);out=[x.tolist()]
 offset=np.zeros_like(x) if model.get('offset') is None else np.asarray(model['offset'],float)
 for action in actions:
  x=A@x+B@np.asarray(action,float).reshape(-1)+offset;out.append(x.tolist())
 return {'trajectory':out}
def structured_cartpole_fit(X,Xn,U,dt):
 X=np.asarray(X,float);Xn=np.asarray(Xn,float);U=np.asarray(U,float)
 p,t,v,w=X;Phi=np.column_stack((np.sin(t),v,w,w**2*np.sin(t),U[0]))
 y=(Xn[2:4]-X[2:4]).T/dt
 coef,_,rank,s=np.linalg.lstsq(Phi,y,rcond=None)
 if rank<Phi.shape[1]: raise ValueError(f'physics-structured features are rank deficient ({rank}/{Phi.shape[1]})')
 residual=Phi@coef-y
 return {'coefficients':coef.T.tolist(),'condition_number':float(s[0]/s[-1]),'training_rmse':float(np.sqrt(np.mean(residual**2))),'parameters':int(coef.size)}
def cartpole_step(model,x,u,dt,structured=False):
 x=np.asarray(x,float).reshape(4);u=float(np.asarray(u).reshape(-1)[0])
 if structured:
  c=np.asarray(model['coefficients']);phi=np.array([np.sin(x[1]),x[2],x[3],x[3]**2*np.sin(x[1]),u]);av,aw=c@phi
  vn=x[2]+dt*av;wn=x[3]+dt*aw
  return np.array([x[0]+.5*dt*(x[2]+vn),x[1]+.5*dt*(x[3]+wn),vn,wn])
 phi=np.array([1.,x[0],np.sin(x[1]),np.cos(x[1]),x[2],x[3],u])
 return np.asarray(model['coefficients'])@phi
def cartpole_rollout(model,state,actions,dt,structured=False):
 x=np.asarray(state,float).reshape(4);out=[x.tolist()]
 for action in actions: x=cartpole_step(model,x,action,dt,structured);out.append(x.tolist())
 return out
def cartpole_equilibrium(model,dt,structured=False):
 result=root(lambda x:cartpole_step(model,x,[0.],dt,structured)-x,np.zeros(4))
 if not result.success or np.linalg.norm(cartpole_step(model,result.x,[0.],dt,structured)-result.x)>1e-7:
  raise ValueError('could not find a zero-input equilibrium for learned model LQR')
 return result.x
def cartpole_linearize(model,dt,structured=False,x0=None,u0=0.,epsilon=1e-6):
 x=np.zeros(4) if x0 is None else np.asarray(x0,float).reshape(4);A=np.empty((4,4));B=np.empty((4,1))
 for j in range(4):
  d=np.zeros(4);d[j]=epsilon
  A[:,j]=(cartpole_step(model,x+d,[u0],dt,structured)-cartpole_step(model,x-d,[u0],dt,structured))/(2*epsilon)
 B[:,0]=(cartpole_step(model,x,[u0+epsilon],dt,structured)-cartpole_step(model,x,[u0-epsilon],dt,structured))/(2*epsilon)
 return A,B
def source_lqr(A,B,Q,R):
 result=design_lqr(A,B,Q,R)
 return {'K':result.K.tolist(),'P':result.riccati.tolist(),'stable':result.stable,'closed_loop_eigenvalues':[{'real':float(v.real),'imag':float(v.imag)} for v in result.closed_loop_eigenvalues],'controllability_rank':result.controllability_rank}
def dmdc_workflow(data):
 train={key:np.asarray(data['train'][key],float) for key in ('X','Xn','U')}
 test={key:np.asarray(data['test'][key],float) for key in ('X','Xn','U')}
 model=fit_dmdc_browser(train['X'],train['Xn'],train['U'],data.get('p'),data.get('r'),data.get('affine',False))
 model['required_rank']=train['X'].shape[0]+train['U'].shape[0]+(1 if data.get('affine',False) else 0)
 model['identifiable']=model['numerical_rank']>=model['required_rank']
 held=dmdc_evaluate(model,test['X'],test['Xn'],test['U'])
 controller=source_lqr(model['A'],model['B'],np.diag([1.,100.,1.,10.]),np.array([[.1]]))
 refA=np.asarray(data['reference_A'],float);refB=np.asarray(data['reference_B'],float)
 reference={'A':refA.tolist(),'B':refB.tolist(),'eigenvalues':[{'real':float(v.real),'imag':float(v.imag)} for v in np.linalg.eigvals(refA)],'controller':source_lqr(refA,refB,np.diag([1.,100.,1.,10.]),np.array([[.1]]))}
 dt=float(data['dt'])
 nonlinear_model=NonlinearFeatureRegressionModel('cartpole',dt).fit(train['X'],train['Xn'],train['U'])
 structured_model=PhysicsInformedCartPole(dt).fit(train['X'],train['Xn'],train['U'])
 def equilibrium(model):
  sol=root(lambda x:model.predict_step(x,[0.])-x,np.zeros(4))
  if not sol.success or np.linalg.norm(model.predict_step(sol.x,[0.])-sol.x)>1e-7: raise ValueError('could not find a zero-input equilibrium for learned-model LQR')
  return sol.x
 nonlinear_eq=equilibrium(nonlinear_model); structured_eq=equilibrium(structured_model)
 def lin(model,x): return model.linearize(x0=x,u0=0.)
 nonlinear_controller=source_lqr(*lin(nonlinear_model,nonlinear_eq),np.diag([1.,100.,1.,10.]),np.array([[.1]]))
 structured_controller=source_lqr(*lin(structured_model,structured_eq),np.diag([1.,100.,1.,10.]),np.array([[.1]]))
 rollout_steps=min(50,test['Xn'].shape[1]);rollout_next=test['Xn'][:,:rollout_steps]
 actions=test['U'][:,:rollout_steps].T.tolist()
 trajectory=dmdc_rollout(model,test['X'][:,0],actions)['trajectory']
 truth=np.column_stack((test['X'][:,0],rollout_next)).T.tolist()
 def rollout(model):
  x=test['X'][:,0].copy();path=[x.tolist()]
  for action in actions: x=model.predict_step(x,action);path.append(np.asarray(x).tolist())
  return path
 nl_trajectory=rollout(nonlinear_model); pi_trajectory=rollout(structured_model)
 scales=np.maximum(np.sqrt(np.mean(train['X']**2,axis=1)),1e-6)
 def metrics(pred,model_obj):
  one=np.column_stack([model_obj.predict_step(test['X'][:,i],test['U'][:,i]) for i in range(test['X'].shape[1])])
  one_error=one-test['Xn']; rolled=np.asarray(pred[1:])-rollout_next[:,:len(pred)-1].T
  return {'one_step_rmse':float(np.sqrt(np.mean(one_error**2))),'normalized_one_step_rmse':float(np.sqrt(np.mean((one_error/scales[:,None])**2))),'rollout_rmse':float(np.sqrt(np.mean(rolled**2)))}
 def pack(model_obj,eq,ctl):
  A,B=lin(model_obj,eq); vals=np.linalg.eigvals(A)
  return {'coefficients':np.asarray(model_obj.coefficients).tolist(),'condition_number':float(model_obj.condition_number),'training_rmse':float(model_obj.training_rmse),'parameters':int(model_obj.n_parameters),'fit_seconds':float(model_obj.fit_seconds),'equilibrium':eq.tolist(),'A':A.tolist(),'B':B.tolist(),'eigenvalues':[{'real':float(v.real),'imag':float(v.imag)} for v in vals],'controller':ctl}
 nonlinear=pack(nonlinear_model,nonlinear_eq,nonlinear_controller); structured=pack(structured_model,structured_eq,structured_controller)
 def forecast_stats(path,model_obj=None):
  arr=np.asarray(path,float); finite=np.all(np.isfinite(arr),axis=1); over=np.max(np.abs(np.nan_to_num(arr,nan=np.inf,posinf=np.inf,neginf=np.inf)),axis=1)>1e6
  bad=np.flatnonzero((~finite)|over); divergence=int(bad[0]) if len(bad) else None
  task_exit=bool(np.any(np.abs(arr[np.isfinite(arr[:,1]),1])>.2))
  endpoint={}
  for h in (1,5,10,20,50):
   endpoint[str(h)]=float(np.sqrt(np.mean(((arr[h]-rollout_next[:,h-1])/scales)**2))) if len(arr)>h and h<=rollout_next.shape[1] and finite[h] else None
  pred=arr[1:min(len(arr),rollout_next.shape[1]+1)]; target=rollout_next[:,:len(pred)].T
  error=pred-target if len(pred) else np.empty((0,4))
  return {'normalized_endpoint_rmse':endpoint,'numerical_divergence_count':int(divergence is not None),'first_divergence_step':divergence,'predicted_task_region_exit':task_exit,'true_task_region_exit':bool(np.any(np.abs(rollout_next[1])>.2)),'normalized_rollout_rmse':float(np.sqrt(np.mean((error/scales)**2))) if error.size else None}
 dmdc_stats=forecast_stats(trajectory);dmdc_stats['one_step_rmse']=held['prediction_rmse'];dmdc_stats['normalized_one_step_rmse']=float(np.sqrt(np.mean(((test['Xn']-np.asarray(model['A'])@test['X']-np.asarray(model['B'])@test['U'])/scales[:,None])**2)))
 nl_stats=forecast_stats(nl_trajectory);pi_stats=forecast_stats(pi_trajectory)
 nl_metrics=metrics(nl_trajectory,nonlinear_model);pi_metrics=metrics(pi_trajectory,structured_model)
 for pack_data,stats in ((nonlinear,nl_stats),(structured,pi_stats)): pack_data.update(stats)
 model.update({'parameters':int(np.asarray(model['A']).size+np.asarray(model['B']).size),'fit_seconds':float(model['seconds'])})
 return {'model':model,'held_out':held,'trajectory':trajectory,'truth':truth,'controller':controller,'reference':reference,'rollout_rmse':float(np.sqrt(np.mean((np.asarray(trajectory[1:])-rollout_next.T)**2))),'dmdc_metrics':dmdc_stats,'nonlinear':nonlinear,'nonlinear_equilibrium':nonlinear_eq.tolist(),'nonlinear_metrics':dict(nl_metrics,**nl_stats),'nonlinear_trajectory':nl_trajectory,'nonlinear_controller':nonlinear_controller,'structured':structured,'structured_equilibrium':structured_eq.tolist(),'structured_metrics':dict(pi_metrics,**pi_stats),'structured_trajectory':pi_trajectory,'structured_controller':structured_controller}
def lqr(A,B,Q,R):
 A,B,Q,R=map(lambda x:np.asarray(x,float),(A,B,Q,R)); P=solve_discrete_are(A,B,Q,R)
 K=np.linalg.solve(R+B.T@P@B,B.T@P@A); return {'K':K.tolist(),'P':P.tolist(),'stable':bool(np.max(np.abs(np.linalg.eigvals(A-B@K)))<1)}
def pendulum_step(theta,omega,u,drag,dt=.05,m=1.,l=1.,g=10.,max_torque=2.,max_speed=8.):
 torque=float(np.clip(u,-max_torque,max_torque)); acc=3*g/(2*l)*np.sin(theta)+3*torque/(m*l*l)-drag*omega*abs(omega)
 wn=float(np.clip(omega+dt*acc,-max_speed,max_speed)); return [float(np.arctan2(np.sin(theta+dt*wn),np.cos(theta+dt*wn))),wn]
def pendulum_fit(X,Xn,U,dt=.05):
 X=np.asarray(X,float);Xn=np.asarray(Xn,float);U=np.asarray(U,float);omega=X[1];omega_n=Xn[1]
 valid=(np.abs(omega)<8-1e-8)&(np.abs(omega_n)<8-1e-8);u=np.clip(U[0,valid],-2,2);F=np.column_stack((np.sin(X[0,valid]),u,omega[valid]));alpha=(omega_n[valid]-omega[valid])/dt
 coef,_,rank,s=np.linalg.lstsq(F,alpha,rcond=None)
 if rank<3: raise ValueError('pendulum acceleration features are not independently excited')
 return {'coefficients':coef.tolist(),'condition_number':float(s[0]/s[-1]),'rmse':float(np.sqrt(np.mean((F@coef-alpha)**2))),'transitions':int(valid.sum())}
def drag_pendulum_rollout(state,actions,drag,dt=.05):
 x=np.asarray(state,float).reshape(2); out=[x.tolist()]
 for u in actions:
  theta,omega=pendulum_step(x[0],x[1],u,drag,dt);x=np.array([theta,omega]);out.append(x.tolist())
 return np.asarray(out).tolist()
def structured_drag_fit(X,Xn,U,dt=.05,include_drag=True):
 X=np.asarray(X,float);Xn=np.asarray(Xn,float);U=np.clip(np.asarray(U,float).reshape(-1),-2,2);theta,omega=X
 Phi=np.column_stack((np.sin(theta),U,omega,omega*np.abs(omega))) if include_drag else np.column_stack((np.sin(theta),U,omega))
 valid=(np.abs(omega)<8-1e-6)&(np.abs(Xn[1])<8-1e-6)
 if valid.sum()<3: raise ValueError('fewer than three unsaturated transitions for structured pendulum fit')
 Phi=Phi[valid]; y=(Xn[1,valid]-omega[valid])/dt
 c,_,rank,s=np.linalg.lstsq(Phi,y,rcond=None)
 if rank<Phi.shape[1]: raise ValueError('structured pendulum feature library is rank deficient')
 return {'coefficients':c.tolist(),'rank':int(rank),'condition_number':float(s[0]/s[-1]),'training_rmse':float(np.sqrt(np.mean((Phi@c-y)**2))),'transitions':int(valid.sum())}
def nonlinear_regression_fit(X,Xn,U,kind='pendulum'):
 X=np.asarray(X,float);Xn=np.asarray(Xn,float);U=np.asarray(U,float)
 if kind=='pendulum':
  t,w=X;Phi=np.vstack((np.ones(X.shape[1]),np.cos(t),np.sin(t),w,U[0]));Y=np.vstack((np.cos(Xn[0]),np.sin(Xn[0]),Xn[1]))
 else:
  p,t,v,w=X;Phi=np.vstack((np.ones(X.shape[1]),p,np.sin(t),np.cos(t),v,w,U[0]));Y=Xn
 coef=np.linalg.lstsq(Phi.T,Y.T,rcond=None)[0].T;res=coef@Phi-Y
 return {'coefficients':coef.tolist(),'condition_number':float(np.linalg.cond(Phi.T)),'rmse':float(np.sqrt(np.mean(res**2))),'parameters':int(coef.size)}
def prediction_metrics(truth,prediction,scale=None):
 truth=np.asarray(truth,float);prediction=np.asarray(prediction,float)
 if truth.shape!=prediction.shape: raise ValueError('truth and prediction shapes differ')
 err=prediction-truth;rmse=float(np.sqrt(np.mean(err**2)));scale=np.sqrt(np.mean(truth**2,axis=0)) if scale is None else np.asarray(scale,float)
 per_state=np.sqrt(np.mean(err**2,axis=0)) if err.ndim>1 else np.array([rmse])
 return {'rmse':rmse,'per_state_rmse':per_state.tolist(),'normalized_rmse':float(np.sqrt(np.mean((err/np.maximum(scale,np.finfo(float).eps))**2)))}
`;
async function getPyodide(){ if(!pyodidePromise) pyodidePromise=(async()=>{const runtime='https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';const {loadPyodide}=await import(/* @vite-ignore */ `${runtime}pyodide.mjs`);const p=await loadPyodide({indexURL:runtime});await p.loadPackage(['numpy','scipy']);await p.runPythonAsync(pySource);for(const [key,value] of Object.entries({_native_dmd:dmdPython,_native_dmdc:dmdcPython,_native_physics:physicsPython,_native_lqr:lqrPython,_native_metrics:metricsPython}))p.globals.set(key,value);await p.runPythonAsync(`exec(_native_dmd, globals())\nexec(_native_dmdc, globals())\nexec(_native_physics, globals())\nexec(_native_lqr, globals())\nexec(_native_metrics, globals())\ndef fit_dmdc_browser(X,Xn,U,p=None,r=None,affine=False):\n result=fit_dmdc(X,Xn,U,p=p,r=r,affine=affine)\n s=result.singular_values; so=result.output_singular_values\n X=np.asarray(X,float); U=np.asarray(U,float)\n Om=np.vstack((X,U,np.ones((1,X.shape[1]))) if affine else (X,U))\n numerical=int(np.sum(s>np.finfo(float).eps*max(Om.shape)*s[0]))\n return {'A':result.A.tolist(),'B':result.B.tolist(),'A_reduced':result.A_reduced.tolist(),'B_reduced':result.B_reduced.tolist(),'basis':result.basis.tolist(),'offset':None if result.affine_offset is None else result.affine_offset.tolist(),'eigenvalues':[{'real':float(v.real),'imag':float(v.imag)} for v in result.eigenvalues],'singular_values':s.tolist(),'output_singular_values':so.tolist(),'numerical_rank':numerical,'p':result.p,'r':result.r,'condition_number':result.condition_number,'rmse':result.reconstruction_rmse,'seconds':result.fit_seconds}`);return p})();return pyodidePromise; }
function codeFor(op){const snippets={dmdc:`_out=fit_dmdc_browser(_d['X'],_d['Xn'],_d['U'],_d.get('p'),_d.get('r'),_d.get('affine',False))`,dmdc_evaluate:`_out=dmdc_evaluate(_d['model'],_d['X'],_d['Xn'],_d['U'])`,dmdc_rollout:`_out=dmdc_rollout(_d['model'],_d['state'],_d['actions'])`,dmdc_workflow:`_out=dmdc_workflow(_d)`,original_2d:`_out=original_2d_demo(_d.get('snapshots',8),_d.get('feedback_gain',1.),_d.get('excitation',.35),_d.get('seed',0),_d.get('initial_state',(4.,7.)))`,lqr:`_out=lqr(_d['A'],_d['B'],_d['Q'],_d['R'])`,pendulum:`_out={'state':pendulum_step(*_d['state'],_d['u'],_d['drag'],_d.get('dt',.05))}`,rollout:`_out={'trajectory':drag_pendulum_rollout(_d['state'],_d['actions'],_d['drag'],_d.get('dt',.05))}`,pendulum_fit:`_m=PhysicsInformedPendulum(dt=_d.get('dt',.05)).fit(_d['X'],_d['Xn'],_d['U'])
_out={'coefficients':_m.coefficients.tolist(),'condition_number':_m.condition_number,'training_rmse':_m.training_rmse,'fit_seconds':_m.fit_seconds,'parameters':_m.n_parameters}`,structured:`_kind=_d.get('kind','cartpole')
_m=(PhysicsInformedPendulum(dt=_d.get('dt',.05)) if _kind=='pendulum' else PhysicsInformedCartPole(dt=_d.get('dt',.04))).fit(_d['X'],_d['Xn'],_d['U'])
_out={'coefficients':_m.coefficients.tolist(),'condition_number':_m.condition_number,'training_rmse':_m.training_rmse,'fit_seconds':_m.fit_seconds,'parameters':_m.n_parameters}`,nonlinear:`_m=NonlinearFeatureRegressionModel(_d.get('kind','pendulum'),_d.get('dt',.05)).fit(_d['X'],_d['Xn'],_d['U'])
_out={'coefficients':_m.coefficients.tolist(),'condition_number':_m.condition_number,'training_rmse':_m.training_rmse,'fit_seconds':_m.fit_seconds,'parameters':_m.n_parameters}`,metrics:`_m=prediction_metrics(_d['truth'],_d['prediction'],_d.get('scale'))
_out={'rmse':float(_m['rmse']),'per_state_rmse':np.asarray(_m['per_state_rmse']).tolist(),'normalized_rmse':float(_m['normalized_rmse'])}`};return snippets[op]??`_out={'error':'unknown operation'}`;}
let requestQueue=Promise.resolve();self.onmessage=({data})=>{requestQueue=requestQueue.then(()=>handle(data)).catch(()=>{});};
async function handle(data){try{const p=await getPyodide();p.globals.set('_payload',JSON.stringify(data.input??{}));const code="import json\n_d=json.loads(_payload)\n"+codeFor(data.op)+"\njson.dumps(_out)";const result=await p.runPythonAsync(code);self.postMessage({id:data.id,ok:true,result:JSON.parse(result)});}catch(e){self.postMessage({id:data.id,ok:false,error:String(e)})}}
