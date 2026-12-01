// Lazy-loaded only when the laboratory opens. Python source mirrors the project's DMDc,
// SciPy LQR, nonlinear drag transition and metrics interfaces.
let pyodidePromise;
const pySource = String.raw`
import numpy as np, time
from scipy.linalg import solve_discrete_are
def fit_dmdc(X,Xn,U,p=None,r=None,affine=False):
 t=time.perf_counter(); X=np.asarray(X,float); Xn=np.asarray(Xn,float); U=np.asarray(U,float)
 if X.ndim!=2 or Xn.shape!=X.shape or U.ndim!=2 or U.shape[1]!=X.shape[1] or X.shape[1]==0: raise ValueError('X, Xn, U must share a nonzero snapshot count')
 Om=np.vstack((X,U,np.ones((1,X.shape[1]))) if affine else (X,U)); u,s,vh=np.linalg.svd(Om,full_matrices=False)
 tol=np.finfo(float).eps*max(Om.shape)*s[0]; numerical=int(np.sum(s>tol)); p=numerical if p is None else int(p)
 if p<1 or p>numerical: raise ValueError('p outside numerical rank')
 G=(Xn@vh[:p].T/s[:p])@u[:,:p].T
 n=X.shape[0]; A=G[:,:n]; B=G[:,n:]; err=Xn-A@X-B@U
 offset=G[:,-1] if affine else None
 if offset is not None: err=err-offset[:,None]
 uo,so,_=np.linalg.svd(Xn,full_matrices=False)
 rtol=np.finfo(float).eps*max(Xn.shape)*so[0]; rmax=int(np.sum(so>rtol)); rr=rmax if r is None else int(r)
 if rr<1 or rr>rmax: raise ValueError('r outside numerical rank')
 basis=uo[:,:rr]; Ar=basis.T@A@basis; Br=basis.T@B; vals=np.linalg.eigvals(Ar)
 return {'A':A.tolist(),'B':B.tolist(),'A_reduced':Ar.tolist(),'B_reduced':Br.tolist(),'basis':basis.tolist(),'offset':None if offset is None else offset.tolist(),'eigenvalues':[{'real':float(v.real),'imag':float(v.imag)} for v in vals],'p':p,'r':rr,'condition_number':float(s[0]/s[p-1]),'rmse':float(np.sqrt(np.mean(err**2))),'seconds':time.perf_counter()-t}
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
 X=np.asarray(X,float);Xn=np.asarray(Xn,float);U=np.asarray(U,float).reshape(-1);theta,omega=X
 Phi=np.column_stack((np.sin(theta),U,omega,omega*np.abs(omega))) if include_drag else np.column_stack((np.sin(theta),U,omega))
 valid=(np.abs(omega)<8-1e-6)&(np.abs(Xn[1])<8-1e-6); Phi=Phi[valid]; y=(Xn[1,valid]-omega[valid])/dt
 c,_,rank,s=np.linalg.lstsq(Phi,y,rcond=None)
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
 return {'rmse':rmse,'per_state_rmse':np.sqrt(np.mean(err**2,axis=0)).tolist(),'normalized_rmse':float(np.sqrt(np.mean((err/np.maximum(scale,np.finfo(float).eps))**2)))}
`;
async function getPyodide(){ if(!pyodidePromise) pyodidePromise=(async()=>{const loaderURL=new URL(`${import.meta.env.BASE_URL}pyodide/`,self.location.origin);const {loadPyodide}=await import(/* @vite-ignore */ new URL('pyodide.mjs',loaderURL).href);const p=await loadPyodide({indexURL:'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/'});await p.loadPackage(['numpy','scipy']);await p.runPythonAsync(pySource);return p})();return pyodidePromise; }
function codeFor(op){const snippets={dmdc:`_out=fit_dmdc(_d['X'],_d['Xn'],_d['U'],_d.get('p'),_d.get('r'),_d.get('affine',False))`,lqr:`_out=lqr(_d['A'],_d['B'],_d['Q'],_d['R'])`,pendulum:`_out={'state':pendulum_step(*_d['state'],_d['u'],_d['drag'],_d.get('dt',.05))}`,rollout:`_out={'trajectory':drag_pendulum_rollout(_d['state'],_d['actions'],_d['drag'],_d.get('dt',.05))}`,pendulum_fit:`_out=pendulum_fit(_d['X'],_d['Xn'],_d['U'],_d.get('dt',.05))`,structured:`_out=structured_drag_fit(_d['X'],_d['Xn'],_d['U'],_d.get('dt',.05),_d.get('include_drag',True))`,nonlinear:`_out=nonlinear_regression_fit(_d['X'],_d['Xn'],_d['U'],_d.get('kind','pendulum'))`,metrics:`_out=prediction_metrics(_d['truth'],_d['prediction'],_d.get('scale'))`};return snippets[op]??`_out={'error':'unknown operation'}`;}
let requestQueue=Promise.resolve();self.onmessage=({data})=>{requestQueue=requestQueue.then(()=>handle(data)).catch(()=>{});};
async function handle(data){try{const p=await getPyodide();p.globals.set('_payload',JSON.stringify(data.input??{}));const code="import json\n_d=json.loads(_payload)\n"+codeFor(data.op)+"\njson.dumps(_out)";const result=await p.runPythonAsync(code);self.postMessage({id:data.id,ok:true,result:JSON.parse(result)});}catch(e){self.postMessage({id:data.id,ok:false,error:String(e)})}}
