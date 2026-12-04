"""Independent-collection pilot/study of omitted drag and prediction reliability.

Refit and frozen-nominal models are evaluated separately. The corrected physical
model is diagnostic and excluded from deployable model-selection criteria.
"""
from __future__ import annotations
import argparse,json,sys,hashlib
import importlib.metadata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from structural_mismatch import DragPendulumEnv,fit_models,evaluate,local_linearization,MODEL_ORDER,DEPLOYABLE,wrap_angle
from lqr_controller import design_lqr


def collect(drag,seed,episodes,horizon,angle_bound=.2,velocity_bound=.8):
    rng=np.random.default_rng(seed);env=DragPendulumEnv(drag);states=np.empty((episodes,horizon+1,2));actions=np.empty((episodes,horizon,1))
    try:
        env.reset(seed=seed)
        for ep in range(episodes):
            env.state=np.array([rng.uniform(-angle_bound,angle_bound),rng.uniform(-velocity_bound,velocity_bound)])
            x=env.observed_state();states[ep,0]=x
            for h in range(horizon):
                u=float(np.clip(-12*x[0]-4.5*x[1]+rng.uniform(-1,1),-2,2))
                env.step([u]);x=env.observed_state();states[ep,h+1]=x;actions[ep,h,0]=u
    finally:env.close()
    return states,actions


def control_trials(model,drag,seed,episodes=10,horizon=160,trial_rows=None):
    Q=np.diag([100.,10.]);R=np.array([[.1]])
    A,B=local_linearization(model)
    try:controller=design_lqr(A,B,Q,R,require_stable=True)
    except (ValueError,np.linalg.LinAlgError):
        penalty=float(horizon*(100*np.pi**2+10*8**2))
        if trial_rows is not None:
            trial_rows.extend({'episode':ep,'rng_seed':seed,'success':False,
                               'cumulative_state_cost':penalty,'peak_angle':float('nan'),
                               'saturation_fraction':float('nan')} for ep in range(episodes))
        return {'control_available':False,'control_success':0.,'cumulative_state_cost':penalty,
                'peak_angle':float('nan'),'saturation_fraction':float('nan')}
    rng=np.random.default_rng(seed);env=DragPendulumEnv(drag);cost=[];success=[];peaks=[];sat=[]
    try:
        env.reset(seed=seed)
        for ep in range(episodes):
            env.state=np.array([rng.uniform(-.5,.5),rng.uniform(-1,1)])
            x=env.observed_state();xs=[];cs=[];ss=[]
            impulse=rng.choice([-1.,1.])*.8
            for k in range(horizon):
                requested=float((-controller.K@x)[0]);u=float(np.clip(requested,-2,2))
                cs.append(float(x@Q@x));ss.append(abs(requested)>2);xs.append(x.copy())
                env.step([u])
                if k==40:env.state[1]=np.clip(env.state[1]+impulse,-8,8)
                x=env.observed_state()
            xs=np.asarray(xs);success.append(bool(np.all(np.abs(xs[-25:,0])<=.05)&np.all(np.abs(xs[-25:,1])<=.1)))
            cost.append(sum(cs));peaks.append(float(np.max(np.abs(xs[:,0]))));sat.append(float(np.mean(ss)))
            if trial_rows is not None:trial_rows.append({'episode':ep,'rng_seed':seed,'success':success[-1],'cumulative_state_cost':cost[-1],'peak_angle':peaks[-1],'saturation_fraction':sat[-1]})
    finally:env.close()
    return {'control_available':True,'control_success':float(np.mean(success)),'cumulative_state_cost':float(np.mean(cost)),
            'peak_angle':float(np.mean(peaks)),'saturation_fraction':float(np.mean(sat))}


def select_models(metrics):
    # A fixed, validation-only tie break; corrected model is not a deployable candidate.
    order={name:i for i,name in enumerate(DEPLOYABLE)}
    return {'one_step':min(DEPLOYABLE,key=lambda n:(metrics[n]['normalized_one_step_rmse'],order[n])),
            'rollout':min(DEPLOYABLE,key=lambda n:(metrics[n]['penalized_rollout_rmse'],order[n])),
            'reliability':min(DEPLOYABLE,key=lambda n:(-metrics[n]['reliable_horizon'],metrics[n]['penalized_rollout_rmse'],order[n]))}


def run(output='results/structural_mismatch/study',drags=(0.,.1,.5,2.),repeats=10,transitions=2500,validation_episodes=40,test_episodes=100,control_episodes=10,base_seed=96000,epsilon=.05):
    if drags[0]!=0 or repeats<1 or transitions%100:raise ValueError('first drag must be zero; repeats positive; transitions divisible by 100')
    out=Path(output)
    for sub in ['tables','trajectories','figures']:(out/sub).mkdir(parents=True,exist_ok=True)
    config={'drags':list(drags),'independent_training_collections':repeats,'transitions_collected':transitions,
            'validation_episodes':validation_episodes,'test_episodes':test_episodes,'control_episodes':control_episodes,
            'identification_initial_angle_bound':.2,'identification_initial_velocity_bound':.8,'control_initial_angle_bound':.5,'control_initial_velocity_bound':1.,'control_horizon':160,'control_impulse_step':40,'control_impulse_magnitude':.8,'base_seed':base_seed,'epsilon_radians':epsilon,'coverage':.9,'horizon_cap':50,'measurement_noise':0.,
            'failure_penalty_normalized':1000.,'unavailable_controller_cost':'horizon * (100*pi^2 + 10*8^2), a physical-state cost upper bound','selection_candidates':list(DEPLOYABLE),
            'transfer_validation':'target-condition validation without parameter refitting; nominal advertised horizon also retained',
            'common_training_mask':'exclude transitions touching velocity clipping for all four models'}
    config['source_sha256']={str(p.relative_to(Path(__file__).resolve().parents[1])):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__).resolve(),Path(__file__).resolve().parents[1]/'src/structural_mismatch.py']}
    config['package_versions']={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','gymnasium']}
    config['training_seeds']=[base_seed+i*100000+101 for i in range(repeats)]
    config['validation_seed_offset']=202;config['test_seed_offset']=303;config['control_seed_offset']=404
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    rows=[];selected=[];all_control_trials=[]
    for repeat in range(repeats):
        splitseed=base_seed+repeat*100000;nominal=None;nominal_meta=None;nominal_validation=None
        for drag in drags:
            # Common random numbers pair conditions; independent repeats use disjoint RNG streams.
            train=collect(drag,splitseed+101,transitions//100,100)
            val=collect(drag,splitseed+202,validation_episodes,50);test=collect(drag,splitseed+303,test_episodes,50)
            models,meta=fit_models(*train)
            meta['angle_wrap_transitions']=int(np.sum(np.abs(np.diff(train[0][:,:,0],axis=1))>np.pi))
            np.savez_compressed(out/f'trajectories/drag_{drag:g}_repeat_{repeat}.npz',train_states=train[0],train_actions=train[1],validation_states=val[0],validation_actions=val[1],test_states=test[0],test_actions=test[1])
            if drag==0:nominal=models;nominal_meta=meta
            for protocol,fits,fmeta in [('refit',models,meta),('frozen_nominal',nominal,nominal_meta)]:
                vm={};localrows={}
                for name,model in fits.items():
                    v=evaluate(model,*val,fmeta['state_rms'],epsilon);t=evaluate(model,*test,fmeta['state_rms'],epsilon)
                    vm[name]=v
                    trials=[]
                    ctl=control_trials(model,drag,splitseed+404,control_episodes,trial_rows=trials) if control_episodes else {}
                    all_control_trials.extend({**t,'repeat':repeat,'drag':drag,'protocol':protocol,'model':name} for t in trials)
                    row={'repeat':repeat,'drag':drag,'protocol':protocol,'model':name,**fmeta,
                         'fitted_parameters':model.n_parameters,'condition_number':model.condition_number,'feature_rank':getattr(model,'feature_rank',getattr(getattr(model,'result',None),'p',0)),
                         'fitted_coefficients':getattr(model,'coefficients',np.column_stack((model.A,model.B)) if name=='DMDc' else None).tolist(),
                         **{'validation_'+k:v[k] for k in ['normalized_one_step_rmse','penalized_rollout_rmse','reliable_horizon','wilson_horizon','numerical_failure_rate']},
                         **{'test_'+k:t[k] for k in ['normalized_one_step_rmse','penalized_rollout_rmse','reliable_horizon','wilson_horizon','numerical_failure_rate']},**ctl}
                    advertised=(nominal_validation[name]['reliable_horizon'] if protocol=='frozen_nominal' and nominal_validation else v['reliable_horizon'])
                    row['nominal_advertised_horizon']=advertised
                    row['test_coverage_at_validation_horizon']=t['prefix_coverage'][v['reliable_horizon']-1] if v['reliable_horizon'] else np.nan
                    row['test_coverage_at_nominal_horizon']=t['prefix_coverage'][advertised-1] if advertised else np.nan
                    row['test_coverage_50']=t['prefix_coverage'][-1]
                    rows.append(row);localrows[name]=row
                    for split,metric in [('validation',v),('test',t)]:
                        pd.DataFrame({'horizon':range(1,51),'prefix_coverage':metric['prefix_coverage'],'pointwise_wilson_lower':metric['pointwise_wilson_lower']}).assign(repeat=repeat,drag=drag,protocol=protocol,model=name,split=split).to_csv(out/f'tables/coverage_{repeat}_{drag:g}_{protocol}_{name.replace(" ","_")}_{split}.csv',index=False)
                if drag==0 and protocol=='refit':nominal_validation=vm
                for criterion,name in select_models(vm).items():
                    selected.append({'repeat':repeat,'drag':drag,'protocol':protocol,'criterion':criterion,'selected_model':name,
                                     **{k:localrows[name][k] for k in ['test_reliable_horizon','test_coverage_at_validation_horizon','test_penalized_rollout_rmse']},
                                     **{k:localrows[name][k] for k in ['control_available','control_success','cumulative_state_cost'] if k in localrows[name]}})
            print(f'Completed collection {repeat+1}/{repeats}, drag={drag:g}',flush=True)
    df=pd.DataFrame(rows);df.to_json(out/'tables/model_metrics.json',orient='records',indent=2);df.to_csv(out/'tables/model_metrics.csv',index=False)
    pd.DataFrame(selected).to_csv(out/'tables/model_selection.csv',index=False)
    pd.DataFrame(all_control_trials).to_csv(out/'tables/control_episode_metrics.csv',index=False)
    summary=df.groupby(['protocol','drag','model'])[['test_normalized_one_step_rmse','validation_reliable_horizon','test_reliable_horizon','test_coverage_at_validation_horizon','control_success','cumulative_state_cost']].agg(['median',lambda x:x.quantile(.1),lambda x:x.quantile(.9)])
    summary.to_csv(out/'tables/model_summary.csv')
    paired=[];sel=pd.DataFrame(selected)
    if 'cumulative_state_cost' in sel:
        for (protocol,drag),g in sel.groupby(['protocol','drag']):
            p=g.pivot(index='repeat',columns='criterion',values='cumulative_state_cost')
            for comparison in ['one_step','rollout']:
                diff=(p['reliability']-p[comparison]).to_numpy();rng=np.random.default_rng(7105)
                means=np.mean(rng.choice(diff,size=(10000,len(diff)),replace=True),axis=1)
                paired.append({'protocol':protocol,'drag':drag,'comparison':'reliability minus '+comparison,'paired_n':len(diff),'mean_cost_difference':diff.mean(),'bootstrap_95_low':np.quantile(means,.025),'bootstrap_95_high':np.quantile(means,.975)})
        pd.DataFrame(paired).to_csv(out/'tables/paired_selection_cost.csv',index=False)
    plot(df,pd.DataFrame(selected),out/'figures')
    return df,pd.DataFrame(selected)


def plot(metrics,selection,output):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#1764ab','#d35d12','#b33b48','#22814b']
    for value,label,filename,log in [('test_normalized_one_step_rmse','Normalized one-step RMSE','mismatch_prediction.png',True),('test_reliable_horizon','Reliable horizon (steps)','mismatch_reliability.png',False)]:
        fig,axs=plt.subplots(1,2,figsize=(6.5,3.2))
        for ax,protocol in zip(axs,['refit','frozen_nominal']):
            f=metrics[metrics.protocol==protocol]
            for name,color in zip(MODEL_ORDER,colors):
                g=f[f.model==name].groupby('drag')[value];m=g.median();ax.plot(m.index,m,marker='o',ms=3,label=name,color=color)
                ax.fill_between(m.index,g.quantile(.1),g.quantile(.9),color=color,alpha=.12)
            ax.set(title='Refitted per condition' if protocol=='refit' else 'Frozen nominal parameters',xlabel='Nonlinear drag coefficient d',ylabel=label);ax.grid(alpha=.2)
            if log:ax.set_yscale('log')
            else:ax.set_ylim(-1,52)
        handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False)
        fig.tight_layout(rect=(0,0,1,.83));fig.savefig(output/filename,dpi=220,bbox_inches='tight');plt.close(fig)
    if 'cumulative_state_cost' in selection:
        fig,axs=plt.subplots(1,2,figsize=(6.5,3.0))
        for ax,protocol in zip(axs,['refit','frozen_nominal']):
            for criterion,g in selection[selection.protocol==protocol].groupby('criterion'):
                m=g.groupby('drag').cumulative_state_cost.mean();ax.plot(m.index,m,marker='o',label=criterion)
            ax.set(title=protocol.replace('_',' ').title(),xlabel='Nonlinear drag coefficient d',ylabel='Selected controller state cost');ax.grid(alpha=.2)
        fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False);fig.tight_layout(rect=(0,0,1,.85));fig.savefig(output/'mismatch_selection.png',dpi=220,bbox_inches='tight');plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='results/structural_mismatch/study');p.add_argument('--drags',type=float,nargs='+',default=[0,.1,.5,2]);p.add_argument('--repeats',type=int,default=10);p.add_argument('--transitions',type=int,default=2500);p.add_argument('--validation-episodes',type=int,default=40);p.add_argument('--test-episodes',type=int,default=100);p.add_argument('--control-episodes',type=int,default=10);p.add_argument('--base-seed',type=int,default=96000)
    a=p.parse_args();run(a.output,tuple(a.drags),a.repeats,a.transitions,a.validation_episodes,a.test_episodes,a.control_episodes,a.base_seed)
