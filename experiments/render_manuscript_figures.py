"""Render manuscript diagnostics from experiment tables; run Python outside Overleaf.

From the repository root, after the experiment pipeline:
python experiments/render_manuscript_figures.py --results results --output report/figures

For an Overleaf handoff, pass --output ../figures from its reproduction/ directory.
"""
from pathlib import Path
import argparse
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES={'Original DMDc':'DMDc','Nonlinear features':'Nonlinear','Physics-informed':'Structured',
       'Physics-structured LS':'Structured LS','Physics-structured multi-step':'Five-step',
       'Physics-reference LQR':'Reference LQR','Zero':'Zero','Random':'Random'}
COLORS={'DMDc':'#1764ab','Nonlinear':'#d35d12','Structured':'#22814b','Structured LS':'#22814b',
        'Five-step':'#a33883','Reference LQR':'#696969','Zero':'#a77a14','Random':'#bd3c35'}

def render_cartpole_lqr(results, output, metrics):
    """Plot the saved nominal trajectories and their ten-seed cost summaries."""
    controllers = ['Original DMDc', 'Nonlinear features', 'Physics-informed',
                   'Physics-reference LQR']
    labels = ['DMDc', 'Nonlinear', 'Structured', 'Reference']
    styles = ['-', '--', '-.', ':']
    colors = [COLORS[NAMES[name]] for name in controllers]
    cartpole = metrics[metrics.environment.eq('InvertedPendulum-v5')]
    costs = cartpole.groupby('controller').mean_state_cost.agg(['mean', 'std']).loc[controllers]
    fig, (trajectory, cost) = plt.subplots(1, 2, figsize=(7, 2.7), layout='constrained')
    for name, label, style, color in zip(controllers, labels, styles, colors):
        filename = f"rollout_InvertedPendulum-v5_{name.replace(' ', '_')}_100.npz"
        with np.load(results / 'physics_informed/trajectories' / filename) as data:
            trajectory.plot(data['states'][:, 1], label=label, linestyle=style, color=color)
    trajectory.set(xlabel='Step', ylabel='Pole angle (rad)', title='Nominal trial, seed 100')
    trajectory.legend(frameon=False, ncol=2, fontsize=8)
    cost.bar(labels, costs['mean'], yerr=costs['std'], color=colors, capsize=3)
    cost.set(ylabel='Quadratic cost per step', title='Mean across 10 matched trials')
    cost.tick_params(axis='x', labelsize=8)
    for axis in (trajectory, cost):
        axis.grid(axis='y', alpha=.23)
        axis.set_axisbelow(True)
    fig.savefig(output / 'cartpole_lqr.pdf')
    plt.close(fig)


def run(results,output):
    output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
                         'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':9,
                         'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
    clean=pd.read_json(results/'physics_informed/tables/clean_prediction_metrics.json')
    noise=pd.read_csv(results/'physics_informed/tables/noise_sample_efficiency.csv')
    physical=pd.read_csv(results/'disturbance_extension/tables/physical_disturbance_prediction.csv')
    fit=pd.read_csv(results/'disturbance_extension/tables/noise_aware_measurement_fit.csv')
    control=pd.read_csv(results/'disturbance_extension/tables/physical_disturbance_control.csv')
    cleanctl=pd.read_csv(results/'physics_informed/tables/closed_loop_metrics.csv')
    render_cartpole_lqr(results, output, cleanctl)
    paper_spectrum = results/'dmdc_reproduction/figures/paper_eigenvalues.png'
    if paper_spectrum.is_file():
        shutil.copy2(paper_spectrum, output/'paper_eigenvalues.png')
    mismatch=results/'structural_mismatch/study/figures'
    for name in ['mismatch_prediction.png','mismatch_reliability.png','mismatch_selection.png']:
        if (mismatch/name).is_file():shutil.copy2(mismatch/name,output/name)
    # Forecast/stabilization plots already come from the experiment scripts.
    for name in ['pendulum_local_trajectory_prediction.png','pendulum_broad_trajectory_prediction.png',
                 'cartpole_local_trajectory_prediction.png','Pendulum-v1_stabilization_trajectory.png',
                 'InvertedPendulum-v5_stabilization_trajectory.png']:
        shutil.copy2(results/'physics_informed/figures'/name,output/name)

    def style(ax):ax.grid(alpha=.2);ax.set_axisbelow(True)
    def save(fig,name,legend_axes=None,ncol=3):
        if legend_axes:
            handles,labels=legend_axes.get_legend_handles_labels()
            fig.legend(handles,labels,loc='upper center',ncol=ncol,frameon=False)
            fig.tight_layout(rect=(0,0,1,.85))
        else:fig.tight_layout()
        fig.savefig(output/name,bbox_inches='tight');plt.close(fig)
    # Sparse spectra share one legend and use a visible, local unit-circle boundary.
    fig,axs=plt.subplots(1,3,figsize=(6.5,2.65))
    groups=[('Pendulum-v1','local','Pendulum local'),('Pendulum-v1','broad','Pendulum broad'),('InvertedPendulum-v5','local','CartPole local')]
    for ax,(env,regime,title) in zip(axs,groups):
        theta=np.linspace(0,2*np.pi,1000);ax.plot(np.cos(theta),np.sin(theta),ls='--',lw=1,c='.65')
        for j,(_,r) in enumerate(clean[(clean.environment==env)&(clean.regime==regime)].iterrows()):
            vals=np.array([complex(v['real'],v['imag']) if isinstance(v,dict) else complex(v) for v in r.eigenvalues])
            name=NAMES[r.model];ax.scatter(vals.real,vals.imag,s=45,marker=['o','x','+'][j],color=COLORS[name],label=name,zorder=3)
        ax.set(title=title,xlabel='Real part',xlim=(.72,1.28),ylim=(-.21,.21));style(ax)
    axs[0].set_ylabel('Imaginary part');save(fig,'spectra_comparison.png',axs[0])

    for exp,metric,xcol,name,ylabel in [
        ('training_measurement_noise','one_step_rmse','level','physics_noise_rmse.png','Raw one-step RMSE'),
        ('sample_efficiency','one_step_rmse','sample_count','physics_sample_efficiency.png','Raw one-step RMSE')]:
        f=noise[noise.experiment==exp];fig,axs=plt.subplots(1,2,figsize=(6.5,3.15))
        for ax,(env,g) in zip(axs,f.groupby('environment')):
            for model,gg in g.groupby('model'):
                s=gg.groupby(xcol)[metric].agg(med='median',lo=lambda x:x.quantile(.1),hi=lambda x:x.quantile(.9));x=s.index.to_numpy()*(100 if xcol=='level' else 1)
                label=NAMES[model];ax.plot(x,s.med,marker='o',ms=3,c=COLORS[label],label=label);ax.fill_between(x,s.lo,s.hi,color=COLORS[label],alpha=.14)
            ax.set(title='CartPole' if env=='cartpole' else 'Pendulum',xlabel='Noise (% coordinate RMS)' if xcol=='level' else 'Training transitions',ylabel=ylabel,yscale='log');style(ax)
            if xcol=='sample_count':ax.set_xscale('log');ax.set_xticks([100,500,2500]);ax.set_xticklabels(['100','500','2500'])
        save(fig,name,axs[0],2)

    f=noise[noise.experiment=='controller_sensor_noise']
    for metric,name,ylabel in [('success','physics_controller_noise_success.png','Horizon completion'),('mean_state_cost','physics_controller_noise_cost.png','Mean quadratic cost')]:
        fig,axs=plt.subplots(1,2,figsize=(6.5,3.35))
        for ax,(env,g) in zip(axs,f.groupby('environment')):
            for controller,gg in g.groupby('controller'):
                s=gg.groupby('level')[metric].mean();label=NAMES[controller]
                ax.plot(s.index*100,s,marker='o',ms=3,c=COLORS[label],label=label)
            ax.set(title='CartPole' if env=='cartpole' else 'Pendulum',xlabel='Sensor noise (% RMS)',ylabel=ylabel);style(ax)
            if metric=='success':ax.set_ylim(-.05,1.05)
            else:ax.set_yscale('log')
        save(fig,name,axs[0],3)

    fig,axs=plt.subplots(1,2,figsize=(6.5,3.05))
    for ax,(env,g) in zip(axs,fit.groupby('environment')):
        for model,gg in g.groupby('model'):
            s=gg.groupby('level').one_step_rmse.median();label=NAMES[model]
            ax.plot(s.index*100,s,marker='o',ms=3,c=COLORS[label],label=label)
        ax.set(title='CartPole' if env=='cartpole' else 'Pendulum',xlabel='Measurement noise (% RMS)',ylabel='Raw one-step RMSE',yscale='log');style(ax)
    save(fig,'noise_aware_identification.png',axs[0],3)

    # Facet by disturbance so each panel has only the model/controller lines.
    def faceted(frame,is_control,metric,name,ylabel,log=False):
        fig,axs=plt.subplots(2,3,figsize=(6.5,4.8))
        modelcol='controller' if is_control else 'model';mechcol='condition' if is_control else 'mechanism'
        for row,env in enumerate(['pendulum','cartpole']):
            for col,mech in enumerate(['process','actuator','combined']):
                ax=axs[row,col];g=frame[(frame.environment==env)&(frame[mechcol]==mech)]
                for model,gg in g.groupby(modelcol):
                    gg=gg.copy();gg['plot_level']=np.maximum(gg.process_level,gg.actuator_level) if is_control else gg.level
                    s=gg.groupby('plot_level')[metric].mean();label=NAMES[model]
                    ax.plot(s.index*100,s,marker=['o','s','^','x'][list(sorted(g[modelcol].unique())).index(model)],ms=3,c=COLORS[label],label=label,alpha=.85)
                ax.set_title(('Pendulum' if row==0 else 'CartPole')+' / '+mech)
                ax.set_xticks([5,10,20]);ax.set_xlabel('Disturbance level (%)');style(ax)
                if col==0:ax.set_ylabel(ylabel)
                if log:ax.set_yscale('log')
                if metric=='survived_horizon':ax.set_ylim(-.05,1.05)
        handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False)
        fig.tight_layout(rect=(0,0,1,.88));fig.savefig(output/name,bbox_inches='tight');plt.close(fig)
    faceted(physical[physical.evaluation=='matched_disturbance'],False,'one_step_rmse','physical_disturbance_prediction.png','Raw one-step RMSE',True)
    faceted(control,True,'mean_quadratic_cost','physical_disturbance_control_cost.png','Mean quadratic cost',True)
    faceted(control,True,'survived_horizon','physical_disturbance_survival.png','Horizon completion')

    shock=control[control.condition=='impulse_shock'];fig,axs=plt.subplots(1,2,figsize=(6.5,3.25))
    order=['Original DMDc','Physics-structured LS','Physics-structured multi-step','Physics-reference LQR']
    for ax,env in zip(axs,['pendulum','cartpole']):
        g=shock[shock.environment==env].groupby('controller').recovery_steps_after_shock
        med=g.median().reindex(order);q90=g.quantile(.9).reindex(order)
        ax.bar(np.arange(4),med,yerr=np.vstack((np.zeros(4),np.maximum(0,q90-med))),color=[COLORS[NAMES[n]] for n in order],capsize=3)
        ax.set_xticks(range(4),['DMDc','Structured\nLS','Five-step','Reference'],rotation=25,ha='right');ax.set(title='CartPole' if env=='cartpole' else 'Pendulum',ylabel='Recovery steps');style(ax)
    save(fig,'impulse_recovery.png')

    for env in ['Pendulum-v1','InvertedPendulum-v5']:
        g=cleanctl[(cleanctl.environment==env)&(cleanctl.available==True)]
        fig,axs=plt.subplots(1,2,figsize=(6.5,3.4))
        for ax,metric,title in zip(axs,['mean_state_cost','control_effort'],['Mean quadratic cost','Mean squared action']):
            s=g.groupby('controller')[metric].agg(['mean','std']);order=[n for n in ['Original DMDc','Nonlinear features','Physics-informed','Physics-reference LQR','Zero','Random'] if n in s.index];s=s.reindex(order)
            ax.bar(range(len(s)),s['mean'],yerr=s['std'],capsize=2,color=[COLORS[NAMES[n]] for n in order])
            ax.set_xticks(range(len(s)),['DMDc','Nonlinear','Structured','Reference','Zero','Random'][:len(s)],rotation=45,ha='right');ax.set_title(title);style(ax)
            if metric=='mean_state_cost':ax.set_yscale('log')
        save(fig,f'{env}_control_costs.png')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results'));p.add_argument('--output',type=Path,default=Path('report/figures'))
    a=p.parse_args();run(a.results,a.output)
