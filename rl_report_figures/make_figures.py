#!/usr/bin/env python3
"""Publication figures for the S&DS 6190 follow-up report.
Python 3.9+, numpy, pandas, matplotlib. No training or simulation.
Default: exact archived summary CSVs for C3/F3-D/F3-E; earlier log-derived
summaries stay explicitly identified. --snapshot reproduces supplied previews.
"""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter

HERE=Path(__file__).resolve().parent
P=argparse.ArgumentParser(description=__doc__)
P.add_argument('--root', type=Path, default=Path.cwd(), help='CORL root')
P.add_argument('--out', type=Path, default=HERE/'figures')
P.add_argument('--snapshot', action='store_true', help='Use supplied rounded logged summaries for all figures')
a=P.parse_args(); out=a.out; out.mkdir(parents=True,exist_ok=True)
(out/'plot_data').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'figure.dpi':130,'savefig.dpi':300})
BLUE='#2878B5'; ORANGE='#D55E00'; GREEN='#16836C'; GRAY='#777777'; PURPLE='#795AA4'; LIGHT='#C9D6E2'
N=[128,512,2048]; modes=['correct','noise05','noise10','shuffled']; labels=['Correct','Noise 0.5','Noise 1.0','Shuffled']; colors=[BLUE,ORANGE,GREEN,GRAY]
C3='results/p35_outcome/p35_c_c3_statistical_analysis_20261210_194442'
D='results/p4_inventory/p47_f3d_analysis_20261210_130807'
E='results/p4_inventory/p47_f3e_analysis_20261210_194845'
raw={'hopper_overall':C3+'/overall_bootstrap.csv','hopper_test_cells':C3+'/conditional_bootstrap.csv','hopper_agreement':C3+'/split_consistency.csv','hopper_audit':C3+'/completion_audit.csv','utility_robustness':D+'/robustness_summary.csv','utility_signal':D+'/signal_summary.csv','slack_performance':E+'/performance_summary.csv','slack_bootstrap':E+'/paired_bootstrap.csv','slack_failures':E+'/observed_failures.csv','slack_signal':E+'/signal_summary.csv'}
manifest={}; cache={}
def load(name):
    if name in cache:return cache[name].copy()
    p=(a.root/raw[name]) if (name in raw and not a.snapshot) else HERE/'data'/f'{name}.csv'
    if not p.is_file(): raise FileNotFoundError(f'{p} missing. Use --snapshot only for log-derived previews; do not silently substitute.')
    d=pd.read_csv(p); cache[name]=d
    manifest[name]={'path':str(p),'source':'Bouchet analysis CSV' if name in raw and not a.snapshot else 'supplied logged summary (rounded where printed)','sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'rows':len(d)}
    d.to_csv(out/'plot_data'/f'{name}.csv',index=False)
    return d.copy()
def save(fig,name):
    fig.savefig(out/f'{name}.pdf',bbox_inches='tight',pad_inches=.06)
    fig.savefig(out/f'{name}.png',bbox_inches='tight',pad_inches=.06)
    plt.close(fig); print('[FIGURE]',name)
def axes(w=6.8,h=2.8):return plt.subplots(figsize=(w,h),constrained_layout=True)
def panel(ax,s):ax.set_title(s,loc='left',fontweight='bold')
def ygrid(ax):ax.grid(axis='y',color='#dddddd',lw=.6);ax.set_axisbelow(True)
def xgrid(ax):ax.grid(axis='x',color='#dddddd',lw=.6);ax.set_axisbelow(True)
def percent(ax):ax.yaxis.set_major_formatter(PercentFormatter(1))
def bars(ax,x,y,**kw):return ax.bar(x,y,**kw)
def err(ax,x,y,lo,hi,**kw):
    x=np.asarray(x); y=np.asarray(y); lo=np.asarray(lo); hi=np.asarray(hi)
    # Draw literal interval endpoints; percentile intervals need not contain the point estimate.
    ax.vlines(x,lo,hi,color=kw.get('color',BLUE),lw=1.2); ax.scatter(x,y,color=kw.get('color',BLUE),s=24,zorder=3,label=kw.get('label'))
def select(d,**filters):
    for k,v in filters.items():d=d[d[k]==v]
    return d.copy()
def ordered(d,key,values):
    if d[key].duplicated().any(): raise ValueError(f'duplicate {key}: {d}')
    z=d.set_index(key).reindex(values)
    if z.isna().all(axis=1).any(): raise ValueError(f'missing {key}: {values}')
    return z

def main01():
    roc=load('estimator_roc'); c=load('cvae_online'); fig,ax=plt.subplots(1,2,figsize=(7,2.8),constrained_layout=True)
    for col,color,mark in zip(['ELBO','Reconstruction','kNN'],[BLUE,GREEN,GRAY],['o','s','^']):ax[0].plot(roc.noise_sd,roc[col],marker=mark,color=color,label=col)
    ax[0].axhline(.5,color=GRAY,ls=':',lw=.9);ax[0].set(xlabel='Gaussian perturbation SD',ylabel='ROC-AUC',ylim=(.48,.9));ax[0].legend(frameon=False);panel(ax[0],'A  Familiarity discrimination');ygrid(ax[0])
    ax[1].bar(range(3),c.auc,color=[ORANGE,GRAY,BLUE],width=.62);ax[1].set_xticks(range(3),['CVAE\nadaptive','CVAE\nshuffled','Reference-\ncalibrated fixed']);ax[1].set(ylabel='10k normalized return-AUC',ylim=(0,70));panel(ax[1],'B  Online learning');ygrid(ax[1]);
    for i,v in enumerate(c.auc):ax[1].text(i,v+1,f'{v:.2f}',ha='center',fontsize=8)
    save(fig,'main01_familiarity_online')

def main02():
    d=load('hopper_overall'); order=[('fixed','no_kl'),('support_matched','fixed'),('advantage_matched','fixed'),('support_matched','support_shuffled_matched'),('advantage_matched','advantage_shuffled_matched'),('advantage_matched','support_matched')]; names=['Fixed − No KL','Support − Fixed','Advantage − Fixed','Support − Shuffled','Advantage − Shuffled','Advantage − Support']
    fig,ax=axes(6.5,3.3); y=np.arange(len(order));
    for split,dy,c in [('validation',-.12,GRAY),('test',.12,BLUE)]:
        z=pd.concat([select(d,split=split,method=m,reference=r) for m,r in order],ignore_index=True);assert len(z)==6
        ax.hlines(y+dy,z.ci_low,z.ci_high,color=c,lw=1.5);ax.scatter(z.mean_gain,y+dy,color=c,s=22,label=split.title(),zorder=3)
    ax.axvline(0,color='black',ls='--',lw=.8);ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlabel('Paired normalized score gain (points)');ax.legend(frameon=False,loc='lower right');xgrid(ax);save(fig,'main02_strength_matched_forest')

def main03():
    d=load('critic_subgroup'); s=load('critic_stage');fig,ax=plt.subplots(1,2,figsize=(7,3),constrained_layout=True)
    x=np.arange(3);err(ax[0],x,d.utility,d.low,d.high,color=BLUE);ax[0].axhline(0,color=GRAY,ls='--',lw=.8);ax[0].set_xticks(x,['8 draws','40 draws','New episode\nseeds']);ax[0].set_ylabel('Discounted teacher-action utility');panel(ax[0],'A  Positive rollout utility');ygrid(ax[0]);
    ax[1].plot(s.stage,s.rank_corr,marker='o',color=ORANGE,label='250-step deterministic');ax[1].scatter([1000],[d.loc[1,'rank_corr']],marker='s',color=BLUE,label='40-draw subgroup');ax[1].vlines(1000,d.loc[1,'rank_low'],d.loc[1,'rank_high'],color=BLUE);ax[1].axhline(0,color=GRAY,ls='--',lw=.8);ax[1].set(xticks=[100,500,1000],xlabel='Training checkpoint',ylabel='Critic–rollout Spearman correlation',ylim=(-1,1));panel(ax[1],'B  Ranking disagreement');ax[1].legend(frameon=False,loc='upper right');ygrid(ax[1]);save(fig,'main03_critic_rollout_mismatch')

def main04():
    d=load('opportunity');f=load('information');fig,ax=plt.subplots(1,2,figsize=(7,2.9),constrained_layout=True);x=np.arange(3)
    ax[0].bar(x-.17,d.optimal,.34,label='LP optimum',color=BLUE);ax[0].bar(x+.17,d.advantage,.34,label='Exact advantage',color=GREEN);ax[0].set_xticks(x,['Stationary\nlow','Stationary\nhigh','Observable\nswitching']);ax[0].set_ylabel('Saving vs uniform (%)');ax[0].legend(frameon=False);panel(ax[0],'A  Feasible opportunity');ygrid(ax[0])
    ax[1].bar(range(4),f.saving,color=[BLUE,LIGHT,LIGHT,GRAY]);ax[1].set_xticks(range(4),['Perfect','Level 2','Level 3','Level 4']);ax[1].set(xlabel='Ordered observation-error level',ylabel='Saving vs uniform (%)');panel(ax[1],'B  Information quality');ygrid(ax[1]);save(fig,'main04_opportunity_information')

def main05():
    d=load('certification_loss'); r=select(load('utility_robustness'),family='empirical',n_validation=2048);r=ordered(r,'mode',modes);fig,ax=plt.subplots(1,2,figsize=(7,2.9),constrained_layout=True);x=np.arange(3);bot=np.zeros(3)
    d=ordered(d,'n_validation',N)
    for col,lab,c in [('feasibility_loss','True feasibility',GRAY),('budget_loss','Budget certification',ORANGE),('outcome_loss','Outcome certification',GREEN),('selection_loss','Selection',PURPLE)]:
        ax[0].bar(x,d[col],bottom=bot,label=lab,color=c,width=.62);bot+=d[col].to_numpy()
    ax[0].set_xticks(x,['128','512','2,048']);ax[0].set(xlabel='Validation trajectories',ylabel='Loss (percentage points)');panel(ax[0],'A  Certification bottleneck');ax[0].legend(frameon=False,fontsize=7);ygrid(ax[0])
    x=np.arange(4);ax[1].bar(x-.17,r.oracle_saving,.34,color=BLUE,label='Feasible candidate oracle');ax[1].bar(x+.17,r.joint_saving,.34,color=GREEN,label='Joint certified');ax[1].set_xticks(x,['Correct','Noise\n0.5','Noise\n1.0','Shuffled']);ax[1].set_ylabel('Saving vs uniform (%)');ax[1].legend(frameon=False,fontsize=7);panel(ax[1],'B  Candidate quality vs certification');ygrid(ax[1]);save(fig,'main05_certification_bottleneck')

def main06():
    d=select(load('slack_performance'),family='empirical',mode='correct'); b=select(load('slack_bootstrap'),family='empirical',mode='correct',comparison='gain_vs_matched_discrete'); b=ordered(b,'n_validation',N);fig,ax=plt.subplots(1,3,figsize=(8.6,2.8),constrained_layout=True);x=np.arange(3)
    for m,lab,c,marker in [('original_joint','Original joint',GRAY,'o'),('matched_discrete','Matched discrete',BLUE,'s'),('slack_mixture','Slack mixture',GREEN,'^')]:
        z=ordered(select(d,method=m),'n_validation',N);ax[0].plot(x,z.true_saving,color=c,marker=marker,label=lab);ax[1].plot(x,z.fallback_rate,color=c,marker=marker,label=lab)
    z=ordered(select(d,method='slack_mixture'),'n_validation',N);ax[0].plot(x,z.mixture_oracle,color=GRAY,ls=':',label='Mixture oracle')
    ax[0].set_ylabel('Exact saving (%)');panel(ax[0],'A  Decision performance');ax[0].legend(frameon=False,fontsize=7)
    ax[1].set_ylabel('Uniform fallback rate');ax[1].set_ylim(0,1);percent(ax[1]);panel(ax[1],'B  Fallback')
    err(ax[2],x,b.mean_gain,b.ci_low,b.ci_high,color=GREEN);ax[2].axhline(0,color=GRAY,ls='--',lw=.8);ax[2].set_ylabel('Gain vs matched discrete (pp)');panel(ax[2],'C  Paired improvement')
    for q in ax:q.set_xticks(x,['128','512','2,048']);q.set_xlabel('Validation trajectories');ygrid(q)
    save(fig,'main06_slack_aware_certification')

def app01():
    d=load('hopper_test_cells');d=d[d.split=='test'];pairs=[('fixed','no_kl','Fixed − No KL'),('support_matched','fixed','Support − Fixed'),('advantage_matched','fixed','Advantage − Fixed'),('support_matched','support_shuffled_matched','Support − Shuffled'),('advantage_matched','advantage_shuffled_matched','Advantage − Shuffled'),('advantage_matched','support_matched','Advantage − Support')];fig,ax=plt.subplots(2,3,figsize=(8,4.4),constrained_layout=True);vmax=max(abs(d.mean_gain));norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax)
    for q,(m,r,l) in zip(ax.ravel(),pairs):
        z=select(d,method=m,reference=r).pivot(index='stage',columns='horizon',values='mean_gain').reindex(index=[100,500,1000],columns=[1,5,20,50]);assert np.isfinite(z).all().all();im=q.imshow(z,cmap='RdBu',norm=norm,aspect='auto');q.set_xticks(range(4),z.columns);q.set_yticks(range(3),z.index);q.set_title(l,fontsize=9);q.set_xlabel('Actor updates');q.set_ylabel('Checkpoint');
        for i in range(3):
            for j in range(4):q.text(j,i,f'{z.iloc[i,j]:+.1f}',ha='center',va='center',fontsize=8,color='white' if abs(z.iloc[i,j])>vmax*.58 else 'black')
    fig.colorbar(im,ax=ax.ravel().tolist(),shrink=.8,label='Test gain (points)');save(fig,'app01_hopper_checkpoint_horizon')

def app02():
    d=load('temporal');fig,ax=plt.subplots(1,2,figsize=(7,3),constrained_layout=True);x=np.arange(len(d));ax[0].bar(x,d.auc,color=[GRAY,BLUE,BLUE,BLUE,BLUE,GREEN]);ax[0].set_xticks(x,d.method,rotation=32,ha='right');ax[0].set_ylabel('10k return-AUC');panel(ax[0],'A  Temporal guidance');ygrid(ax[0]);z=d[d.nominal_budget==100];ax[1].bar(range(len(z)),z.penalty,color=ORANGE);ax[1].set_xticks(range(len(z)),z.method,rotation=25,ha='right');ax[1].set_ylabel('Cumulative realized penalty');panel(ax[1],'B  Equal nominal budget (100)');ygrid(ax[1]);save(fig,'app02_temporal_schedule')

def app03():
    d=load('warmup');fig,ax=axes(4.7,2.6);ax.bar(d.seed_label,d.interaction,color=[GREEN,ORANGE],width=.55);ax.axhline(0,color='black',lw=.8);ax.set_ylabel('Warm-up × KL interaction (AUC points)');ygrid(ax);save(fig,'app03_warmup_interaction')

def app04():
    h=load('history');l=load('lead_time');fig,ax=plt.subplots(1,2,figsize=(7,2.8),constrained_layout=True);ax[0].bar(['0.90','0.98'],h.gain_pp,color=BLUE,width=.5);ax[0].set(xlabel='Regime persistence',ylabel='Additional history saving (pp)');panel(ax[0],'A  History, 10 selected SKUs');ygrid(ax[0]);x=np.arange(3);ax[1].bar(x-.17,l.advantage,.34,label='Exact advantage',color=GREEN);ax[1].bar(x+.17,l.optimal,.34,label='LP optimum',color=BLUE);ax[1].set_xticks(x,['Immediate','Delay,\noriginal','Delay,\nadjusted']);ax[1].set_ylabel('Saving vs uniform (%)');ax[1].legend(frameon=False);panel(ax[1],'B  Replenishment delay');ygrid(ax[1]);save(fig,'app04_inventory_robustness')

def app05():
    d=load('budget_calibration');s=load('paired_sampling');fig,ax=plt.subplots(1,2,figsize=(7,2.8),constrained_layout=True);x=np.arange(3);ax[0].plot(x,d.nominal_mae,marker='o',color=GRAY,label='Nominal');ax[0].plot(x,d.empirical_mae,marker='s',color=BLUE,label='Empirical');ax[0].set_xticks(x,d.n);ax[0].set(xlabel='Calibration trajectories',ylabel='True budget MAE (%)');ax[0].legend(frameon=False);panel(ax[0],'A  Non-oracle budget calibration');ygrid(ax[0]);x=np.arange(2);ax[1].bar(x-.17,s.paired_recovery,.34,label='Paired CRN',color=BLUE);ax[1].bar(x+.17,s.independent_recovery,.34,label='Independent',color=GRAY);ax[1].set_xticks(x,s.n);ax[1].set(xlabel='Validation trajectories',ylabel='Oracle saving recovered (%)',ylim=(0,110));ax[1].legend(frameon=False);panel(ax[1],'B  Outcome-validation efficiency');ygrid(ax[1]);save(fig,'app05_calibration_sample_efficiency')

def app06():
    d=load('slack_bootstrap');fig,ax=plt.subplots(1,2,figsize=(7.2,4.4),constrained_layout=True,sharey=True);labs=[]
    for j,fam in enumerate(['empirical','nominal']):
        q=ax[j];z=select(d,family=fam,comparison='gain_vs_matched_discrete'); y=0
        for mode,lab,c in zip(modes,labels,colors):
            t=ordered(select(z,mode=mode),'n_validation',N)
            for n,r in t.iterrows():
                q.hlines(y,r.ci_low,r.ci_high,color=c,lw=1.5);q.scatter(r.mean_gain,y,color=c,s=19); 
                if j==0:labs.append(f'{lab} · {n:,}')
                y+=1
        q.axvline(0,color='black',lw=.8,ls='--');q.set_xlabel('Gain vs matched discrete (pp)');q.set_title(fam.title()+' calibration');q.set_yticks(range(12));xgrid(q)
    ax[0].set_yticklabels(labs);ax[0].invert_yaxis();save(fig,'app06_slack_robustness_forest')

def app07():
    d=load('slack_failures');p=load('slack_performance');assert len(d)==6, 'unexpected failure count: inspect data before interpreting';m=['original_joint','matched_discrete','slack_mixture'];fig,ax=plt.subplots(1,2,figsize=(7,2.8),constrained_layout=True);g=d.groupby('method').size().reindex(m,fill_value=0);ax[0].bar(range(3),g,color=[GRAY,BLUE,GREEN]);ax[0].set_xticks(range(3),['Original\njoint','Matched\ndiscrete','Slack\nmixture']);ax[0].set(ylim=(0,3),ylabel='True budget violation records');ax[0].set_yticks([0,1,2,3]);panel(ax[0],'A  Counts per method (2,160 records)');ygrid(ax[0]);
    z=d.drop_duplicates(['mode','true_rho','assumed_rho','assumed_error','replicate','family','n_validation']);x=np.arange(len(z));ax[1].bar(x,z.true_budget_error_pct,color=ORANGE,width=.5);ax[1].axhline(1,color='black',ls='--',label='1% tolerance');ax[1].set_xticks(x,['Noise 0.5','Noise 1.0']);ax[1].set(ylabel='True expected budget increase (%)',ylim=(0,1.25));ax[1].legend(frameon=False);panel(ax[1],'B  Two shared violation configurations');ygrid(ax[1]);save(fig,'app07_safety_failures')

def app08():
    d=load('selection_granularity');fig,ax=axes(5.4,2.7);x=np.arange(3);ax.bar(x-.17,d.stage_selection_vs_fixed,.34,color=BLUE,label='Stage selection');ax.bar(x+.17,d.batch_selection_vs_fixed,.34,color=ORANGE,label='Batch selection');ax.axhline(0,color='black',lw=.8);ax.set_xticks(x,d.stage);ax.set(xlabel='Training checkpoint',ylabel='Held-out gain vs fixed (points)');ax.legend(frameon=False);ygrid(ax);save(fig,'app08_outcome_selection_granularity')

def app09():
    d=select(load('utility_robustness'),family='empirical',n_validation=2048);d=ordered(d,'mode',modes);s=load('selectivity_stress');fig,ax=plt.subplots(1,2,figsize=(7,2.9),constrained_layout=True);x=np.arange(4);ax[0].bar(x,d.utility_loss,color=BLUE,label='Utility-induced candidate loss');ax[0].bar(x,d.certification_gap,bottom=d.utility_loss,color=ORANGE,label='Certification/selection gap');ax[0].axhline(0,color='black',lw=.8);ax[0].set_xticks(x,['Correct','Noise\n0.5','Noise\n1.0','Shuffled']);ax[0].set_ylabel('Signed loss (pp)');ax[0].legend(frameon=False,fontsize=7);panel(ax[0],'A  Utility versus certification loss');ygrid(ax[0]);ax[1].bar(s.utility,s.saving_at_beta16,color=[GREEN,ORANGE],width=.6);ax[1].axhline(0,color='black',lw=.8);ax[1].set(xlabel='Utility signal at beta = 16',ylabel='Saving vs uniform (%)');panel(ax[1],'B  Selectivity amplifies errors');ygrid(ax[1]);save(fig,'app09_utility_misspecification')

def app10():
    d=load('hopper_audit');fig,ax=axes(5.3,2.7); col='max_error'; ax.bar(d.stage.astype(str),d[col],color=BLUE,width=.5);ax.axhline(1e-4,color=ORANGE,ls='--',label='Full-run tolerance');ax.axhline(1e-5,color=GRAY,ls=':',label='Stricter smoke tolerance');ax.set_yscale('log');ax.set(ylim=(5e-6,2e-4),xlabel='Checkpoint',ylabel='Maximum relative norm error');ax.legend(frameon=False);ygrid(ax);save(fig,'app10_strength_matching_audit')

def app11_raw():
    # Optional fresh descriptive paired scenario bootstrap using saved F3-D analysis rows.
    path=a.root/D/'paired_loss_decomposition.csv'
    if not path.is_file():raise FileNotFoundError(path)
    d=pd.read_csv(path); required=['mode','family','n_validation','true_rho','assumed_rho','assumed_error','replicate','utility_candidate_loss','joint_performance_loss','certification_selection_gap']; assert set(required)<=set(d.columns)
    d=d[d['mode'].isin(modes)].copy(); scenario=['true_rho','assumed_rho','assumed_error'];keys=['mode','family','n_validation']
    rng=np.random.default_rng(476998);idx=rng.integers(0,24,size=(20000,24));rows=[]
    for key,g in d.groupby(keys):
        assert len(g)==72 and not g.duplicated(scenario+['replicate']).any()
        for col in required[-3:]:
            blocks=g.groupby(scenario)[col].mean().sort_index().to_numpy(); assert len(blocks)==24 and np.isfinite(blocks).all(); b=blocks[idx].mean(axis=1)
            rows.append(dict(zip(keys,key),metric=col,mean=blocks.mean(),ci_low=np.quantile(b,.025),ci_high=np.quantile(b,.975)))
    z=pd.DataFrame(rows);z.to_csv(out/'plot_data'/'utility_loss_bootstrap.csv',index=False);manifest['utility_loss_bootstrap']={'path':str(path),'source':'new descriptive scenario-block bootstrap from Bouchet F3-D paired loss table','sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'replicates':20000}
    fig,ax=plt.subplots(1,2,figsize=(7,2.9),constrained_layout=True);x=np.arange(4)
    for q,col,title in zip(ax,['utility_candidate_loss','joint_performance_loss'],['A  Feasible-candidate loss','B  Certified performance loss']):
        t=ordered(select(z,metric=col,family='empirical',n_validation=2048),'mode',modes);err(q,x,t['mean'],t.ci_low,t.ci_high,color=BLUE);q.axhline(0,color=GRAY,ls='--');q.set_xticks(x,['Correct','Noise\n0.5','Noise\n1.0','Shuffled']);q.set_ylabel('Correct minus mode (pp)');panel(q,title);ygrid(q)
    save(fig,'app11_utility_loss_scenario_bootstrap')

for fun in [main01,main02,main03,main04,main05,main06,app01,app02,app03,app04,app05,app06,app07,app08,app09,app10]:fun()
if not a.snapshot:app11_raw()
for name in ['hopper_audit','hopper_agreement','utility_signal','slack_signal']:load(name)
(out/'input_manifest.json').write_text(json.dumps({'mode':'snapshot' if a.snapshot else 'cluster CSV plus logged aggregates','inputs':manifest},indent=2))
print('COMPLETE:',out.resolve())
