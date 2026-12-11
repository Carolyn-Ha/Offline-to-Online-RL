"""E3.3: Conditional VAE support-estimator robustness audit (CORL/Hopper).
Run from CORL root. Does not modify prior experiments. Python 3.9 / torch 1.11.
Synthetic action perturbations are a discrimination stress test, not ground-truth OOD labels.
"""
import argparse, json, time, hashlib, shutil, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
import pandas as pd

ROOT = Path('results/e3_3_cvae')
PILOT = Path('results/e2_6_study/pilot_s0_evalfix')
STAGES = (100, 500, 1000)
SIGMA = 0.2  # fixed observation likelihood scale in raw action units
K = 10

class CVAE(nn.Module):
    def __init__(self, sdim, adim, latent=8):
        super().__init__()
        self.sdim, self.adim, self.latent = sdim, adim, latent
        self.enc = nn.Sequential(nn.Linear(sdim+adim,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,2*latent))
        self.dec = nn.Sequential(nn.Linear(sdim+latent,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,adim),nn.Tanh())
    def terms(self,s,a,eps):
        mu,ls = self.enc(torch.cat([s,a],-1)).chunk(2,-1)
        ls = ls.clamp(-5.,2.)
        z = mu.unsqueeze(0)+ls.exp().unsqueeze(0)*eps
        rec = self.dec(torch.cat([s.unsqueeze(0).expand(z.shape[0],-1,-1),z],-1))
        mse = (rec-a.unsqueeze(0)).square().sum(-1).mean(0)
        kl = .5*(mu.square()+(2*ls).exp()-1-2*ls).sum(-1)
        # Negative conditional ELBO, including the fixed Gaussian constant.
        nll = mse/(2*SIGMA**2)+self.adim*np.log(SIGMA*np.sqrt(2*np.pi))
        return nll+kl,mse,kl

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def split_episodes(raw,seed):
    n=len(raw['observations']); done=np.asarray(raw['terminals']).reshape(-1).astype(bool)
    if 'timeouts' not in raw: raise RuntimeError('Explicit timeouts missing; inspect dataset before splitting.')
    ends=done|np.asarray(raw['timeouts']).reshape(-1).astype(bool)
    assert len(ends)==n
    ends[-1]=True
    ep=np.r_[0,np.cumsum(ends[:-1])].astype(np.int64)
    ids=np.random.default_rng(seed).permutation(np.unique(ep))
    ntr=int(.8*len(ids)); nd=int(.1*len(ids))
    if nd<1 or len(ids)-ntr-nd<1: raise RuntimeError('Too few episodes')
    groups=[ids[:ntr],ids[ntr:ntr+nd],ids[ntr+nd:]]
    return ep,groups,[np.flatnonzero(np.isin(ep,g)) for g in groups]

def sample(idx,n,rng): return rng.choice(idx,min(n,len(idx)),replace=False)

def normalized(s,mu,sd): return ((s-mu)/sd).astype(np.float32)

def cvae_scores(model,s,a,device,mc=16,seed=4201,batch=1024):
    model.eval(); out=[]
    gen=torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        for i in range(0,len(s),batch):
            st=torch.as_tensor(s[i:i+batch],device=device,dtype=torch.float32)
            at=torch.as_tensor(a[i:i+batch],device=device,dtype=torch.float32)
            eps=torch.randn((mc,len(st),model.latent),device=device,generator=gen)
            out.append(torch.stack(model.terms(st,at,eps),1).cpu().numpy())
    return np.concatenate(out)

def train(opt):
    import gym,d4rl
    from algorithms.finetune import cal_ql as core
    out=ROOT/opt.name; out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'executed_source.py')
    torch.set_num_threads(opt.threads); torch.manual_seed(opt.seed)
    rng=np.random.default_rng(opt.seed)
    device=opt.device
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    t=time.monotonic(); env=gym.make('hopper-medium-v2'); raw=env.get_dataset()
    s=np.asarray(raw['observations'],dtype=np.float32); a=np.asarray(raw['actions'],dtype=np.float32)
    if not np.isfinite(s).all() or not np.isfinite(a).all(): raise RuntimeError('Nonfinite dataset')
    if abs(a).max()>1.0001: raise RuntimeError('Expected Hopper action bounds [-1,1]')
    ep,groups,idx=split_episodes(raw,opt.seed)
    print('[SPLIT]',[(len(g),len(i)) for g,i in zip(groups,idx)],flush=True)
    # VAE state scaling and joint kNN scaling fit ONLY on the train partition.
    mu=s[idx[0]].mean(0); sd=s[idx[0]].std(0)+1e-3
    # The pretrained Cal-QL policy expects its original full qlearning-data normalization.
    # Used ONLY to invert saved policy states; not used to fit the support estimators.
    qdata=d4rl.qlearning_dataset(env); core_mu,core_sd=core.compute_mean_std(qdata['observations'],eps=1e-3)
    del qdata
    core_mu=np.asarray(core_mu,dtype=np.float32).reshape(-1); core_sd=np.asarray(core_sd,dtype=np.float32).reshape(-1)
    ti=sample(idx[0],opt.train_n,rng); di=sample(idx[1],opt.dev_n,rng); ei=sample(idx[2],opt.test_n,rng)
    ri=sample(idx[0],opt.knn_n,rng)
    np.savez_compressed(out/'splits.npz',episode_id=ep,train_episodes=groups[0],dev_episodes=groups[1],test_episodes=groups[2],train_indices=ti,dev_indices=di,test_indices=ei,knn_indices=ri)
    sx=normalized(s[ti],mu,sd); ax=a[ti]; ds=normalized(s[di],mu,sd); da=a[di]
    feat=np.column_stack([s[ri],a[ri]]); km=feat.mean(0); ks=feat.std(0)+1e-3; kx=normalized(feat,km,ks)
    knn=NearestNeighbors(n_neighbors=K,n_jobs=1).fit(kx)
    model=CVAE(s.shape[1],a.shape[1],opt.latent).to(device)
    optim=torch.optim.Adam(model.parameters(),lr=1e-3)
    records=[]; best=float('inf'); stale=0
    for epoch in range(1,opt.epochs+1):
        model.train(); total=0.; seen=0
        perm=rng.permutation(len(ti))
        for i in range(0,len(ti),opt.batch):
            j=perm[i:i+opt.batch]; st=torch.as_tensor(sx[j],device=device); at=torch.as_tensor(ax[j],device=device)
            eps=torch.randn((1,len(j),opt.latent),device=device)
            loss=model.terms(st,at,eps)[0].mean()
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            optim.zero_grad(set_to_none=True); loss.backward(); optim.step()
            total+=float(loss.detach())*len(j); seen+=len(j)
        v=cvae_scores(model,ds,da,device,mc=8).mean(0)
        row=dict(epoch=epoch,train_elbo=total/seen,dev_elbo=float(v[0]),dev_reconstruction=float(v[1]),dev_kl=float(v[2]))
        records.append(row); print('[EPOCH]',row,flush=True)
        if v[0]<best:
            best=float(v[0]); stale=0
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},out/'model.pt')
        else: stale+=1
        if stale>=5: break
    pd.DataFrame(records).to_csv(out/'training.csv',index=False)
    model.load_state_dict(torch.load(out/'model.pt',map_location=device)); model.eval()
    np.savez_compressed(out/'normalization.npz',state_mu=mu,state_sd=sd,core_mu=core_mu,core_sd=core_sd,knn_mu=km,knn_sd=ks,knn_x=kx)
    def score(states,actions):
        u=cvae_scores(model,normalized(states,mu,sd),actions,device)
        d=knn.kneighbors(normalized(np.column_stack([states,actions]),km,ks))[0].mean(1)
        return np.column_stack([u[:,:2],d])
    names=['negative_elbo','reconstruction','knn_distance']
    # Test uses only held-out episodes, matched states, matched MC latent draws.
    # Reuse the same perturbation direction for all magnitudes, report clipping.
    true=score(s[ei],a[ei]); noise=rng.standard_normal(a[ei].shape).astype(np.float32)
    res=[]; point=[]
    for mag in (0.,.05,.1,.2,.5):
        unc=a[ei]+mag*noise; pert=np.clip(unc,-1,1).astype(np.float32)
        pred=true if mag==0 else score(s[ei],pert)
        dis=np.linalg.norm(pert-a[ei],axis=1); clip=(abs(unc)>1).any(1)
        for j,name in enumerate(names):
            delta=pred[:,j]-true[:,j]
            auc=roc_auc_score(np.r_[np.zeros(len(true)),np.ones(len(true))],np.r_[true[:,j],pred[:,j]])
            res.append(dict(estimator=name,sigma=mag,roc_auc=auc,mean_score=float(pred[:,j].mean()),mean_paired_delta=float(delta.mean()),fraction_increased=float((delta>0).mean()),mean_action_displacement=float(dis.mean()),clip_fraction=float(clip.mean()),states=len(ei)))
        for j,k in enumerate(ei):
            point.append(dict(raw_index=int(k),episode=int(ep[k]),sigma=mag,displacement=float(dis[j]),negative_elbo=float(pred[j,0]),reconstruction=float(pred[j,1]),knn_distance=float(pred[j,2])))
    result=pd.DataFrame(res); result.to_csv(out/'perturbation_summary.csv',index=False); pd.DataFrame(point).to_csv(out/'perturbation_points.csv',index=False)
    dev=score(s[di],a[di]); calib=pd.DataFrame([dict(estimator=name,median=np.median(dev[:,j]),iqr=np.quantile(dev[:,j],.75)-np.quantile(dev[:,j],.25),q05=np.quantile(dev[:,j],.05),q95=np.quantile(dev[:,j],.95)) for j,name in enumerate(names)])
    calib.to_csv(out/'dev_calibration.csv',index=False)
    manifest=dict(vars(opt),state_dim=int(s.shape[1]),action_dim=int(a.shape[1]),likelihood_sigma=SIGMA,torch_version=torch.__version__,seconds=time.monotonic()-t,episode_counts=[len(g) for g in groups],transition_counts=[len(i) for i in idx],source_sha256=sha(Path(__file__)))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); (out/'TRAIN_DONE.json').write_text('{}')
    print(result.round(5).to_string(index=False)); print('[TRAIN DONE]',out,flush=True); env.close()

def rank(x,y):
    x=np.asarray(x); y=np.asarray(y); ok=np.isfinite(x)&np.isfinite(y)
    return float(spearmanr(x[ok],y[ok])[0]) if ok.sum()>2 and np.std(x[ok])>0 and np.std(y[ok])>0 else np.nan

def audit(opt):
    import __main__
    from algorithms.finetune import cal_ql as core
    __main__.Scalar=core.Scalar
    torch.set_num_threads(opt.threads); device=opt.device
    fit=ROOT/opt.fit; out=ROOT/opt.name
    if not (fit/'TRAIN_DONE.json').exists(): raise RuntimeError('Fit not complete')
    out.mkdir(parents=True,exist_ok=False)
    m=json.loads((fit/'manifest.json').read_text()); norm=np.load(fit/'normalization.npz'); c=CVAE(m['state_dim'],m['action_dim'],m['latent']).to(device)
    c.load_state_dict(torch.load(fit/'model.pt',map_location=device)); c.eval()
    knn=NearestNeighbors(n_neighbors=K,n_jobs=1).fit(norm['knn_x']); oldref=np.load(PILOT/'knn_reference.npz'); oldknn=NearestNeighbors(n_neighbors=int(oldref['k']),n_jobs=1).fit(oldref['x'])
    cor=[]; points=[]; batchpoints=[]
    def scores(h,ta):
        # Stored checkpoint states use Cal-QL's normalization. Undo once, then apply VAE's training-only scaling.
        raw=h*norm['core_sd']+norm['core_mu']; x=normalized(raw,norm['state_mu'],norm['state_sd'])
        cs=cvae_scores(c,x,ta,device); kd=knn.kneighbors(normalized(np.column_stack([raw,ta]),norm['knn_mu'],norm['knn_sd']))[0].mean(1)
        old=oldknn.kneighbors((np.column_stack([h,ta])-oldref['mu'])/oldref['sd'])[0].mean(1)
        return dict(vae_elbo=-cs[:,0],vae_reconstruction=-cs[:,1],knn_train_split=-kd,knn_original=-old)
    for stage in STAGES:
        p=torch.load(PILOT/f'checkpoint_{stage:04d}.pt',map_location='cpu')
        t=core.TanhGaussianPolicy(m['state_dim'],m['action_dim'],1.0).to(device); t.load_state_dict(p['teacher']); t.eval()
        def act(h):
            with torch.no_grad(): return t(torch.as_tensor(h,device=device),deterministic=True)[0].cpu().numpy()
        arr=np.unique(np.load(PILOT/f'holdout_{stage:04d}.npy'),axis=0)
        seen={row.tobytes() for row in p['states'].numpy().reshape(-1,m['state_dim'])}
        h=np.asarray([row for row in arr if row.tobytes() not in seen],dtype=np.float32)
        sc=scores(h,act(h)); batchsc=[]
        for bi,b in enumerate(p['states']):
            hbatch=b[-128:].numpy(); z=scores(hbatch,act(hbatch)); batchsc.append(dict(batch=bi,**{k:float(v.mean()) for k,v in z.items()}))
        bsc=pd.DataFrame(batchsc)
        for lam,slug in [(0.01,'0p01'),(.1,'0p1')]:
            auditdir=PILOT.parent/f'audit_s0_lambda_{slug}_evalfix'
            st=pd.read_csv(auditdir/'state_signals.csv'); st=st[st.stage==stage].groupby('state_id').mean(numeric_only=True).reset_index()
            if len(st)!=len(h) or not np.array_equal(st.state_id.to_numpy(),np.arange(len(h))): raise RuntimeError('Holdout state order/size mismatch')
            # Reproduce original kNN score to verify exact row alignment with previous audit.
            err=np.max(np.abs(st.familiarity.to_numpy()-sc['knn_original']))
            if err>2e-4: raise RuntimeError(f'Original kNN alignment error {err}')
            print('[ALIGNMENT]',stage,lam,'max_error',err,flush=True)
            for k,v in sc.items(): st[k]=v
            st['stage']=stage; st['lambda']=lam; points.append(st)
            for k in sc:
                for target in ('advantage','q_gain','surrogate_gain','kl_change'):
                    cor.append(dict(stage=stage,lam=lam,unit='heldout_state',signal=k,target=target,rho=rank(st[k],st[target]),n=len(st)))
            b=pd.read_csv(auditdir/'paired_batches.csv'); b=b[(b.stage==stage)&(b.method=='fixed')].merge(bsc,on='batch',validate='one_to_one')
            if len(b)!=len(bsc) or np.max(np.abs(b.knn_original+b.mean_support))>2e-4: raise RuntimeError('Batch score alignment mismatch')
            b['lambda']=lam; batchpoints.append(b)
            for k in sc:
                for target in ('q_gain','surrogate_gain','kl_change'):
                    cor.append(dict(stage=stage,lam=lam,unit='paired_batch',signal=k,target=target,rho=rank(b[k],b[target]),n=len(b)))
        print('[AUDIT STAGE DONE]',stage,flush=True)
    df=pd.DataFrame(cor); df.to_csv(out/'signal_correlations.csv',index=False); pd.concat(points).to_csv(out/'state_scores.csv',index=False); pd.concat(batchpoints).to_csv(out/'batch_scores.csv',index=False)
    print(df[(df.unit=='heldout_state')&(df.target.isin(['advantage','q_gain']))].round(5).to_string(index=False)); (out/'DONE.json').write_text(json.dumps(dict(fit=opt.fit,pilot=str(PILOT),source_sha256=sha(Path(__file__)))))
    print('[AUDIT DONE]',out,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('train'); a.add_argument('--name',required=True); a.add_argument('--device',choices=['cpu','cuda'],default='cpu'); a.add_argument('--threads',type=int,default=1); a.add_argument('--seed',type=int,default=42); a.add_argument('--epochs',type=int,default=20); a.add_argument('--train-n',type=int,default=200000); a.add_argument('--dev-n',type=int,default=10000); a.add_argument('--test-n',type=int,default=5000); a.add_argument('--knn-n',type=int,default=12000); a.add_argument('--latent',type=int,default=8); a.add_argument('--batch',type=int,default=512)
    a=sub.add_parser('audit'); a.add_argument('--name',required=True); a.add_argument('--fit',required=True); a.add_argument('--device',choices=['cpu','cuda'],default='cpu'); a.add_argument('--threads',type=int,default=1)
    opt=p.parse_args(); train(opt) if opt.cmd=='train' else audit(opt)
if __name__=='__main__': main()
