"""E2.8 value-aware exploratory follow-up. Run from ~/CORL in corl-legacy.
Does not modify original scripts. See --help. Requires the Dec 4 B2 pilot.
"""
import argparse, copy, csv, hashlib, json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch

BASE = Path('experiments/e2_5_b_online_pilot.py')
ROOT = Path('results/p34_temporal/online')
STAGES = (100, 500, 1000)
EPS = 1e-10


def rng_get():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def rng_restore(x):
    random.setstate(x[0]); np.random.set_state(x[1]); torch.set_rng_state(x[2])
    if x[3] is not None: torch.cuda.set_rng_state_all(x[3])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_identity():
    files = {
        "wrapper": Path(__file__),
        "base": BASE,
        "core": Path("algorithms/finetune/cal_ql.py"),
        "scorer": Path("experiments/p1_cvae/scoring.py"),
        "cvae_source": Path("experiments/e33_cvae.py"),
        "teacher": Path(
            "results/calql_100k/checkpoints/"
            "Cal-QL-hopper-medium-v2-7290fbd7/"
            "checkpoint_59999.pt"
        ),
        "cvae_model": Path(
            "results/e3_3_cvae/cvae_main/model.pt"
        ),
        "normalization": Path(
            "results/e3_3_cvae/cvae_main/normalization.npz"
        ),
        "calibration": Path(
            "results/e3_3_cvae/cvae_main/dev_calibration.csv"
        )
    }
    return {
        "hashes": {k: sha(v) for k,v in files.items()},
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0)
               if torch.cuda.is_available() else None,
        "latent_mc": 16,
        "score": "negative_elbo",
        "teacher_action": "deterministic",
        "minimum_unique_states": 16
    }


def append_csv(path, row):
    exists = path.exists()
    with path.open('a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists: w.writeheader()
        w.writerow(row)


def gradients(loss, params):
    gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1)
                      for p, g in zip(params, gs)])


def cosine(a,b):
    den = a.norm()*b.norm()
    return float((a@b/den).item()) if den.item()>1e-12 else float('nan')


def install(ns, opt, run):
    core = ns['core']; args=ns['args']; config=ns['config']
    assert config.batch_size==256 and config.mixing_ratio==.5 and config.offline_iterations==0
    config.eval_seed = opt.eval_seed
    config.name = 'P34-'+run.name

    (run/'p34_schedule.json').write_text(
        json.dumps({
            'start_exclusive': opt.window_start,
            'end_inclusive': opt.window_end,
            'lambda_active': opt.lam,
            'total_steps': opt.steps,
            'nominal_budget': (
                (opt.window_end-opt.window_start)
                * opt.lam
            ),
        }, indent=2)
    )
    config.checkpoints_path = None

    from experiments.p1_cvae.scoring import FrozenCVAEScorer

    identity = run_identity()

    teacher_path = Path(
        "results/calql_100k/checkpoints/"
        "Cal-QL-hopper-medium-v2-7290fbd7/"
        "checkpoint_59999.pt"
    )

    assert Path(config.load_model).resolve() == teacher_path.resolve()

    (run/"p1_metadata.json").write_text(
        json.dumps(identity,indent=2)
    )

    scorer = None

    if opt.arm in ("cvae","cvae_shuffled"):
        scorer = FrozenCVAEScorer(
            device=config.device,
            seed=4201+opt.seed,
            mc=16
        )

    with np.load(
        "results/e3_3_cvae/cvae_main/normalization.npz"
    ) as norm:
        expected_mu = norm["core_mu"].reshape(-1).copy()
        expected_sd = norm["core_sd"].reshape(-1).copy()

    original_mean_std = core.compute_mean_std

    def verified_mean_std(*args, **kwargs):
        mu,sd = original_mean_std(*args,**kwargs)

        actual_mu = np.asarray(mu).reshape(-1)
        actual_sd = np.asarray(sd).reshape(-1)

        if actual_mu.size == expected_mu.size:
            mu_error = float(
                np.max(np.abs(actual_mu-expected_mu))
            )
            sd_error = float(
                np.max(np.abs(actual_sd-expected_sd))
            )

            assert np.allclose(
                actual_mu,expected_mu,
                atol=1e-6,rtol=1e-6
            ), ("State mean mismatch",mu_error)

            assert np.allclose(
                actual_sd,expected_sd,
                atol=1e-6,rtol=1e-6
            ), ("State std mismatch",sd_error)

            (run/"normalization_check.json").write_text(
                json.dumps({
                    "mean_max_error":mu_error,
                    "std_max_error":sd_error
                },indent=2)
            )

            print("[P1 NORMALIZATION PASS]",
                  mu_error,sd_error,flush=True)

        return mu,sd

    core.compute_mean_std = verified_mean_std
    snapshots = opt.command=='pilot'
    stage_set = set(STAGES) if snapshots else set()
    buffers=[]; current={'step':0, 'alpha':None}
    sample = core.ReplayBuffer.sample
    def capture_sample(buf, *a, **kw):
        if not any(buf is b for b in buffers): buffers.append(buf)
        return sample(buf,*a,**kw)
    core.ReplayBuffer.sample=capture_sample

    # Preserve all process RNG streams around evaluation (including step zero).
    eval_original=ns['original_eval']
    def isolated_eval(env, actor, device, n_episodes, seed):
        states=[]; track=snapshots and current['step'] in stage_set
        old=actor.act; had='act' in actor.__dict__
        def record(state, *a, **kw):
            states.append(np.asarray(state,dtype=np.float32).copy())
            return old(state,*a,**kw)
        rng=rng_get(); was_training=actor.training
        try:
            if track: actor.act=record
            result=eval_original(env,actor,device,n_episodes,opt.eval_seed)
        finally:
            if track:
                if had: actor.act=old
                else: del actor.act
            actor.train(was_training)
            rng_restore(rng)
        if track:
            if not states: raise RuntimeError('No held-out evaluation states captured')
            data=np.stack(states)
            idx=np.random.default_rng(72000+current['step']).choice(len(data),min(opt.holdout,len(data)),replace=False)
            np.save(run/f'holdout_{current["step"]:04d}.npy',data[np.sort(idx)])
            print('[HOLDOUT]',current['step'],len(idx),flush=True)
        return result
    ns['original_eval']=isolated_eval
    # Original guided_policy_loss is retained for no-KL pilot. Fixed/gated runs
    # use precisely the same original RL loss + existing forward KL on online states.
    guided=core.CalQL._policy_loss
    base=ns['original_policy_loss']
    forward_kl=ns['forward_kl']
    qmin=ns['qmin']
    shuffle_gen=None
    def policy(self, observations, actions, new_actions, alpha, log_pi):
        nonlocal shuffle_gen
        current['alpha']=float(alpha.detach().mean().item())
        if snapshots or opt.arm=='no_kl':
            return guided(self,observations,actions,new_actions,alpha,log_pi)
        loss=base(self,observations,actions,new_actions,alpha,log_pi)
        online=self.online_states_for_guide
        k_vec=forward_kl(self.teacher,self.actor,online)
        k=k_vec.mean()
        with torch.no_grad():
            w=torch.ones_like(k_vec)
            mean_adv=float('nan'); positive_adv=float('nan')
            if opt.arm in ('advantage','advantage_shuffled'):
                at,_=self.teacher(online,deterministic=True)
                ast,_=self.actor(online,deterministic=True)
                benefit=(qmin(self,online,at)-qmin(self,online,ast)).reshape_as(k_vec)
                scale=(torch.quantile(benefit,.75)-torch.quantile(benefit,.25)).clamp_min(.1)
                raw=torch.sigmoid(benefit/scale)
                w=raw/raw.mean().clamp_min(1e-8)
                mean_adv=float(benefit.mean()); positive_adv=float((benefit>0).float().mean())
            elif opt.arm in ("cvae","cvae_shuffled"):
                at,_ = self.teacher(
                    online,deterministic=True
                )

                d,_,_ = scorer.score(online,at)

                assert d.shape == k_vec.shape

                w = scorer.weights(d,online)

                assert w.shape == k_vec.shape
                assert not w.requires_grad

                cvae_unshuffled = w.clone()

            elif opt.arm in ('support','support_shuffled'):
                # Same kNN reference and calibration as the B2 pilot and E2.6 audit.
                at,_=self.teacher(online,deterministic=True)
                ref=ns['reference']
                features=torch.cat((online,at),dim=-1).cpu().numpy().astype(np.float32)
                ds=ref['nn'].kneighbors((features-ref['mu'])/ref['sd'],return_distance=True)[0].mean(axis=1)
                d=torch.as_tensor(ds,device=online.device,dtype=online.dtype).reshape_as(k_vec)
                raw=torch.sigmoid(-(d-float(ref['d_median']))/max(float(ref['d_iqr']),EPS))
                if torch.unique(online,dim=0).shape[0]<16: raw=torch.ones_like(raw)
                w=raw/raw.mean().clamp_min(1e-8)
            if opt.arm.endswith('_shuffled'):
                if shuffle_gen is None:
                    shuffle_gen=torch.Generator(device=online.device).manual_seed(290000+opt.seed)
                w=w[torch.randperm(w.numel(),device=online.device,generator=shuffle_gen)]
        if opt.arm in ("cvae","cvae_shuffled"):

            assert torch.equal(
                w.sort().values,
                cvae_unshuffled.sort().values
            )

            raw = torch.sigmoid(
                -(d-scorer.median)/scorer.iqr
            )

            append_csv(run/"cvae_scores.csv",dict(
                step=self.pilot_step,
                unique_states=int(
                    torch.unique(online,dim=0).shape[0]
                ),
                mean_score=float(d.mean()),
                min_score=float(d.min()),
                max_score=float(d.max()),
                mean_weight=float(w.mean()),
                weight_std=float(w.std(unbiased=False)),
                weight_min=float(w.min()),
                weight_max=float(w.max()),
                saturation_low=float(
                    (raw<.01).float().mean()
                ),
                saturation_high=float(
                    (raw>.99).float().mean()
                )
            ))

        weighted_k=(w*k_vec).mean()
        params=[p for p in self.actor.parameters() if p.requires_grad]
        g=gradients(loss,params); h=gradients(k,params)
        hw=gradients(weighted_k,params) if opt.arm in ('advantage','advantage_shuffled','support','support_shuffled','cvae','cvae_shuffled') else h
        c=cosine(g,h)
        factor=.25 if opt.arm=='gate' and np.isfinite(c) and c<0 else 1.
        assert factor == 1.0
        active = (
            opt.window_start < self.pilot_step
            <= opt.window_end
        )
        lam = opt.lam if active else 0.0
        append_csv(run/'strength.csv',dict(step=self.pilot_step,cosine=c,gate=factor,
                   effective_lambda=lam,kl=float(k.detach()),penalty=lam*float(weighted_k.detach()),
                   rl_grad=float(g.norm()),kl_grad=float(h.norm()),
                   reg_grad=lam*float(hw.norm()),weighted_kl=float(weighted_k.detach()),
                   weighted_cosine=cosine(g,hw),mean_weight=float(w.mean()),
                   weight_std=float(w.std(unbiased=False)),mean_advantage=mean_adv,
                   positive_advantage_fraction=positive_adv))
        return loss if lam == 0.0 else loss+lam*weighted_k
    core.CalQL._policy_loss=policy
    train=core.CalQL.train
    def train_capture(self,batch):
        out=train(self,batch); step=int(self.pilot_step); current['step']=step
        if snapshots and step in stage_set:
            if len(buffers)!=2: raise RuntimeError('Expected offline and online replay buffers, found '+str(len(buffers)))
            # The source was audited: sample offline first, online second, then vstack.
            rng=rng_get()
            try:
                batches=[]
                for _ in range(opt.batches):
                    off=sample(buffers[0],128); on=sample(buffers[1],128)
                    batches.append(torch.vstack((off[0],on[0])).detach().cpu())
                ref=ns['reference']
                if not (run/'knn_reference.npz').exists():
                    np.savez(run/'knn_reference.npz',x=ref['nn']._fit_X,mu=ref['mu'],sd=ref['sd'],
                             median=ref['d_median'],iqr=ref['d_iqr'],k=ref['nn'].n_neighbors)
                state=self.state_dict()
                for k in ('actor','critic1','critic2','actor_optim','critic_1_optimizer','critic_2_optimizer'):
                    if k not in state: raise RuntimeError('Missing trainer checkpoint key: '+k)
                payload={'step':step,'trainer':state,'teacher':self.teacher.state_dict(),
                         'alpha':current['alpha'],'states':torch.stack(batches),
                         'actor_lr':[p['lr'] for p in self.actor_optimizer.param_groups],
                         'q_layers':config.q_n_hidden_layers,'orthogonal_init':config.orthogonal_init}
                torch.save(payload,run/f'checkpoint_{step:04d}.pt')
                print('[SNAPSHOT]',step,'batches',len(batches),'LR',payload['actor_lr'],flush=True)
            finally: rng_restore(rng)
        return out
    core.CalQL.train=train_capture


def launch(opt):
    assert opt.command == 'online'
    assert opt.arm == 'fixed'
    assert 0 <= opt.window_start <= opt.window_end <= opt.steps
    assert np.isfinite(opt.lam) and opt.lam >= 0
    if opt.command=='pilot':
        opt.arm='no_kl'; opt.steps=1000; opt.eval_freq=100; opt.lam=0.0
    else:
        if opt.arm in ('matched','advantage_matched','support_matched','cvae_matched'):
            ref_name=opt.gate_run if opt.arm=='matched' else opt.reference_run
            if not ref_name: raise RuntimeError('--reference-run is required for matched adaptive controls')
            ref_run=ROOT/ref_name
            if not (ref_run/'DONE.json').exists(): raise RuntimeError('Reference run is not complete')
            manifest=json.loads((ref_run/'manifest.json').read_text())
            expected={'matched':'gate','advantage_matched':'advantage','support_matched':'support','cvae_matched':'cvae'}[opt.arm]
            for key,val in [('arm',expected),('seed',opt.seed),('eval_seed',opt.eval_seed),('steps',opt.steps),('eval_freq',opt.eval_freq),('episodes',opt.episodes)]:
                if manifest.get(key)!=val: raise RuntimeError(f'Reference mismatch {key}: {manifest.get(key)} vs {val}')
            if manifest.get('core_sha256')!=sha(Path('algorithms/finetune/cal_ql.py')) or manifest.get('source_sha256')!=sha(BASE):
                raise RuntimeError('Reference source version mismatch')
            import pandas as pd
            if opt.arm == "cvae_matched":
                reference_meta = json.loads(
                    (ref_run/"p1_metadata.json").read_text()
                )
                assert reference_meta == run_identity(), (
                    "Reference execution metadata mismatch"
                )

            df=pd.read_csv(ref_run/'strength.csv')
            if len(df)!=opt.steps or df.step.tolist()!=list(range(1,opt.steps+1)):
                raise RuntimeError('Gate calibration is incomplete or step budget differs')
            if df.kl.sum()<=EPS: raise RuntimeError('Cannot calibrate with zero KL')
            opt.lam=float(df.penalty.sum()/df.kl.sum())
            print('Reference-trajectory penalty-matched constant lambda:',opt.lam,flush=True)
        elif opt.arm=='no_kl': opt.lam=0.0
    run=ROOT/opt.name
    run.mkdir(parents=True,exist_ok=False)
    source=BASE.read_text()
    root='results/e2_5/online_pilot'
    anchor='core.train.__wrapped__(config)'
    baseline='args.eval_episodes, args.seed,'
    for a in (root,anchor,baseline):
        if source.count(a)!=1: raise RuntimeError('Local source anchor mismatch: '+a)
    for a in ('def forward_kl(', 'def guided_policy_loss(', 'N_ONLINE = 128'):
        if a not in source: raise RuntimeError('Local source mismatch: '+a)
    source=source.replace(root,str(run)).replace(baseline,'args.eval_episodes, config.eval_seed,')
    source=source.replace(anchor,'_install_study(globals(), _study_opt, _study_run)\n'+anchor)
    (run/'manifest.json').write_text(json.dumps(dict(vars(opt),source_sha256=sha(BASE),
            core_sha256=sha(Path('algorithms/finetune/cal_ql.py')),torch=torch.__version__),indent=2))
    (run/'executed_source.py').write_text(source)
    method='no_kl' if opt.arm=='no_kl' else 'fixed'
    sys.argv=[str(BASE),'--method',method,'--seed',str(opt.seed),'--steps',str(opt.steps),
              '--lambda-kl',str(opt.lam),'--eval-freq',str(opt.eval_freq),'--eval-episodes',str(opt.episodes)]
    start=time.monotonic()
    ns={'__name__':'__main__','__file__':str(BASE),'_install_study':install,'_study_opt':opt,'_study_run':run}
    exec(compile(source,str(BASE),'exec'),ns)
    if opt.command=='pilot':
        for s in STAGES:
            for f in (run/f'checkpoint_{s:04d}.pt',run/f'holdout_{s:04d}.npy'):
                if not f.exists(): raise RuntimeError('Missing '+str(f))
    if not (run/"normalization_check.json").is_file():
        raise RuntimeError(
            "Runtime normalization was not verified"
        )

    (run/'DONE.json').write_text(json.dumps({'seconds':time.monotonic()-start,'lambda':opt.lam},indent=2))
    print('[STUDY DONE]',run,flush=True)


def gaussian(actor,s):
    mu,ls=torch.split(actor.base_network(s),actor.action_dim,dim=-1)
    ls=actor.log_std_multiplier()*ls+actor.log_std_offset()
    return mu,ls.clamp(actor.tanh_gaussian.log_std_min,actor.tanh_gaussian.log_std_max)


def kl(teacher,actor,s):
    with torch.no_grad(): mt,lt=gaussian(teacher,s)
    ms,ls=gaussian(actor,s)
    return (ls-lt+(torch.exp(2*lt)+(mt-ms).square())/(2*torch.exp(2*ls))-.5).sum(-1)


def audit(opt):
    import __main__, pandas as pd
    from sklearn.neighbors import NearestNeighbors
    from scipy.stats import spearmanr
    from algorithms.finetune import cal_ql as core
    __main__.Scalar=core.Scalar
    device='cuda' if torch.cuda.is_available() else 'cpu'
    run=ROOT/opt.pilot_run; out=ROOT/opt.name
    if not (run/'DONE.json').exists(): raise RuntimeError('Pilot not marked complete')
    out.mkdir(parents=True,exist_ok=False)
    ref=np.load(run/'knn_reference.npz'); nn=NearestNeighbors(n_neighbors=int(ref['k']),n_jobs=1).fit(ref['x'])
    def distance(s,a):
        f=torch.cat((s,a),-1).detach().cpu().numpy()
        return torch.as_tensor(nn.kneighbors((f-ref['mu'])/ref['sd'])[0].mean(1),device=device,dtype=s.dtype)
    records=[]; state_rows=[]
    for stage in STAGES:
        p=torch.load(run/f'checkpoint_{stage:04d}.pt',map_location='cpu'); st=p['trainer']
        # Build the same model architectures used by the pilot.
        def actor_new(state):
            a=core.TanhGaussianPolicy(11,3,1.0,orthogonal_init=p['orthogonal_init']).to(device)
            a.load_state_dict(state); a.eval(); return a
        def critic_new(key):
            q=core.FullyConnectedQFunction(11,3,p['orthogonal_init'],p['q_layers']).to(device)
            q.load_state_dict(st[key]); q.eval(); q.requires_grad_(False); return q
        teacher=actor_new(p['teacher']); teacher.requires_grad_(False)
        q1,q2=critic_new('critic1'),critic_new('critic2'); init=actor_new(st['actor'])
        alpha=float(p['alpha'])
        def q(s,a): return torch.minimum(q1(s,a),q2(s,a)).reshape(-1)
        h=torch.as_tensor(np.load(run/f'holdout_{stage:04d}.npy'),device=device,dtype=torch.float32)
        # Remove exact duplicate states and exact overlap with all saved training batches.
        train_set={row.tobytes() for row in p['states'].numpy().reshape(-1,11)}
        arr=np.unique(h.cpu().numpy(),axis=0)
        arr=np.asarray([row for row in arr if row.tobytes() not in train_set],dtype=np.float32)
        if len(arr)<32: raise RuntimeError('Insufficient distinct held-out evaluation states')
        h=torch.as_tensor(arr,device=device)
        with torch.no_grad():
            at,_=teacher(h,deterministic=True); ai,_=init(h,deterministic=True)
            dist=distance(h,at); adv=q(h,at)-q(h,ai)
            disagree=((q1(h,at)-q1(h,ai))-(q2(h,at)-q2(h,ai))).abs().reshape(-1)
            delta_action=(at-ai).norm(dim=-1); kl0=kl(teacher,init,h)
        for bi,b in enumerate(p['states']):
            s=b.to(device); online=s[-128:]
            with torch.no_grad():
                ta,_=teacher(online,deterministic=True); ia,_=init(online,deterministic=True)
                ds=distance(online,ta); bs=q(online,ta)-q(online,ia)
                ws=torch.sigmoid(-(ds-float(ref['median']))/max(float(ref['iqr']),EPS))
                if torch.unique(online,dim=0).shape[0]<16: ws=torch.ones_like(ws)
                wa=torch.sigmoid(bs/(torch.quantile(bs,.75)-torch.quantile(bs,.25)).clamp_min(.1))
                ws=ws/ws.mean().clamp_min(1e-8); wa=wa/wa.mean().clamp_min(1e-8)
                prekl=kl(teacher,init,online)
                match=float((ws*prekl).mean()/prekl.mean()) if prekl.mean().item()>EPS else 1.
            gen=torch.Generator(device=device).manual_seed(83000+stage+bi)
            perm=torch.randperm(len(ws),device=device,generator=gen)
            outcomes={}; summaries={}
            for method in ('no_kl','fixed','support','advantage','shuffled','matched_support','gate'):
                a=actor_new(st['actor']); optim=torch.optim.Adam(a.parameters()); optim.load_state_dict(copy.deepcopy(st['actor_optim']))
                # Common random numbers for all methods and for the holdout surrogate.
                torch.manual_seed(93000+stage+bi)
                ac,lp=a(s,deterministic=False); loss=(alpha*lp.reshape(-1)-q(s,ac)).mean()
                k=kl(teacher,a,online); params=list(a.parameters())
                g=gradients(loss,params); hk=gradients(k.mean(),params); c=cosine(g,hk)
                weight={'support':ws,'advantage':wa,'shuffled':ws[perm]}.get(method,torch.ones_like(k))
                lam=0. if method=='no_kl' else opt.lam
                if method=='matched_support': lam*=match
                if method=='gate' and np.isfinite(c) and c<0: lam*=.25
                reg=lam*(weight*k).mean(); rg=gradients(reg,params)
                optim.zero_grad(set_to_none=True); (loss+reg).backward(); optim.step()
                with torch.no_grad():
                    a_post,_=a(h,deterministic=True); post_q=q(h,a_post); post_kl=kl(teacher,a,h)
                    # Use the identical stochastic evaluation draws for each branch.
                    torch.manual_seed(103000+stage+bi)
                    sampled,logp=a(h,deterministic=False)
                    surrogate=(q(h,sampled)-alpha*logp.reshape(-1))
                outcomes[method]=(post_q,post_kl,surrogate)
                summaries[method]=dict(stage=stage,batch=bi,method=method,base_loss=float(loss.detach()),
                    cosine=c,rl_grad=float(g.norm()),kl_grad=float(hk.norm()),reg_grad=float(rg.norm()),
                    effective_lambda=lam,penalty=float(reg.detach()),mean_support=float(ds.mean()),
                    mean_advantage=float(bs.mean()),mean_pre_kl=float(prekl.mean()))
            base_losses=[x['base_loss'] for x in summaries.values()]
            if max(base_losses)-min(base_losses)>1e-4: raise RuntimeError('Paired base loss mismatch')
            q0,k0,v0=outcomes['no_kl']
            for method,(qv,kv,vv) in outcomes.items():
                dq=qv-q0; dk=kv-k0; dv=vv-v0
                records.append(dict(summaries[method],q_gain=float(dq.mean()),kl_change=float(dk.mean()),
                                     surrogate_gain=float(dv.mean()),heldout_states=len(h)))
                if method=='fixed':
                    for i in range(len(h)):
                        state_rows.append(dict(stage=stage,batch=bi,state_id=i,familiarity=-float(dist[i]),
                              advantage=float(adv[i]),critic_disagreement=float(disagree[i]),
                              action_distance=float(delta_action[i]),pre_kl=float(kl0[i]),
                              q_gain=float(dq[i]),surrogate_gain=float(dv[i]),kl_change=float(dk[i])))
        print('[AUDIT STAGE DONE]',stage,len(p['states']),len(h),flush=True)
    df=pd.DataFrame(records); sd=pd.DataFrame(state_rows)
    df.to_csv(out/'paired_batches.csv',index=False); sd.to_csv(out/'state_signals.csv',index=False)
    # Bootstrap paired batch means, conditional on one checkpoint/replay and fixed holdout.
    rng=np.random.default_rng(42); table=[]
    for (stage,m),g in df.groupby(['stage','method']):
        for endpoint in ('q_gain','surrogate_gain','kl_change'):
            v=g[endpoint].to_numpy(); draws=rng.choice(v,(2000,len(v)),replace=True).mean(1)
            table.append(dict(stage=stage,method=m,endpoint=endpoint,mean=v.mean(),lo=np.quantile(draws,.025),hi=np.quantile(draws,.975),batches=len(v)))
    summary=pd.DataFrame(table); summary.to_csv(out/'paired_summary.csv',index=False)
    corr=[]
    def rank(x,y):
        x=np.asarray(x);y=np.asarray(y); ok=np.isfinite(x)&np.isfinite(y)
        return float(spearmanr(x[ok],y[ok])[0]) if ok.sum()>2 and np.std(x[ok])>0 and np.std(y[ok])>0 else np.nan
    # State-level: average across paired batches first, do not treat repeated states as independent.
    for stage,g in sd.groupby('stage'):
        h=g.groupby('state_id').mean(numeric_only=True)
        for signal in ('familiarity','advantage','critic_disagreement','action_distance','pre_kl'):
            for target in ('q_gain','surrogate_gain'):
                corr.append(dict(stage=stage,unit='heldout_state',signal=signal,target=target,rho=rank(h[signal],h[target]),n=len(h)))
    # Batch-level: compare within stages rather than pooling stage differences.
    for stage,g in df[df.method=='fixed'].groupby('stage'):
        g=g.copy(); g['grad_ratio']=g.kl_grad/g.rl_grad.clip(lower=EPS);g['familiarity']=-g.mean_support
        for signal in ('cosine','grad_ratio','familiarity','mean_advantage','mean_pre_kl'):
            for target in ('q_gain','surrogate_gain'):
                corr.append(dict(stage=stage,unit='paired_batch',signal=signal,target=target,rho=rank(g[signal],g[target]),n=len(g)))
    cr=pd.DataFrame(corr);cr.to_csv(out/'signal_correlations.csv',index=False)
    print(summary[summary.endpoint=='q_gain'].to_string(index=False)); print(cr.to_string(index=False))
    (out/'DONE.json').write_text(json.dumps({'pilot':str(run),'lambda':opt.lam,'stages':STAGES}))


def summarize(opt):
    import pandas as pd
    rows=[]
    for p in sorted(ROOT.glob('*/DONE.json')):
        run=p.parent
        if not (run/'manifest.json').exists(): continue
        m=json.loads((run/'manifest.json').read_text()); done=json.loads(p.read_text())
        files=list(run.glob('*_evaluations.csv'))
        if len(files)!=1: continue
        d=pd.read_csv(files[0]); x=d.online_step.to_numpy(); y=d.normalized_score.to_numpy()
        if x[0]!=0 or x[-1]!=m['steps'] or len(np.unique(x))!=len(x): raise RuntimeError('Bad evaluation grid '+str(run))
        row=dict(run=run.name,arm=m['arm'],seed=m['seed'],eval_seed=m['eval_seed'],steps=m['steps'],lambda_nominal=m['lam'],
                 auc=np.trapz(y,x)/x[-1],drop=y[0]-y[1:].min(),final=y[-1],seconds=done['seconds'])
        if (run/'strength.csv').exists():
            z=pd.read_csv(run/'strength.csv');row.update(mean_lambda=z.effective_lambda.mean(),mean_penalty=z.penalty.mean(),
              mean_reg_grad=z.reg_grad.mean(),conflict_fraction=(z.cosine<0).mean())
        rows.append(row)
    df=pd.DataFrame(rows);print(df.to_string(index=False));
    if not df.empty: df.to_csv(ROOT/'study_summary.csv',index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    for name in ('pilot','online'):
        a=sub.add_parser(name);a.add_argument('--name',required=True);a.add_argument('--seed',type=int,default=0)
        a.add_argument('--eval-seed',type=int,default=10000);a.add_argument('--episodes',type=int,default=5)
        a.add_argument('--lam',type=float,default=.1);a.add_argument('--steps',type=int,default=1000);a.add_argument('--eval-freq',type=int,default=100)
        a.add_argument('--window-start',type=int,default=0)
        a.add_argument('--window-end',type=int,required=True)
        a.add_argument('--batches',type=int,default=20);a.add_argument('--holdout',type=int,default=256)
        a.add_argument('--arm',choices=['no_kl','fixed','gate','matched','advantage','advantage_shuffled','advantage_matched','support','support_shuffled','support_matched','cvae','cvae_shuffled','cvae_matched'],default='no_kl');a.add_argument('--gate-run',default='gate_s0');a.add_argument('--reference-run',default=None)
    a=sub.add_parser('audit');a.add_argument('--pilot-run',default='pilot_s0');a.add_argument('--name',default='audit_s0');a.add_argument('--lam',type=float,default=.1)
    sub.add_parser('summary'); opt=p.parse_args()
    if opt.command in ('pilot','online'): launch(opt)
    elif opt.command=='audit': audit(opt)
    else: summarize(opt)

if __name__=='__main__': main()
