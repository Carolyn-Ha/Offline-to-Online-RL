from pathlib import Path
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp

from scipy.sparse.linalg import spsolve
from scipy.optimize import brentq
from scipy.special import expit

src = Path(
    "experiments/m5/e49_regime_positive_control.py"
)

source = src.read_text()

anchor = "\nrows = []"

assert source.count(anchor)==1

ctx = {}

exec(
    compile(
        source.split(anchor,1)[0],
        str(src),"exec"
    ),
    ctx,
)

S = ctx["S"]
gamma = ctx["GAMMA"]
demand = ctx["demand"]
teacher = ctx["teacher"]
student = ctx["student"]
build_model = ctx["build_model"]

L = 4
H = 2**L
M = 2*H
D = M*S

local_T, local_S = [], []
local_cT, local_cS = [], []

for scale in [.75,1.5]:

    samples = np.floor(
        demand*scale+.5
    ).astype(int)

    T,R = build_model(samples)

    local_T.append(
        np.einsum("sa,san->sn",teacher,T)
    )

    local_S.append(
        np.einsum("sa,san->sn",student,T)
    )

    local_cT.append(
        np.sum(teacher*R,axis=1)
    )

    local_cS.append(
        np.sum(student*R,axis=1)
    )

dis = 1-student[
    np.arange(S),teacher.argmax(axis=1)
]

dis_aug = np.tile(dis,M)

ct = np.repeat(
    np.asarray(local_cT)[:,None,:],
    H,axis=1
).reshape(-1)

cs = np.repeat(
    np.asarray(local_cS)[:,None,:],
    H,axis=1
).reshape(-1)

eye = sp.eye(D,format="csc")


def make_model(rho,error):

    Z = np.array([
        [rho,1-rho],
        [1-rho,rho],
    ])

    E = np.array([
        [1-error,error],
        [error,1-error],
    ])

    kernels = []

    for z in [0,1]:

        rr,cc,vv = [],[],[]

        for h in range(H):
            for nz in [0,1]:
                for y in [0,1]:

                    nh = ((h<<1)|y)%H

                    rr.append(z*H+h)
                    cc.append(nz*H+nh)
                    vv.append(Z[z,nz]*E[nz,y])

        kernels.append(
            sp.csr_matrix(
                (vv,(rr,cc)),
                shape=(M,M),
            )
        )

    K = kernels[0]+kernels[1]

    zh = np.zeros(M)
    zh[0] = zh[H] = .5

    for _ in range(L):
        zh = K.T@zh

    np.testing.assert_allclose(
        K.T@zh,zh,atol=1e-12
    )

    inv = np.zeros(S)
    inv[0] = 1

    mu = np.kron(zh,inv)

    def augment(local):

        A = sum(
            sp.kron(
                kernels[z],
                sp.csr_matrix(local[z]),
                format="csr",
            )
            for z in [0,1]
        )

        np.testing.assert_allclose(
            np.asarray(A.sum(axis=1)).ravel(),
            1.,atol=1e-12,
        )

        return A

    return (
        augment(local_T),
        augment(local_S),
        mu,
    )


def assess(model,p):

    AT,AS,mu = model

    transition = (
        AT.multiply(p[:,None])
        + AS.multiply((1-p)[:,None])
    ).tocsr()

    occ = spsolve(
        eye-gamma*transition.T,
        (1-gamma)*mu,
    )

    assert np.isclose(occ.sum(),1.)
    assert occ.min()>-1e-9

    cost = float(
        occ@(p*ct+(1-p)*cs)/(1-gamma)
    )

    usage = float(occ@(p*dis_aug))

    return cost,usage,occ


def posterior(model):

    _,_,occ = assess(
        model,np.zeros(D)
    )

    mass = np.maximum(
        occ.reshape(2,H,S),0.
    )

    den = mass.sum(axis=0)

    post = np.divide(
        mass,
        den[None,:,:],
        out=np.full_like(mass,.5),
        where=den[None,:,:]>1e-15,
    )

    np.testing.assert_allclose(
        post.sum(axis=0),1.,
        atol=1e-10,
    )

    return post,mass


def true_utility(rho):

    PT = np.block([
        [rho*local_T[0],
         (1-rho)*local_T[0]],
        [(1-rho)*local_T[1],
         rho*local_T[1]],
    ])

    PS = np.block([
        [rho*local_S[0],
         (1-rho)*local_S[0]],
        [(1-rho)*local_S[1],
         rho*local_S[1]],
    ])

    cT = np.concatenate(local_cT)
    cS = np.concatenate(local_cS)

    vs = np.linalg.solve(
        np.eye(2*S)-gamma*PS,cS
    )

    benefit = vs-(cT+gamma*PT@vs)

    active = np.tile(dis,2)>0

    score = (
        benefit-benefit[active].mean()
    )/max(benefit[active].std(),1e-10)

    return score.reshape(2,S)


rows = []

for true_rho in [.9,.98]:

    true_model = make_model(
        true_rho,.25
    )

    fixed_cost,budget,_ = assess(
        true_model,np.full(D,.5)
    )

    utility = true_utility(true_rho)

    true_post,true_mass = posterior(
        true_model
    )

    for assumed_rho in [.5,.9,.98]:

        for assumed_error in [.1,.25,.5,.75]:

            assumed_model = make_model(
                assumed_rho,assumed_error
            )

            post,_ = posterior(
                assumed_model
            )

            score = np.sum(
                post*utility[:,None,:],
                axis=0,
            )

            def make_policy(b):

                observed = expit(b+2*score)

                return np.broadcast_to(
                    observed[None,:,:],
                    (2,H,S),
                ).reshape(-1)

            b = brentq(
                lambda b: assess(
                    true_model,
                    make_policy(b)
                )[1]-budget,
                -100.,100.,
            )

            p = make_policy(b)

            cost,usage,_ = assess(
                true_model,p
            )

            assert abs(usage-budget)<1e-8

            saving = (
                100*(fixed_cost-cost)
                /fixed_cost
            )

            # Posterior prediction error under
            # the true student-reference distribution.

            brier = float(
                np.sum(
                    true_mass[0]*post[1]**2
                    + true_mass[1]*(1-post[1])**2
                )
            )

            rows.append({
                "true_rho":true_rho,
                "true_error":.25,
                "assumed_rho":assumed_rho,
                "assumed_error":assumed_error,
                "fixed_cost":fixed_cost,
                "discounted_cost":cost,
                "saving_vs_fixed_pct":saving,
                "teacher_usage":usage,
                "target_usage":budget,
                "matching_error":abs(usage-budget),
                "posterior_brier":brier,
            })

            print(
                f"[PASS] true_rho={true_rho}, "
                f"assumed_rho={assumed_rho}, "
                f"assumed_error={assumed_error}, "
                f"saving={saving:.6f}%, "
                f"brier={brier:.6f}",
                flush=True,
            )

results = pd.DataFrame(rows)

assert len(results)==24

# Correctly specified model must reproduce P4.2.

ref = pd.read_csv(
    "results/p4_inventory/"
    "p42_history_v1/all_results.csv"
)

correct = results[
    (results.true_rho==results.assumed_rho)
    & (results.assumed_error==.25)
]

ref = ref[
    (ref.observation_error==.25)
    & (ref.history_length==4)
]

check = correct.merge(
    ref[["persistence","discounted_cost"]],
    left_on="true_rho",
    right_on="persistence",
    suffixes=("","_reference"),
    validate="one_to_one",
)

assert len(check)==2

np.testing.assert_allclose(
    check.discounted_cost,
    check.discounted_cost_reference,
    atol=1e-5,rtol=1e-8,
)

print("[PASS] P4.2 reproduction")

# Ignoring all history signals must reproduce
# the inventory-only policy under correct rho.

blind = results[
    (results.true_rho==results.assumed_rho)
    & (results.assumed_error==.5)
]

p41 = pd.read_csv(
    "results/p4_inventory/"
    "p41_noisy_regime_v1/all_results.csv"
)

p41 = p41[
    (p41.observation_error==.5)
    & (p41.fixed_probability==.5)
]

check = blind.merge(
    p41[["persistence","discounted_cost"]],
    left_on="true_rho",
    right_on="persistence",
    suffixes=("","_reference"),
    validate="one_to_one",
)

assert len(check)==2

np.testing.assert_allclose(
    check.discounted_cost,
    check.discounted_cost_reference,
    atol=1e-5,rtol=1e-8,
)

print("[PASS] Inventory-only reproduction")

baseline = correct[[
    "true_rho","saving_vs_fixed_pct"
]].rename(columns={
    "saving_vs_fixed_pct":
        "correct_model_saving_pct"
})

results = results.merge(
    baseline,on="true_rho",
    validate="many_to_one"
)

results["misspecification_loss_pp"] = (
    results.correct_model_saving_pct
    - results.saving_vs_fixed_pct
)

OUT = Path(
    "results/p4_inventory/"
    "p46_misspecification_v1"
)

OUT.mkdir(parents=True,exist_ok=False)

results.to_csv(
    OUT/"all_results.csv",index=False
)

wide = results.pivot(
    index=["true_rho","assumed_rho"],
    columns="assumed_error",
    values="saving_vs_fixed_pct",
)

wide.to_csv(OUT/"summary.csv")

print("\n===== SAVINGS VS FIXED (%) =====")
print(wide.round(6).to_string())

print("\n===== POSTERIOR BRIER =====")
print(
    results.pivot(
        index=["true_rho","assumed_rho"],
        columns="assumed_error",
        values="posterior_brier",
    ).round(6).to_string()
)

print(
    "\nWORSE THAN FIXED:",
    int((results.saving_vs_fixed_pct<0).sum()),
    "/",len(results)
)

print(
    "MAX MATCHING ERROR:",
    results.matching_error.max()
)

(OUT/"DONE.json").write_text(
    json.dumps({
        "rows":len(results),
        "history_length":L,
        "utility_model":"true",
        "posterior_model":"potentially misspecified",
        "p42_reproduction":True,
        "inventory_only_reproduction":True,
        "budget_matching":True,
    },indent=2)
)

print("\nALL P4.6-A CHECKS PASSED")
