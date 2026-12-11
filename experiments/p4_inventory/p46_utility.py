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



def true_utility(rho, scales=(.75,1.5)):

    local_T, local_S = [], []
    local_cT, local_cS = [], []

    for scale in scales:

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



profiles = {
    "correct":(.75,1.5),
    "compressed":(.90,1.10),
    "regime_blind":(1.,1.),
    "reversed":(1.5,.75),
}

rows = []

for true_rho in [.9,.98]:

    model = make_model(true_rho,.25)

    fixed_cost,budget,_ = assess(
        model,np.full(D,.5)
    )

    # Keep the posterior correct.

    post,mass = posterior(model)

    correct_utility = true_utility(
        true_rho
    )

    correct_score = np.sum(
        post*correct_utility[:,None,:],
        axis=0,
    )

    observed_mass = mass.sum(axis=0)

    for assumed_rho in [.5,.9,.98]:

        for profile,scales in profiles.items():

            utility = true_utility(
                assumed_rho,scales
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
                    model,make_policy(b)
                )[1]-budget,
                -100.,100.,
            )

            p = make_policy(b)

            cost,usage,_ = assess(model,p)

            assert abs(usage-budget)<1e-8

            score_rmse = float(
                np.sqrt(
                    np.sum(
                        observed_mass
                        *(score-correct_score)**2
                    )
                )
            )

            saving = (
                100*(fixed_cost-cost)
                /fixed_cost
            )

            rows.append({
                "true_rho":true_rho,
                "assumed_rho":assumed_rho,
                "utility_profile":profile,
                "scale_low":scales[0],
                "scale_high":scales[1],
                "fixed_cost":fixed_cost,
                "discounted_cost":cost,
                "saving_vs_fixed_pct":saving,
                "teacher_usage":usage,
                "target_usage":budget,
                "matching_error":abs(usage-budget),
                "standardized_score_rmse":score_rmse,
            })

            print(
                f"[PASS] true_rho={true_rho}, "
                f"assumed_rho={assumed_rho}, "
                f"profile={profile}, "
                f"saving={saving:.6f}%, "
                f"score_rmse={score_rmse:.6f}",
                flush=True,
            )

results = pd.DataFrame(rows)

assert len(results)==24

keys = [
    "true_rho",
    "assumed_rho",
    "utility_profile",
]

assert not results.duplicated(keys).any()

# Correct model must reproduce P4.2.

correct = results[
    (results.true_rho==results.assumed_rho)
    & (results.utility_profile=="correct")
]

ref = pd.read_csv(
    "results/p4_inventory/"
    "p42_history_v1/all_results.csv"
)

ref = ref[
    (ref.observation_error==.25)
    & (ref.history_length==4)
    & (ref.persistence.isin([.9,.98]))
]

check = correct.merge(
    ref[[
        "persistence",
        "discounted_cost",
    ]],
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

np.testing.assert_allclose(
    correct.standardized_score_rmse,
    0.,atol=1e-10,
)

# Compare against the full-information LP bound.

bounds = ref[[
    "persistence",
    "lp_optimal_cost",
]]

results = results.merge(
    bounds,
    left_on="true_rho",
    right_on="persistence",
    validate="many_to_one",
)

assert len(results)==24

assert np.all(
    results.discounted_cost
    >= results.lp_optimal_cost-1e-5
)

baseline = correct[[
    "true_rho",
    "saving_vs_fixed_pct",
]].rename(columns={
    "saving_vs_fixed_pct":
        "correct_model_saving_pct"
})

results = results.merge(
    baseline,on="true_rho",
    validate="many_to_one"
)

results["utility_loss_pp"] = (
    results.correct_model_saving_pct
    - results.saving_vs_fixed_pct
)

OUT = Path(
    "results/p4_inventory/p46_utility_v1"
)

OUT.mkdir(parents=True,exist_ok=False)

results.to_csv(
    OUT/"all_results.csv",index=False
)

wide = results.pivot(
    index=["true_rho","assumed_rho"],
    columns="utility_profile",
    values="saving_vs_fixed_pct",
)

wide.to_csv(OUT/"summary.csv")

print("\n===== SAVINGS VS FIXED (%) =====")
print(wide.round(6).to_string())

print("\n===== STANDARDIZED SCORE RMSE =====")

print(
    results.pivot(
        index=["true_rho","assumed_rho"],
        columns="utility_profile",
        values="standardized_score_rmse",
    ).round(6).to_string()
)

print("\n===== MEAN BY UTILITY PROFILE =====")

print(
    results.groupby("utility_profile")[[
        "saving_vs_fixed_pct",
        "utility_loss_pp",
        "standardized_score_rmse",
    ]].mean().round(6).to_string()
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
        "posterior_model":"correct",
        "utility_model":"potentially misspecified",
        "profiles":profiles,
        "p42_reproduction":True,
        "lp_bound_check":True,
        "budget_matching":True,
    },indent=2)
)

print("\nALL P4.6-B CHECKS PASSED")
