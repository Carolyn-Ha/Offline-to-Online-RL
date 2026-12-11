import os
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog, brentq
from scipy.special import expit

source = Path(
    "experiments/m5/e47_optimal_guidance.py"
).read_text()

anchor = "\nrows = []"
assert source.count(anchor) == 1

ns = {}
exec(source.split(anchor)[0], ns)

S = ns["S"]
GAMMA = ns["GAMMA"]
demand = ns["demand"]
teacher = ns["teacher"]
student = ns["students"]["level10"]
teacher_action = ns["teacher_action"]
states = ns["states"]
build_model = ns["build_model"]

OUT = Path("results/e4_m5/e49_regime_positive_control")

N = 2*S
eye = np.eye(N)

initial = np.zeros(N)
initial[0] = .5
initial[S] = .5

disagreement = np.tile(
    1-student[states, teacher_action], 2
)

regime = np.repeat([0, 1], S)

counts = np.load(
    "results/e4_m5/e44_exact_utility/offline_counts.npy"
)

joint = np.tile(
    np.log(counts[states, teacher_action] + .5),
    2
)

active = disagreement > 0

joint = (
    joint-joint[active].mean()
) / max(joint[active].std(), 1e-10)

rows = []
allocations = []

for rho in [.5, .9, .98]:

    regime_transition = np.array([
        [rho, 1-rho],
        [1-rho, rho]
    ])

    PT = np.zeros((N, N))
    PS = np.zeros((N, N))

    cT = np.zeros(N)
    cS = np.zeros(N)

    for z, scale in enumerate([.75, 1.5]):

        samples = np.floor(
            demand*scale + .5
        ).astype(int)

        T, R = build_model(samples)

        local_PT = np.einsum(
            "sa,san->sn", teacher, T
        )

        local_PS = np.einsum(
            "sa,san->sn", student, T
        )

        sl = slice(z*S, (z+1)*S)

        cT[sl] = np.sum(teacher*R, axis=1)
        cS[sl] = np.sum(student*R, axis=1)

        for next_z in [0, 1]:

            next_sl = slice(
                next_z*S, (next_z+1)*S
            )

            PT[sl, next_sl] = (
                regime_transition[z, next_z]
                * local_PT
            )

            PS[sl, next_sl] = (
                regime_transition[z, next_z]
                * local_PS
            )

    assert np.allclose(PT.sum(axis=1), 1)
    assert np.allclose(PS.sum(axis=1), 1)

    def assess(p):

        transition = (
            p[:, None]*PT
            + (1-p[:, None])*PS
        )

        cost = p*cT + (1-p)*cS

        v = np.linalg.solve(
            eye-GAMMA*transition, cost
        )

        occ = np.linalg.solve(
            eye-GAMMA*transition.T,
            (1-GAMMA)*initial
        )

        assert np.isclose(occ.sum(), 1)
        assert np.allclose(
            v, cost+GAMMA*transition@v
        )

        return (
            float(initial@v),
            float(occ@(p*disagreement)),
            v,
            occ
        )

    _, _, vs, _ = assess(np.zeros(N))

    benefit = vs - (
        cT + GAMMA*PT@vs
    )

    advantage = (
        benefit-benefit[active].mean()
    ) / max(benefit[active].std(), 1e-10)


    # Observation categories:
    # 0 = known low demand
    # 1 = known high demand
    # 2 = censored, actually low
    # 3 = censored, actually high
    # 4 = initial observation missing

    O = 5
    D = 2*S*O

    actions = np.asarray(ns["actions"])

    threshold = int(os.environ["P43_THRESHOLD"])
    reference_policy = os.environ["P43_REFERENCE"]

    assert threshold > 0
    assert reference_policy in ["student", "fixed"]

    def make_transition(policy, original):

        blocks = []

        for z, scale in enumerate([.75, 1.5]):

            samples = np.floor(
                demand*scale+.5
            ).astype(int)

            local = np.zeros((S,S,O))

            for i, inv in enumerate(states):

                for ai, action in enumerate(actions):

                    weight = policy[i,ai]

                    if weight == 0:
                        continue

                    available = int(inv+action)

                    assert available <= ns["CAP"]

                    sales = np.minimum(
                        samples, available
                    )

                    remaining = available-sales

                    high = samples >= threshold

                    unknown = (
                        (available < threshold)
                        & (sales == available)
                    )

                    category = np.where(
                        unknown,
                        2+high.astype(int),
                        high.astype(int),
                    )

                    np.add.at(
                        local[i],
                        (remaining,category),
                        weight/len(samples),
                    )

            sl = slice(z*S,(z+1)*S)

            expected = (
                original[sl,:S]
                + original[sl,S:]
            )

            # Reproduce original inventory dynamics.

            np.testing.assert_allclose(
                local.sum(axis=2),
                expected,
                atol=1e-10,
                rtol=0,
            )

            expanded = np.repeat(
                local.reshape(S,S*O),
                O, axis=0,
            )

            blocks.append(
                sp.kron(
                    sp.csr_matrix(
                        regime_transition[z:z+1]
                    ),
                    sp.csr_matrix(expanded),
                    format="csr",
                )
            )

        transition = sp.vstack(
            blocks,format="csr"
        )

        np.testing.assert_allclose(
            np.asarray(
                transition.sum(axis=1)
            ).ravel(),
            1., atol=1e-12,
        )

        return transition

    AT = make_transition(teacher, PT)
    AS = make_transition(student, PS)

    ct = np.repeat(cT,O)
    cs = np.repeat(cS,O)
    dis = np.repeat(disagreement,O)

    mu = np.zeros((2,S,O))

    mu[0,0,4] = .5
    mu[1,0,4] = .5

    mu = mu.reshape(-1)

    identity = sp.eye(D,format="csc")

    def assess_augmented(p, cost=True):

        transition = (
            AT.multiply(p[:,None])
            + AS.multiply((1-p)[:,None])
        ).tocsr()

        occ = spsolve(
            identity-GAMMA*transition.T,
            (1-GAMMA)*mu,
        )

        assert np.isclose(occ.sum(),1.)
        assert occ.min() > -1e-9

        usage = float(occ@(p*dis))

        if not cost:
            return usage

        immediate = p*ct+(1-p)*cs

        total = float(
            occ@immediate/(1-GAMMA)
        )

        return total,usage,occ

    prob = .5

    fixed_cost,budget,_,_ = assess(
        np.full(N,prob)
    )

    fixed_aug,usage_aug,_ = assess_augmented(
        np.full(D,prob)
    )

    np.testing.assert_allclose(
        [fixed_aug,usage_aug],
        [fixed_cost,budget],
        atol=1e-8,
    )

    ref_prob = (
        0. if reference_policy == "student"
        else .5
    )

    _,_,occ_student = assess_augmented(
        np.full(D, ref_prob)
    )

    mass = np.maximum(
        occ_student.reshape(2,S,O),0.
    )

    true_score = advantage.reshape(2,S)

    numerator = (
        mass*true_score[:,:,None]
    ).sum(axis=0)

    denominator = mass.sum(axis=0)

    # Reference score conditional on inventory.

    inventory_score = np.divide(
        numerator.sum(axis=1),
        denominator.sum(axis=1),
        out=true_score.mean(axis=0),
        where=denominator.sum(axis=1)>1e-15,
    )

    mappings = {
        "inventory_only":[0,0,0,0,0],
        "censored":[0,1,2,2,3],
        "uncensored":[0,1,2,3,4],
    }

    for method, mapping in mappings.items():

        mapping = np.asarray(mapping)

        score = np.zeros((S,O))
        supported = np.zeros((S,O), dtype=bool)

        # Compute posterior utility using only
        # the information available to the allocator.

        for group in np.unique(mapping):

            mask = mapping==group

            num = numerator[:,mask].sum(axis=1)
            den = denominator[:,mask].sum(axis=1)

            group_score = np.divide(
                num,den,
                out=inventory_score.copy(),
                where=den>1e-15,
            )

            score[:,mask] = group_score[:,None]
            supported[:,mask] = (den > 1e-15)[:,None]

        def make_policy(intercept):

            observed = expit(
                intercept+2*score
            )

            return np.broadcast_to(
                observed[None,:,:],
                (2,S,O),
            ).reshape(-1)

        def budget_error(intercept):

            return assess_augmented(
                make_policy(intercept),
                cost=False,
            )-budget

        intercept = brentq(
            budget_error,-100.,100.
        )

        p = make_policy(intercept)

        np.testing.assert_array_equal(
            p[:S*O],p[S*O:]
        )

        cost,usage,occ = assess_augmented(p)

        assert abs(usage-budget)<1e-8

        # Censoring frequency is policy dependent.

        occupied = occ.reshape(2,S,O)

        observed_mass = occupied[:,:,:4].sum()

        unknown_rate = (
            occupied[:,:,2:4].sum()
            / observed_mass
        )

        saving = (
            100*(fixed_cost-cost)/fixed_cost
        )

        rows.append({
            "persistence":rho,
            "method":method,
            "threshold":threshold,
            "fixed_cost":fixed_cost,
            "discounted_cost":cost,
            "teacher_usage":usage,
            "target_usage":budget,
            "matching_error":abs(usage-budget),
            "saving_vs_fixed_pct":saving,
            "censoring_rate":unknown_rate,
            "reference_policy":reference_policy,
            "reference_unknown_mass":float(
                mass[:,:,2:4].sum()
            ),
            "unsupported_observation_mass":float(
                occupied.sum(axis=0)[~supported].sum()
            ),
        })

        print(
            f"[PASS] rho={rho}, "
            f"method={method}, "
            f"saving={saving:.6f}%, "
            f"censoring={unknown_rate:.6f}",
            flush=True,
        )

results = pd.DataFrame(rows)

assert len(results)==9

reference = pd.read_csv(
    "results/p4_inventory/"
    "p41_noisy_regime_v1/all_results.csv"
)

ref = reference[
    (reference.fixed_probability==.5)
    & (reference.observation_error==.5)
][[
    "persistence",
    "discounted_cost",
    "lp_optimal_cost",
]].rename(columns={
    "discounted_cost":"inventory_reference"
})

results = results.merge(
    ref,on="persistence",
    validate="many_to_one",
)

assert len(results)==9

blind = results[
    results.method=="inventory_only"
]

if reference_policy == "student":
    np.testing.assert_allclose(
        blind.discounted_cost,
        blind.inventory_reference,
        atol=1e-5,rtol=1e-8,
    )

# With independent regimes, previous demand
# contains no current-regime information.

negative = results[
    results.persistence==.5
]

np.testing.assert_allclose(
    negative.discounted_cost,
    float(
        blind.loc[
            blind.persistence==.5,
            "discounted_cost"
        ].iloc[0]
    ),
    atol=1e-5,rtol=1e-8,
)

assert np.all(
    results.discounted_cost
    >= results.lp_optimal_cost-1e-5
)

OUT = Path(
    f"results/p4_inventory/"
    f"p43_stress_t{threshold}_{reference_policy}"
)

OUT.mkdir(parents=True,exist_ok=False)

results.to_csv(
    OUT/"all_results.csv",index=False
)

wide = results.pivot(
    index="persistence",
    columns="method",
    values="saving_vs_fixed_pct",
)

wide["censoring_loss_pp"] = (
    wide.uncensored-wide.censored
)

wide.to_csv(OUT/"summary.csv")

print("\n===== CENSORING RESULTS =====")

print(results.round(6).to_string(index=False))

print("\n===== SAVINGS COMPARISON =====")

print(wide.round(6).to_string())

(OUT/"DONE.json").write_text(
    json.dumps({
        "rows":len(results),
        "evaluation":"exact",
        "transition_reproduction":True,
        "inventory_reference_check":
            reference_policy == "student",
        "reference_policy":reference_policy,
        "threshold":threshold,
        "negative_control":True,
        "budget_matching":True,
        "lp_bound_check":True,
    },indent=2)
)

print("\nALL P4.3 CHECKS PASSED")
