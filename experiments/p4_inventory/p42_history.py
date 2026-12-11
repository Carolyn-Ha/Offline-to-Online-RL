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


    # Preserve the original true-regime model.
    # Extract inventory transition matrices.

    local_T = [
        PT[:S, :S] + PT[:S, S:],
        PT[S:, :S] + PT[S:, S:],
    ]

    local_S = [
        PS[:S, :S] + PS[:S, S:],
        PS[S:, :S] + PS[S:, S:],
    ]

    true_score = advantage.reshape(2, S)

    prob = .5

    fixed_cost, budget, _, _ = assess(
        np.full(N, prob)
    )

    for error in [.10, .25, .50]:

        emission = np.array([
            [1-error, error],
            [error, 1-error],
        ])

        for L in [1, 2, 4, 6]:

            H = 2**L
            M = 2*H
            D = M*S

            # State ordering: regime, history, inventory.
            # The newest signal is the least significant bit.

            kernels = []

            for z in [0, 1]:

                rr, cc, vv = [], [], []

                for hist in range(H):
                    for next_z in [0, 1]:
                        for y in [0, 1]:

                            next_hist = (
                                (hist << 1) | y
                            ) % H

                            rr.append(z*H + hist)

                            cc.append(
                                next_z*H + next_hist
                            )

                            vv.append(
                                regime_transition[z,next_z]
                                * emission[next_z,y]
                            )

                kernels.append(
                    sp.csr_matrix(
                        (vv, (rr, cc)),
                        shape=(M,M),
                    )
                )

            K = kernels[0] + kernels[1]

            np.testing.assert_allclose(
                np.asarray(K.sum(axis=1)).ravel(),
                1.,
                atol=1e-12,
            )

            # Stationary regime prehistory:
            # evolve L times to replace arbitrary initial bits.

            zh = np.zeros(M)

            zh[0] = zh[H] = .5

            for _ in range(L):
                zh = K.T @ zh

            np.testing.assert_allclose(
                K.T @ zh, zh, atol=1e-12
            )

            inv0 = np.zeros(S)
            inv0[0] = 1.

            mu = np.kron(zh, inv0)

            assert np.isclose(mu.sum(), 1.)

            AT = (
                sp.kron(
                    kernels[0],
                    sp.csr_matrix(local_T[0]),
                    format="csr",
                )
                + sp.kron(
                    kernels[1],
                    sp.csr_matrix(local_T[1]),
                    format="csr",
                )
            )

            AS = (
                sp.kron(
                    kernels[0],
                    sp.csr_matrix(local_S[0]),
                    format="csr",
                )
                + sp.kron(
                    kernels[1],
                    sp.csr_matrix(local_S[1]),
                    format="csr",
                )
            )

            for A in [AT, AS]:

                np.testing.assert_allclose(
                    np.asarray(
                        A.sum(axis=1)
                    ).ravel(),
                    1.,
                    atol=1e-12,
                )

            def expand(x):

                return np.broadcast_to(
                    x.reshape(2,1,S),
                    (2,H,S),
                ).reshape(-1).copy()

            ct = expand(cT)
            cs = expand(cS)
            dis = expand(disagreement)

            identity = sp.eye(D, format="csc")

            def evaluate_augmented(p, cost=True):

                transition = (
                    AT.multiply(p[:,None])
                    + AS.multiply((1-p)[:,None])
                ).tocsr()

                occ = spsolve(
                    identity-GAMMA*transition.T,
                    (1-GAMMA)*mu,
                )

                assert np.isclose(
                    occ.sum(), 1., atol=1e-9
                )

                assert occ.min() > -1e-9

                usage = float(
                    occ @ (p*dis)
                )

                if not cost:
                    return usage

                immediate = p*ct+(1-p)*cs

                value = spsolve(
                    identity-GAMMA*transition,
                    immediate,
                )

                total = float(mu @ value)

                occupancy_cost = float(
                    occ @ immediate / (1-GAMMA)
                )

                assert np.isclose(
                    total, occupancy_cost,
                    atol=1e-6,
                )

                return total, usage, occ

            # Check that augmentation does not
            # alter the fixed baseline.

            fixed_aug, usage_aug, _ = (
                evaluate_augmented(
                    np.full(D, prob)
                )
            )

            assert np.isclose(
                fixed_aug, fixed_cost,
                atol=1e-6,
            )

            assert abs(
                usage_aug-budget
            ) < 1e-9

            # Student-reference posterior.

            _, _, occ = evaluate_augmented(
                np.zeros(D)
            )

            mass = np.maximum(
                occ.reshape(2,H,S), 0.
            )

            denominator = mass.sum(axis=0)

            # Fallback for inventory-history pairs
            # absent from the reference occupancy.

            fallback = zh.reshape(2,H)

            fallback = np.divide(
                fallback,
                fallback.sum(axis=0),
                out=np.full((2,H), .5),
                where=fallback.sum(axis=0)>1e-15,
            )

            fallback = np.broadcast_to(
                fallback[:,:,None],
                (2,H,S),
            ).copy()

            posterior = np.divide(
                mass,
                denominator[None,:,:],
                out=fallback,
                where=denominator[None,:,:]>1e-15,
            )

            np.testing.assert_allclose(
                posterior.sum(axis=0),
                1.,
                atol=1e-10,
            )

            # The allocator sees history and inventory,
            # never the true regime.

            score = np.sum(
                posterior*true_score[:,None,:],
                axis=0,
            )

            def make_policy(intercept):

                observed = expit(
                    intercept+2*score
                )

                return np.broadcast_to(
                    observed[None,:,:],
                    (2,H,S),
                ).reshape(-1)

            def budget_error(intercept):

                return evaluate_augmented(
                    make_policy(intercept),
                    cost=False,
                ) - budget

            intercept = brentq(
                budget_error,-100.,100.
            )

            p = make_policy(intercept)

            np.testing.assert_array_equal(
                p[:H*S], p[H*S:]
            )

            cost, usage, _ = (
                evaluate_augmented(p)
            )

            assert abs(usage-budget)<1e-8

            saving = (
                100*(fixed_cost-cost)
                /fixed_cost
            )

            # Measure reference-posterior uncertainty.

            safe = np.clip(
                posterior, 1e-15, 1.
            )

            entropy = -np.sum(
                posterior*np.log2(safe),
                axis=0,
            )

            conditional_entropy = float(
                np.sum(denominator*entropy)
            )

            rows.append({
                "persistence":rho,
                "observation_error":error,
                "history_length":L,
                "augmented_states":D,
                "fixed_probability":prob,
                "fixed_cost":fixed_cost,
                "discounted_cost":cost,
                "teacher_usage":usage,
                "target_usage":budget,
                "matching_error":abs(
                    usage-budget
                ),
                "saving_vs_fixed_pct":saving,
                "conditional_regime_entropy_bits":
                    conditional_entropy,
            })

            print(
                f"[PASS] rho={rho}, "
                f"error={error}, L={L}, "
                f"states={D}, "
                f"saving={saving:.6f}%, "
                f"entropy={conditional_entropy:.6f}",
                flush=True,
            )

results = pd.DataFrame(rows)

assert len(results)==36

keys = [
    "persistence",
    "observation_error",
]

assert not results.duplicated(
    keys+["history_length"]
).any()

reference = pd.read_csv(
    "results/p4_inventory/"
    "p41_noisy_regime_v1/all_results.csv"
)

ref = reference[
    reference.fixed_probability==.5
][keys+[
    "discounted_cost",
    "oracle_cost",
    "lp_optimal_cost",
]].rename(columns={
    "discounted_cost":"p41_cost"
})

results = results.merge(
    ref,on=keys,validate="many_to_one"
)

assert len(results)==36

# L=1 must reproduce the preceding experiment.

one = results[results.history_length==1]

np.testing.assert_allclose(
    one.discounted_cost,
    one.p41_cost,
    atol=1e-5, rtol=1e-8,
)

assert np.all(
    results.discounted_cost
    >= results.lp_optimal_cost-1e-5
)

# Negative controls.

negative = results[
    (results.persistence==.5)
    | (results.observation_error==.5)
]

np.testing.assert_allclose(
    negative.discounted_cost,
    negative.p41_cost,
    atol=1e-5,rtol=1e-8,
)

results["history_gain_pct_points"] = (
    100*(results.p41_cost
         - results.discounted_cost)
    /results.fixed_cost
)

results["remaining_information_loss"] = (
    results.discounted_cost
    - results.oracle_cost
)

OUT = Path(
    "results/p4_inventory/p42_history_v1"
)

OUT.mkdir(parents=True,exist_ok=False)

results.to_csv(
    OUT/"all_results.csv",index=False
)

wide = results.pivot(
    index=keys,
    columns="history_length",
    values="saving_vs_fixed_pct",
)

wide.to_csv(OUT/"history_sensitivity.csv")

entropy = results.pivot(
    index=keys,
    columns="history_length",
    values="conditional_regime_entropy_bits",
)

entropy.to_csv(OUT/"entropy_sensitivity.csv")

print("\n===== SAVINGS VS FIXED (%) =====")
print(wide.round(6).to_string())

print("\n===== CONDITIONAL ENTROPY =====")
print(entropy.round(6).to_string())

print("\nMAX MATCHING ERROR:",
      results.matching_error.max())

(OUT/"DONE.json").write_text(
    json.dumps({
        "rows":len(results),
        "history_lengths":[1,2,4,6],
        "evaluation":"exact sparse augmented MDP",
        "reference_posterior":"student occupancy",
        "p41_reproduction":True,
        "negative_controls":True,
        "lp_bound_check":True,
    },indent=2)
)

print("\nALL P4.2 CHECKS PASSED")
