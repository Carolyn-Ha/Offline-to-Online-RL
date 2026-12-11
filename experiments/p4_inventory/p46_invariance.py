from pathlib import Path
import json
import numpy as np
import pandas as pd

src = Path(
    "experiments/p4_inventory/p46_utility.py"
)

source = src.read_text()

anchor = "\nprofiles = {"

assert source.count(anchor) == 1

prefix = source.split(anchor, 1)[0]

ns = {}

exec(compile(prefix, str(src), "exec"), ns)

S = ns["S"]
gamma = ns["gamma"]
demand = ns["demand"]
teacher = ns["teacher"]
student = ns["student"]
build_model = ns["build_model"]

base = ns["ctx"]["ns"]
C = float(base["C"])

inventory = np.arange(S)

# Confirm the policy structure.

np.testing.assert_allclose(
    teacher,
    base["base_stock"](8),
    atol=1e-12,
)

np.testing.assert_allclose(
    student,
    base["base_stock"](10),
    atol=1e-12,
)

active = np.any(
    np.abs(teacher-student)>1e-12,
    axis=1,
)

# Extract raw utility before standardization.

raw_source = prefix[
    prefix.index("def true_utility("):
]

old = "return score.reshape(2,S)"

assert raw_source.count(old) == 1

raw_source = raw_source.replace(
    old,
    "return benefit.reshape(2,S)",
    1,
)

raw_ns = ns.copy()

exec(raw_source, raw_ns)

raw_utility = raw_ns["true_utility"]

profiles = {
    "correct": (.75, 1.5),
    "compressed": (.90, 1.10),
    "regime_blind": (1., 1.),
    "reversed": (1.5, .75),
}

rows = []

for name, scales in profiles.items():

    local_T = []
    local_S = []
    local_cT = []
    local_cS = []

    for scale in scales:

        samples = np.floor(
            demand*scale+.5
        ).astype(int)

        T, R = build_model(samples)

        PT = np.einsum(
            "sa,san->sn", teacher, T
        )

        PS = np.einsum(
            "sa,san->sn", student, T
        )

        cT = np.sum(teacher*R, axis=1)
        cS = np.sum(student*R, axis=1)

        # At disagreement states, the next
        # inventory must not exceed level 10.

        np.testing.assert_allclose(
            PT[active, 11:],
            0.,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            PS[active, 11:],
            0.,
            atol=1e-12,
        )

        local_T.append(PT)
        local_S.append(PS)
        local_cT.append(cT)
        local_cS.append(cS)

    closed_form = np.stack([
        local_cS[z]-local_cT[z]
        + gamma*C*(
            local_T[z]@inventory
            - local_S[z]@inventory
        )
        for z in [0,1]
    ])

    for rho in [.5,.9,.98]:

        PS = np.block([
            [rho*local_S[0],
             (1-rho)*local_S[0]],
            [(1-rho)*local_S[1],
             rho*local_S[1]],
        ])

        cS = np.concatenate(local_cS)

        vs = np.linalg.solve(
            np.eye(2*S)-gamma*PS,
            cS,
        ).reshape(2,S)

        # V_S(z,i) + C*i must be constant
        # over i = 0,...,10.

        affine = (
            vs[:,:11]
            + C*inventory[None,:11]
        )

        affine_error = float(
            np.max(np.abs(
                affine-affine[:,[0]]
            ))
        )

        exact = raw_utility(rho, scales)

        utility_error = float(
            np.max(np.abs(
                exact-closed_form
            ))
        )

        assert affine_error < 1e-8
        assert utility_error < 1e-8

        rows.append({
            "profile": name,
            "persistence": rho,
            "affine_value_error": affine_error,
            "closed_form_utility_error":
                utility_error,
        })

        print(
            f"[PASS] {name}, rho={rho}, "
            f"affine_error={affine_error:.3e}, "
            f"utility_error={utility_error:.3e}",
            flush=True,
        )

results = pd.DataFrame(rows)

assert len(results) == 12

OUT = Path(
    "results/p4_inventory/p46_invariance_v1"
)

OUT.mkdir(parents=True, exist_ok=False)

results.to_csv(
    OUT/"summary.csv",
    index=False,
)

print("\n===== STRUCTURAL INVARIANCE =====")
print(results.to_string(index=False))

(OUT/"DONE.json").write_text(
    json.dumps({
        "rows": len(results),
        "student_level": 10,
        "teacher_level": 8,
        "policy_structure_verified": True,
        "affine_value_verified": True,
        "closed_form_verified": True,
        "max_affine_error": float(
            results.affine_value_error.max()
        ),
        "max_utility_error": float(
            results.closed_form_utility_error.max()
        ),
    }, indent=2)
)

print("\nALL P4.6-D CHECKS PASSED")
