from pathlib import Path
from functools import lru_cache
import json
import numpy as np
import pandas as pd

ROOT = Path("results/p4_inventory")
OUT = ROOT/"p47_ensemble_v1"

src = Path(
    "experiments/p4_inventory/p46_utility.py"
)

source = src.read_text()
anchor = "\nprofiles = {"

assert source.count(anchor)==1

ns = {}

exec(
    compile(
        source.split(anchor,1)[0],
        str(src),"exec"
    ),
    ns,
)

make_model = ns["make_model"]
posterior = ns["posterior"]
utility = ns["true_utility"]
dis = ns["dis"]

profiles = {
    "correct":(.75,1.5),
    "compressed":(.90,1.10),
    "regime_blind":(1.,1.),
    "reversed":(1.5,.75),
}

keys = [
    "true_rho",
    "family",
    "assumed_rho",
    "assumed_error",
    "utility_profile",
]

strength = pd.read_csv(
    ROOT/"p46_strength_v1/all_results.csv"
)

assert len(strength)==210

nominal = strength[
    strength.beta==16
].copy()

assert len(nominal)==30
assert not nominal.duplicated(keys).any()


@lru_cache(maxsize=None)
def get_post(rho,error):

    return posterior(
        make_model(rho,error)
    )


@lru_cache(maxsize=None)
def get_utility(rho,low,high):

    return utility(rho,(low,high))


def get_score(prho,error,urho,low,high):

    post,_ = get_post(prho,error)

    u = get_utility(urho,low,high)

    return np.sum(
        post*u[:,None,:],
        axis=0,
    )


def weights(mass):

    w = mass.sum(axis=0)*dis[None,:]

    assert w.sum()>0

    return w/w.sum()


def center(x,w):

    return x-np.sum(w*x)


def sd(x,w):

    return float(
        np.sqrt(np.sum(w*center(x,w)**2))
    )


def corr(x,y,w):

    x,y = center(x,w),center(y,w)

    den = np.sqrt(
        np.sum(w*x*x)*np.sum(w*y*y)
    )

    if den<1e-12:
        return np.nan

    return float(
        np.clip(
            np.sum(w*x*y)/den,-1.,1.
        )
    )


def summarize(scores,w):

    scores = np.asarray(scores)

    centered = np.asarray([
        center(x,w) for x in scores
    ])

    correlations,directions = [],[]

    for i in range(len(scores)):
        for j in range(i):

            correlations.append(
                corr(scores[i],scores[j],w)
            )

            directions.append(float(
                np.sum(
                    w*(
                        np.sign(centered[i])
                        ==np.sign(centered[j])
                    )
                )
            ))

    correlations = np.asarray(correlations)

    valid = correlations[
        np.isfinite(correlations)
    ]

    return {
        "ensemble_size":len(scores),

        "mean_pairwise_corr":
            float(valid.mean())
            if len(valid) else np.nan,

        "min_pairwise_corr":
            float(valid.min())
            if len(valid) else np.nan,

        "defined_corr_fraction":
            len(valid)/len(correlations),

        "mean_direction_agreement":
            float(np.mean(directions)),

        "centered_dispersion":
            float(np.sqrt(
                np.sum(w*centered.var(axis=0))
            )),

        "nominal_score_sd":
            sd(scores[0],w),

        "ensemble_mean_score_sd":
            sd(scores.mean(axis=0),w),
    }


rows = []

for r in nominal.itertuples(index=False):

    if r.family=="posterior":

        prho = float(r.assumed_rho)
        error = float(r.assumed_error)
        urho = float(r.true_rho)

        low,high = profiles["correct"]

    else:

        prho = float(r.true_rho)
        error = .25
        urho = float(r.assumed_rho)

        low,high = profiles[r.utility_profile]

    theta = (
        prho,error,urho,low,high
    )

    local = [theta]

    for delta in [-.08,.08]:

        local.append((
            float(np.clip(
                prho+delta,.5,.98
            )),
            error,urho,low,high,
        ))

    for delta in [-.10,.10]:

        local.extend([
            (
                prho,
                float(np.clip(
                    error+delta,.05,.95
                )),
                urho,low,high,
            ),
            (
                prho,error,urho,
                low+delta,high+delta,
            ),
            (
                prho,error,urho,
                low+delta,high-delta,
            ),
        ])

    local = list(dict.fromkeys(local))

    stress = list(dict.fromkeys(
        local+[
            (
                prho,1-error,
                urho,low,high,
            ),
            (
                prho,error,
                urho,high,low,
            ),
        ]
    ))

    nominal_score = get_score(*theta)

    _,mass = get_post(prho,error)

    w = weights(mass)

    # Evaluation-only reference.

    true_score = get_score(
        float(r.true_rho),.25,
        float(r.true_rho),.75,1.5,
    )

    _,true_mass = get_post(
        float(r.true_rho),.25
    )

    alignment = corr(
        nominal_score,
        true_score,
        weights(true_mass),
    )

    for name,params in [
        ("local",local),
        ("polarity_stress",stress),
    ]:

        scores = [
            get_score(*t)
            for t in params
        ]

        assert np.isfinite(scores).all()

        rows.append({
            **{
                k:getattr(r,k)
                for k in keys
            },
            "ensemble":name,
            **summarize(scores,w),
            "true_score_alignment":alignment,
            "beta16_saving_pct":
                r.saving_vs_fixed_pct,
            "harmful_beta16":
                bool(r.saving_vs_fixed_pct<0),
        })

    print(
        f"[PASS] rho={r.true_rho}, "
        f"family={r.family}, "
        f"error={r.assumed_error}, "
        f"profile={r.utility_profile}, "
        f"alignment={alignment:.6f}, "
        f"saving={r.saving_vs_fixed_pct:.6f}%",
        flush=True,
    )

results = pd.DataFrame(rows)

assert len(results)==60

assert not results.duplicated(
    keys+["ensemble"]
).any()

assert (
    results.centered_dispersion>=0
).all()

diagnostics = [
    "mean_pairwise_corr",
    "min_pairwise_corr",
    "mean_direction_agreement",
    "centered_dispersion",
    "nominal_score_sd",
    "ensemble_mean_score_sd",
]

for col in [
    "mean_pairwise_corr",
    "min_pairwise_corr",
    "true_score_alignment",
]:

    assert results[col].dropna().between(
        -1-1e-10,1+1e-10
    ).all()

summary = results.groupby([
    "ensemble",
    "harmful_beta16",
])[diagnostics+[
    "true_score_alignment",
    "beta16_saving_pct",
]].mean()

print("\n===== RELIABILITY BY OUTCOME =====")
print(summary.round(6).to_string())

correlations = []

for name,x in results.groupby("ensemble"):

    for metric in diagnostics:

        correlations.append({
            "ensemble":name,
            "metric":metric,
            "spearman_with_saving":
                x[metric].corr(
                    x.beta16_saving_pct,
                    method="spearman",
                ),
            "spearman_with_alignment":
                x[metric].corr(
                    x.true_score_alignment,
                    method="spearman",
                ),
        })

correlations = pd.DataFrame(correlations)

print("\n===== DIAGNOSTIC CORRELATIONS =====")
print(
    correlations.round(6)
    .to_string(index=False)
)

false_confidence = results[
    (results.ensemble=="local")
    & results.harmful_beta16
    & (results.mean_pairwise_corr>=.8)
]

print("\n===== HIGH AGREEMENT BUT HARMFUL =====")

print(
    false_confidence[[
        *keys,
        "mean_pairwise_corr",
        "true_score_alignment",
        "beta16_saving_pct",
    ]].round(6).to_string(index=False)
)

print(
    "\nHIGH-AGREEMENT HARMFUL CASES:",
    len(false_confidence),
    "/10"
)

OUT.mkdir(parents=True,exist_ok=False)

results.to_csv(
    OUT/"all_results.csv",index=False
)

summary.to_csv(
    OUT/"summary.csv"
)

correlations.to_csv(
    OUT/"diagnostic_correlations.csv",
    index=False,
)

false_confidence.to_csv(
    OUT/"false_confidence.csv",
    index=False,
)

(OUT/"DONE.json").write_text(
    json.dumps({
        "rows":len(results),
        "scenarios":30,
        "ensemble_types":[
            "local","polarity_stress"
        ],
        "true_score_used_for_evaluation_only":
            True,
        "confidence_threshold":.8,
        "independent_validation":False,
        "algorithm_trained":False,
    },indent=2)
)

print("\nALL P4.7-B CHECKS PASSED")
