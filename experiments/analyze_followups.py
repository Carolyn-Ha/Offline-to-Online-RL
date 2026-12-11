#!/usr/bin/env python3
"""Compare existing 100-step pilot, lambda sweep and gradient gate runs."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('results/e2_5')
paths = []
for lam in ('0p01', '0p03', '0p1'):
    for method in ('fixed','support','hybrid'):
        paths.append((f'lambda={lam.replace("p", ".")}/{method}', root / 'lambda_sweep' / f'lambda_{lam}' / f'{method}_seed0_steps100_evaluations.csv'))
for method in ('no_kl', 'fixed', 'support', 'hybrid'):
    paths.append((f'original/{method}', root / 'online_pilot' / f'{method}_seed0_steps100_evaluations.csv'))
paths.append(('grad_gate/fixed',root / 'gradient_gate' / 'fixed_seed0_steps100_evaluations.csv'))

rows = []
for label, path in paths:
    if not path.exists():
        print('[MISSING]', label, path)
        continue
    df = pd.read_csv(path).sort_values('online_step')
    x = df.online_step.to_numpy(dtype=float)
    y = df.normalized_score.to_numpy(dtype=float)
    if len(x) < 2 or x[-1] <= x[0]:
        print('[INCOMPLETE]',label,len(x));continue
    rows.append(dict(run=label, initial=y[0], final=y[-1], early_drop=y.min()-y[0], auc_mean=np.trapz(y,x)/(x[-1]-x[0])))
if rows:
    print(pd.DataFrame(rows).round(3).to_string(index=False))
