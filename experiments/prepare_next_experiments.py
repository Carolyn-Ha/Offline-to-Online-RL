#!/usr/bin/env python3
"""Prepare non-overwriting E2.5-C lambda sweep and D gradient-aware prototype.
Run this once from ~/CORL; requires the existing B2-instrumented pilot.
"""
from pathlib import Path
import re
import sys

source = Path('experiments/e2_5_b_online_pilot.py')
if not source.is_file():
    raise SystemExit(f'Missing source: {source}. Run from ~/CORL.')
original = source.read_text()

# Expect the current implementation actually used in E2.5-B2.
checks = [
    'def guided_policy_loss(',
    'forward_kl(',
    'args.lambda_kl * (w * kl).mean()',
    'return total_loss',
    'online_pilot',
]
for check in checks:
    if check not in original:
        raise SystemExit(f'Source mismatch: missing {check!r}; original left unchanged.')

output_root_pattern = r'results/e2_5/online_pilot'
if original.count(output_root_pattern) != 1:
    raise SystemExit('Expected exactly one output root. Original left unchanged.')

out = Path('experiments/e2_5_followups')
out.mkdir(parents=True, exist_ok=True)

# Each lambda gets its OWN results folder; no existing pilot CSV is touched.
for lam in ('0.01', '0.03', '0.1'):
    slug = lam.replace('.', 'p')
    result_dir = f'results/e2_5/lambda_sweep/lambda_{slug}'
    content = original.replace(output_root_pattern, result_dir)
    target = out / f'online_lambda_{slug}.py'
    compile(content, str(target), 'exec')
    target.write_text(content)
    print('Wrote', target, '->', result_dir)

# Clone fixed-KL baseline and gate its KL component when SAME-BATCH RL-KL
# gradient cosine is negative. This is a training-time diagnostic ablation,
# not a validated reliability estimator and not state-specific adaptation.
gated = original.replace(output_root_pattern, 'results/e2_5/gradient_gate')
marker = '    if args.method == "no_kl":\n        total_loss = loss'
if gated.count(marker) != 1:
    raise SystemExit('Cannot uniquely locate no-KL / regularized branch. No gate file saved.')
block = '''    # E2.5-D experimental TRAINING-TIME global gradient gate.
    # Computes gradients without changing .grad. Do NOT detach base loss/KL.
    # Gate is deterministic on the current online mixed training minibatch.
    gate_factor = 1.0
    if args.method == "fixed":
        actor_params_gate = [p for p in self.actor.parameters() if p.requires_grad]
        kl_objective_gate = (w * kl).mean()
        grad_base_gate = torch.autograd.grad(
            loss, actor_params_gate, retain_graph=True, allow_unused=True
        )
        grad_kl_gate = torch.autograd.grad(
            kl_objective_gate, actor_params_gate,
            retain_graph=True, allow_unused=True
        )
        with torch.no_grad():
            dot_gate = 0.0
            base_sq_gate = 0.0
            kl_sq_gate = 0.0
            for gb, gk in zip(grad_base_gate, grad_kl_gate):
                if gb is not None:
                    base_sq_gate += float(gb.detach().square().sum())
                if gk is not None:
                    kl_sq_gate += float(gk.detach().square().sum())
                if gb is not None and gk is not None:
                    dot_gate += float((gb.detach() * gk.detach()).sum())
            denom_gate = (base_sq_gate * kl_sq_gate) ** 0.5
            cosine_gate = dot_gate / denom_gate if denom_gate > 1e-12 else float("nan")
            gate_factor = 0.25 if (denom_gate > 1e-12 and cosine_gate < 0.0) else 1.0
        if self.pilot_step == 1 or self.pilot_step % args.eval_freq == 0:
            print(
                f"[GATE] step={self.pilot_step} method=fixed "
                f"cosine={cosine_gate:.5f} gate={gate_factor:.2f} "
                f"effective_lambda={args.lambda_kl * gate_factor:.5f}",
                flush=True,
            )
        del grad_base_gate, grad_kl_gate

'''
gated = gated.replace(marker, block + marker)
gated = gated.replace(
    'args.lambda_kl * (w * kl).mean()',
    'args.lambda_kl * gate_factor * (w * kl).mean()'
)

gatepath = out / 'online_gradient_gate.py'
compile(gated, str(gatepath), 'exec')
gatepath.write_text(gated)
print('Wrote', gatepath, '-> results/e2_5/gradient_gate')
print('Prepared 3 lambda clones and a gated fixed-KL clone; existing source unchanged.')
