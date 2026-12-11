# E2.5-C and E2.5-D experimental followups

Run from `~/CORL` on Bouchet. **Do not overwrite your original pilot script.**

1. Place `prepare_next_experiments.py` in `experiments/`, and the four `run_*.sh` and `analyze_followups.py` in `experiments/`.
2. `python experiments/prepare_next_experiments.py` (creates scripts in `experiments/e2_5_followups/`, checks source anchors).
3. `python -m py_compile experiments/e2_5_followups/*.py`.
4. First try `sbatch experiments/run_gradient_gate_smoke.sh` and verify `[GATE]` and `[DONE]` in stdout and `COMPLETED 0:0` in `sacct`.
5. If smoke passes, submit `sbatch experiments/run_gradient_gate_100.sh` and `sbatch experiments/run_lambda_sweep.sh` subject to your Slurm job count quota.
6. `python experiments/analyze_followups.py` when runs are complete.

## Conditions
- Hopper-medium-v2; seed 0; 60k pretrained checkpoint; 100 online steps; replay 128+128; 5 eval episodes at steps 0, 25, 50, 75, 100.
- C: lambda 0.01, 0.03, 0.1 x fixed, support, hybrid. Original no_kl already exists as shared control.
- D: global gate on fixed KL; gradient cosine between RL actor loss and weighted KL loss; if negative, effective lambda=0.25*lambda else full lambda. This is a hypothesis test, not a proven algorithm.
- Training-time gate uses a gradient of the current training minibatch and retains computation graphs; compute overhead increases.
- Scripts are generated from the CURRENT B2 pilot script; your local version may differ. The generator fails fast on mismatched anchors and never alters the original.
- Results C: `results/e2_5/lambda_sweep/lambda_0p01`, `lambda_0p03`, `lambda_0p1`. Results D: `results/e2_5/gradient_gate`. Neither writes to original results/e2_5/online_pilot.
- `[B2]` lines cloned from the existing script may continue to show *ungated* gradient norms / nominal lambda; use `[GATE]` for actual effective lambda in D.
- Before treating results as evidence, check original-vs-clone reproducibility, eval seed, and mixed replay ordering; 100-step seed-0 comparisons are exploratory only.
