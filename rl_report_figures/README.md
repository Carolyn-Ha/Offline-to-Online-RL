# S&DS 6190 — Final report figure kit

For **When Should an Agent Trust Its Offline Self?** (Carolyn Ha). This kit supplements the 30-page pre-follow-up manuscript and the 55-page Notion export. It does not rerun RL training or the inventory simulator.

## Run on Bouchet (preferred)

1. Upload `rl_report_figures.zip` to `$HOME/CORL` using VS Code's file explorer (Upload) or Open OnDemand's Files interface. In a CPU terminal:

```bash
cd "$HOME/CORL"
unzip -n rl_report_figures.zip
module load miniconda/26.9.4
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate corl-legacy
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c 'import numpy,pandas,matplotlib; print(numpy.__version__, pandas.__version__, matplotlib.__version__)'
python rl_report_figures/make_figures.py --root "$HOME/CORL" --out "$HOME/CORL/report_figures_final"
```

Use Python >=3.9, numpy, pandas and matplotlib (>=3.5 recommended). If matplotlib is missing, install it into a separate compatible analysis environment or use the cluster's existing analysis environment; no need to modify the training environment just to plot.

The script reads the precise existing C3, F3-D and F3-E analysis CSVs (timestamped paths in the `raw` mapping near the top). For earlier experiments, the kit deliberately uses the **logged aggregate summaries** in `data/`, not reconstructed individual runs. This is also the case for F3-C. Edit those inputs only after cross-checking the raw cluster files. Missing required cluster files raise an error; the script never silently falls back. The F3-D optional follow-up figure (app11) uses the existing paired decomposition table to compute a new descriptive scenario bootstrap, not a new simulation. No cluster-side execution was available when creating this kit; exact paths/schema are based on the supplied scripts and completed analysis logs.

To regenerate the included previews from the supplied summaries only (works on a local machine too):

```bash
python rl_report_figures/make_figures.py --snapshot --out ./report_figures_preview
```

Each figure is produced as a vector PDF and 300-dpi PNG. The output includes `plot_data/` (actual inputs used), `input_manifest.json` (source category, path, SHA-256) and an additional bootstrap CSV in cluster mode. Use the cluster-generated PDFs for submission wherever possible. The included `preview/` figures use the printed aggregate values, with their original rounding. No unreported run-level data or error bars were synthesized.

## Recommended manuscript structure

Do not append all 16 figures to the main text. Maintain the existing mathematical framework and retain the original 10k AUC/final-return table and the original exact inventory mechanism controls. Select these six new figures for the main text (order by argument, not filename):

| Figure ID | Section | Main scientific finding |
|---|---|---|
| main01 | Continuous control: estimator audit | Better synthetic perturbation discrimination does not translate into better CVAE-guided online learning. |
| main03 | Continuous control: independent utility audit | Learned-critic rankings disagree with independent simulator action utility, including a replicated late-episode subgroup. |
| main02 | Continuous control: realized-strength matched updates | Fixed vs no KL +7.462; support and advantage vs fixed -1.656/-1.477; neither reliably beats its matched shuffled control. |
| main04 | Inventory: opportunity and information | Original stationary/regime comparison plus new observation-quality stress test. Panel A can replace the original Table 2 rather than repeat it. |
| main05 | Inventory: finite-sample certification | Budget certification dominates the F3-C loss; in F3-D utility quality and certified performance differ. |
| main06 | Inventory: slack-aware policy mixtures | At n=2048, saving 1.6397% -> 2.0015%; at n=128 fallback 63.89% -> 26.39%. Matched-discrete comparison isolates expansion of the certifiable policy class under the same bounds. |

If page-limited, prioritize main02, main05, main06, keep original Table 1/2, and move main01/main03/main04 to appendices. A compact 4–6-figure main text is preferable to an experimental chronology.

## Appendix figures and evidence

| ID | Experiment | Purpose |
|---|---|---|
| app01 | P3.5-C-C3 | All 12 checkpoint × horizon cells for all six paired comparisons. Common symmetric color scale; point estimates only. |
| app02 | P3.4-B | Temporal schedule AUC; equal nominal budgets do not equal realized penalties. |
| app03 | P2.6-C | Warm-up × KL interaction reverses across two seeds. Do not call warm-up a consistently positive interaction. |
| app04 | P4.5-A, P4.4-A/B | History benefit across 10 selected SKUs and replenishment-delay sensitivity. |
| app05 | P4.7-F2-B, P4.7-C2 | Empirical calibration sample efficiency and common random numbers. Only logged endpoints of the sampling comparison are displayed. |
| app06 | P4.7-F3-E | 24 matched-discrete contrasts (4 distinct utility conditions × 2 families × 3 sample sizes); correct/assumed duplicates excluded visually. |
| app07 | P4.7-F3-E | Two shared true budget violation configurations, not six independent failures; zero observed harmful selections. |
| app08 | P3.5-B3 | Stage-level and batch-level selection vs fixed on held-out seeds. |
| app09 | P4.7-F3-D, P4.6-C | Signed utility/certification losses; selectivity can amplify gains and losses. |
| app10 | P3.5-C-C2 | Realized gradient-norm matching accuracy and tolerances. |
| app11 (cluster only) | P4.7-F3-D | New exploratory 20,000-replicate scenario-block bootstrap for utility-induced and final certified losses vs correct. Requires actual saved paired_loss_decomposition.csv; not included as a preview. |

## Numerical and inferential guardrails

- Keep original 42 long online runs separate from P1.4 (9 runs), P3.4 (18 schedules) and restored-checkpoint actor-update evaluations. Do not add or pool their episode counts as independent training runs. Original 10k AUC is time-normalized return-AUC, not ROC-AUC.
- P1.4 uses reference-trajectory calibrated constant guidance, not exact realized gradient matching. Only P3.5-C-C2 matches per-update realized regularizer gradient norm to the fixed trajectory; Adam displacement and total actor gradient direction are not matched. C3 uses one source training trajectory, overlapping replay sequences, frozen critics, 16 validation and 16 test evaluation seeds. Its intervals are conditional on those fixed trajectories, pointwise and not multiplicity-adjusted. The 11,520 episodes are not independent learning replications.
- The P3.3-E4/E4-B subgroup is at checkpoint 1000, elapsed episode step 240; E5 uses fresh episode seeds with the retained original counterfactual protocol. Different continuation protocols are not interchangeable estimands. P3.3-F3 found no positive adaptive-control interval excluding zero among 24 contrasts; at checkpoint 1000 critic-return sign agreement fell to 17.8%. This supports a diagnostic, not a universal claim of critic bias.
- P4.1 observation-error probabilities are not fully specified in the logged measured results. Figure main04 therefore uses ordered levels; recover the actual probabilities from the cluster's P4.1 config before labeling numerical rates. The original Table 2 and P4.1 panels represent different designs, not a paired comparison.
- P4.6-D already gives a structural explanation for the near-invariance of latent-state utility to regime persistence in this immediate-replenishment base-stock model (12 configurations; maximum error ~6.82e-13). F3-E confirms a max utility difference 7.04e-13. Correct and Assumed are effectively duplicate conditions; rank correlations can be misleading under numerical ties. Do not describe this as substantive utility corruption or treat duplicate results as independent evidence. Persistence still matters for regime inference.
- F3-C/F3-D/F3-E use different random streams and, in F3-E, new utility-noise draws per replicate. Compare within each experiment; do not subtract an F3-C baseline from an F3-E policy result. F3-D's noise-related apparent improvement is descriptive until paired uncertainty is assessed; do not recommend adding noise.
- F3-E uses expected trajectory-level randomized adoption, not statewise mixture or per-episode/pathwise feasibility. The validation criterion optimizes paired estimated gain subject to approximate one-sided t bounds, with family-level Bonferroni across six nonbaseline candidates and one baseline-usage bound. Use matched discrete as the mechanistic control; original joint as the practical baseline. All 60 logged mean contrasts are positive but include duplicated Correct/Assumed, overlapping samples, and two references. The scenario bootstrap is an exploratory resampling of the fixed synthetic grid; it is not population-level or multiplicity-adjusted inference.
- Two true expected budget violations per nonuniform method (2/2160), both shared with the discrete baselines. No observed true harmful selections. Zero additional observed violations does NOT prove safety equivalence or finite-sample coverage. Test-estimated violations may occur even when the exact true expected constraint holds. Retain failure records.
- Exact-model oracle information is evaluation-only in the final F3-E selection procedure, conditional on the supplied candidate score/model. The Correct utility arm is an oracle-signal control, not a fully model-free deployable policy. The randomized mixture expands the restricted policy class, so its oracle is different from the discrete oracle. Hopper gradient regularization and inventory action/policy mixing are distinct; no slack-aware Hopper implementation was evaluated.

## Slack-aware certification derivation (add to methods or Appendix A)

Avoid reusing the manuscript's discount symbol gamma for mixture probability. Let `eta` be the probability of committing to candidate policy beta for an entire trajectory, otherwise use uniform pi0. Let `tau=0.01`, `E_beta=U_beta-(1+tau)U_0`, `G_beta=L_0-L_beta`. Then expected mixture gain is `eta G_beta`, and expected budget excess is `eta E_beta-(1-eta)tau U_0`. On the joint confidence event, `E_mix <= eta UCB(E_beta) - (1-eta)tau LCB(U_0)`. For a positive candidate-gain LCB, full adoption is feasible under the bound if UCB(E_beta)<=0. If UCB(E_beta)>0 and baseline usage lower bound is positive, the largest certified eta is `tau LCB(U_0)/(UCB(E_beta)+tau LCB(U_0))`; otherwise fall back to zero. Select beta using validation-only estimated mixture gain; evaluate frozen decisions on independent test trajectories and exact model. The implementation uses conditional expectations of trajectory mixtures for test metrics (no extra coin-flip variance). This is a sufficient certificate conditional on the bounds, not a finite-sample guarantee of their coverage. The construction is an elementary mixture argument, not a claimed new general theorem or a state-of-the-art RL algorithm.

## Source map

- Original PDF: pp. 4–7 (Tables 1–2, Figures 1–2), pp. 12–13 (Table 5 and CVAE diagnostics), Appendix D (Figures 9–10), Appendix E (scope and hypotheses). Original figures remain valid for their original experiments.
- Notion export: P1.4 p.10; P2.6-C pp.16–17; P3.3-E1/E4/E4-B/E5 pp.19–22; P3.3-F3 pp.23–24; P3.4-B pp.25–26; P3.5-B3 pp.29–30; P3.5-C-C3 pp.34–35; P4.1/2 pp.36–37; P4.4–5 pp.38–39; P4.6-C/D pp.41–42; P4.7-C2 pp.44–45; P4.7-F2-B pp.46–47; P4.7-F3-C pp.50–52; P4.7-F3-D p.53; P4.7-F3-E pp.54–55.
- Full aggregate C3/F3-D/F3-E: supplied Dec 10 terminal logs, exact output paths encoded in the script. Preview tables are parsed from these logged summaries. F3-C empirical feasibility loss and component values come from the recorded decomposition results (including the previous experiment ledger); no nominal unrestricted loss was imputed.
- `captions.tex` contains insertion-ready example figure environments. Adjust figure paths and numbering to your Overleaf structure; do not insert blindly if the original paper has overlapping graphics. Use `graphicx` and `\graphicspath{{report_figures_final/}}` or upload only selected PDFs into the project.

## Suggested final paper claims

1. **Familiarity is not utility:** a stronger estimator on a synthetic discrimination task does not consistently improve decision relevance or actual online return.
2. **Strength is not allocation:** fixed guidance benefits the tested Hopper branches, while state-dependent weighting does not demonstrate a reliable advantage over matched controls even after raw gradient-norm matching.
3. **Utility is not opportunity:** structural invariance limits achievable gains, whereas contextual heterogeneity and usable observations make allocation valuable.
4. **Candidate quality is not certifiability:** empirical finite-sample feasibility certification can be the main economic bottleneck.
5. **Partial adoption can recover certified opportunity:** in a complementary inventory simulator, continuous trajectory mixtures improve mean savings over discrete controls under the same expected-budget tolerance, with the observed failures explicitly reported.
