# When Should an Agent Trust Its Offline Self?

### Separating Familiarity, Decision Utility, Allocation Opportunity, and Statistical Certifiability

Carolyn Ha  
Yale University  
S&DS 6190: Sequential Decision Making  
Fall 2026

## Overview

This project investigates when offline teacher guidance
is beneficial during offline-to-online reinforcement learning.

The study combines controlled experiments on D4RL Hopper
using Cal-QL with decision-theoretic analyses in finite
inventory environments calibrated to M5 retail sales data.

## Main Findings

1. Familiarity is not decision utility.
2. Critic-estimated utility need not agree with realized utility.
3. Guidance strength and allocation are distinct.
4. Accurate utility does not guarantee feasible improvement.
5. Candidate quality and statistical certifiability are distinct.
6. Slack-aware policy mixtures improve average certified
   performance in the tested inventory environments.

## Repository Structure

| Directory | Description |
| --- | --- |
| algorithms/ | CORL reinforcement learning implementations |
| configs/ | Experimental configurations |
| experiments/ | Research experiment implementations |
| results/ | Experimental results and statistical analyses |
| figures/ | Original research figures |
| report_figures_final/ | Final manuscript figures |
| rl_report_figures/ | Visualization scripts and input summaries |
| reproducibility/ | Environment and provenance information |
| requirements/ | Software dependencies |

## Reproducibility

Experiments were conducted on the Yale Bouchet computing
cluster using CPU and GPU resources.

Raw datasets, model checkpoints, large intermediate artifacts,
and runtime logs are excluded from this repository and
maintained in a separate research backup.

## Limitations

The Hopper experiments use a shared offline teacher checkpoint.
The inventory experiments are controlled mechanism studies,
not estimates of realized commercial inventory savings.
Statistical certification does not guarantee finite-sample safety.

## Acknowledgments

This project builds upon CORL and Cal-QL.

Original CORL repository:
https://github.com/corl-team/CORL

The upstream README and license are preserved.

## AI Disclosure

ChatGPT was used to assist with experimental design,
implementation, debugging, mathematical formulation,
statistical analysis, visualization, and manuscript preparation.
The author executed the experiments and reviewed the results.
