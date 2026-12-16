# genSecSysId: regionally certified dynamic recurrent networks

[![Tests](https://github.com/Dany-L/genSecSysId/actions/workflows/tests.yml/badge.svg)](https://github.com/Dany-L/genSecSysId/actions/workflows/tests.yml)

Identification of nonlinear systems with dynamic recurrent networks (DRN) in Lur'e form that
carry a regional stability certificate, plus the baselines they are compared against. The
`sysid` package (PyTorch, MLflow tracking) is at the top level of this repository; `matlab/`
holds complementary MATLAB scripts and `references.bib` the literature.

## Model and certificate

```
x_{k+1} = A x_k + B u_k + B2 w_k,    y_k = C x_k,    w_k = dzn(C2 x_k + D21 u_k)
```

A regional certificate (Theorem 1, Lyapunov function V(x) = xᵀXx) states: the ellipsoid
E = {x : xᵀXx ≤ 1} is forward invariant for inputs ‖u_k‖² ≤ s²(1 − α² x_kᵀXx_k), and the
outputs stay in {Cx : x ∈ E}. Every model reports its certificate in this form
(`model.certificate()` → `sysid.models.Certificate` with `X, H, s, alpha`): the direct
parametrization has X = I (E is the unit ball), the interior-point model X = P⁻¹/s².

| arm | config | training |
|---|---|---|
| regional, direct parametrization | `model.certificate: regional`, `train.method: direct` | (A, B, B2, C2, D21) = Γ(θ̂) satisfies the certificate for every θ̂ (X = I); plain Adam; ESN initialization, or the interior-point initialization mapped through Γ⁻¹ (`init.method: identity`); post-training MaxS |
| regional, interior point | `model.certificate: regional`, `train.method: interior_point` | free matrices and certificate variables (P, L, Λ, s, α); log-det barrier, repair / rollback, MaxS when the data breaches the input condition; identity initialization with the D21 bootstrap, or the ESN start of the direct method (`init.method: esn`); post-training MaxS |
| global (baseline) | `model.certificate: global` | H = 0, the standard sector condition; either method |
| unconstrained | `model.certificate: none` | free matrices, plain Adam |
| LSTM | `model.type: lstm` | plain Adam |
| S4D (deep diagonal state-space model) | `model.type: ssm`, options `model.ssm.*` | plain Adam |
| C-REN (contracting REN, globally stable) | `model.type: ren`, options `model.ren.*` | plain Adam, contracting for every parameter value; needs numba |

The interior-point method is the algorithm of the best regional Duffing model so far
(run `3915a97b4fcd4c91a8101da09ccba3ce`, duffing-soft-12); `configs/duffing_interior_point.yaml`
reproduces its setup and `tests/test_interior_point.py` pins the implementation to the one
that trained it.

**Identity initialization of the direct parametrization.** `init.method: identity` with
`train.method: direct` starts from the interior-point initialization: the same identity
draw (same seed, same matrices) and D21 bootstrap, then a certificate at
`init.identity.direct_s_fraction` (0.9) of the largest s. The state is transformed so that
this certificate has X = I, and θ̂ = Γ⁻¹(A, B, B2, C2, D21) (`sysid.models.parametrization.gamma_inverse`;
Γ is surjective, not injective, so this is one preimage). The fraction keeps the start away
from the boundary, where z = h/√(1 − ‖h‖²) blows up. The identity A has ρ(A) close to 1, so
it needs `model.alpha.init: 0.9999` as the interior-point config.

**ESN start of the interior-point method.** The barrier needs a feasible start, and for nx ≥ 3
the identity draw is usually unstable. `init.method: esn` with `train.method: interior_point`
takes the start of the direct method instead: the same matrices for the same seed, with the
certificate of Γ rewritten as (P, L, Λ, s). Both methods then start from the same model.

**Post-processing.** Training ends with *a* certificate, not necessarily the largest one for
the trained matrices: the barrier only ever pushes s down, and the direct parametrization
ties the certificate to X = I and the trained s. After training, both regional arms solve
MaxS (`sysid.training.maximize_certificate`): the matrices (A, B, B2, C2, D21) and α stay
fixed, and s is maximized over the certificate variables (X, Λ, H). The predictions do not
change. The interior-point model writes the result into (P, L, Λ, s); the direct model
stores it next to θ̂ (in `model.pt`) and reports it instead of the X = I certificate if it is
larger. For the direct model this matters: the 500-epoch run of `configs/duffing_direct.yaml`
goes from s = 8.4 to 40.0 (σ_U 0.74 → 3.5). If the matrices satisfy the global sector
condition, s is unbounded and MaxS stops at the solver's bound 1/√1e-6 ≈ 1000 (logged as a
warning).

## Objective

```
min  L_conv + w_div · L_div + penalty
```

- `L_conv`: MSE on converging trajectories after `data.washout` steps (x0 unknown, rollout from 0).
- `L_div`: loss on the diverging trajectories (`<split>_div/`, x0 = 0, no washout);
  `data.diverging_loss: relative` (Σ‖ŷ−y‖²/Σ‖y‖² per trajectory) or `mse`;
  `data.diverging_steps: joint` (a diverging minibatch in every step) or `separate` (one step
  per diverging minibatch after the converging pass).
- `penalty`: direct parametrization: `regularization` (size of the admissible input set and of
  the output set, `ν pen(size)`); interior point: `w Σ −log det(LMI)` with `w` decayed at
  every learning-rate drop.

`train.monitor` (`conv` or `total`) picks the validation quantity for the learning-rate
schedule and the best checkpoint.

ReDo (direct parametrization, off by default): a dead-zone channel that stays in the dead band
on the training data has zero output and zero gradient. With `train.redo_dormant_frac: 1.0`
these channels get new input weights and zero output weights every `train.redo_every` epochs;
the output on the training data and the certificate are kept (`sysid.training.redo`).

## Usage

```bash
pip install -e ".[dev]"            # cvxpy; the interior-point SDPs also need MOSEK (pip install mosek)
python scripts/train.py --config configs/duffing_interior_point.yaml
python scripts/train.py --config configs/duffing_direct.yaml --set model.nx=4 train.lr=1e-3
python scripts/evaluate.py --run-id <id> [--tracking-uri <uri>] [--data <folder>]
python scripts/sweep.py --sweep-config configs/sweep_duffing.yaml [--task-id i]
bash slurm/submit_sweep.sh configs/sweep_duffing.yaml
pytest
```

`train.py` trains, saves `model.pt`, `config.yaml`, `results.json` to `output_dir/<run id>/`
and evaluates on `<data.path>/test` (and on the `ood` sibling folder if it exists), all in
one MLflow run. `evaluate.py` evaluates an existing run, also one trained before this
package merged with `regstab` (`sysid.legacy` converts the old checkpoints). Runs whose
certificate was not post-processed (pre-merge interior-point runs, direct runs from before the
post-processing) get MaxS first. Unknown config keys are errors; keys that were removed
(`evaluation.true_dynamics`) are dropped when an older run is loaded.

## What is logged to MLflow

Tags: `arm` (`regional-ip`, `regional-direct`, `global-ip`, `global-direct`, `none`, `lstm`, `ssm`),
`model.type`, `model.certificate`, `train.method`, plus the sweep tags. Params: the config
entries that matter for the arm and `model.trainable_parameters` (the full config is the
`config.yaml` artifact).

Per epoch (step 0 = before training for `val/*`):

| metric | meaning |
|---|---|
| `train/loss`, `train/loss_div`, `train/lr` | converging / diverging training loss, learning rate |
| `train/size_penalty` | direct parametrization with size regularization |
| `val/loss`, `val/loss_div`, `val/loss_div_rel`, `val/monitor` | validation (full trajectories); `monitor` picks the LR schedule and the best checkpoint |
| `ip/barrier`, `ip/barrier_weight`, `ip/rollbacks`, `ip/repairs`, `ip/max_s_solves`, `ip/sdp_time`, `ip/input_margin` | interior point: weighted barrier, its weight, rollbacks this epoch, repairs, MaxS solves and seconds in SDPs so far, max cₖ on the training data (> 0 triggers MaxS) |

End of training: `fit/{best_epoch, epochs, train_time, epoch_time, skipped_steps}`, for the
interior point `fit/{rollbacks, repairs, sdp_time}`, and for both regional arms `fit/s_trained` (s before the
post-training MaxS; `certificate/s` is the one after it) and `fit/s_gain` (s after / s
before: 1 if the trained certificate was already the largest one MaxS finds). With ReDo
`fit/redo_{redrawn, failed}` (channels, summed over the checks) and `fit/redo_dormant_share`
(last check, −1: never checked).

Evaluation (`<cat>` = `id` or `ood`):

| metric | meaning |
|---|---|
| `<cat>/{conv,div,overall}/{rmse,nrmse}` | accuracy in physical units (NRMSE: / std of the training outputs) |
| `<cat>/{conv,div}/{n_traj,n_diverged,n_converged}` | each test input, then `evaluation.padding` zero-input steps: diverged if ‖x_N‖ > `evaluation.eps` (the output for the LSTM) |
| `<cat>/stability_agreement` | fraction of test trajectories whose behaviour (converge / diverge) the model reproduces |
| `<cat>/{conv,div}/n_inadmissible`, `<cat>/conv/{input,output}_coverage` | regional certificate: trajectories whose input left the admissible set, admissible fraction of steps, measured outputs inside {Cx : x ∈ E} |
| `certificate/{s,alpha,sigma_u,y_bar,sigma_over_umax,ybar_over_ymax}` | the final certificate (after the post-training MaxS), absolute and relative to the test data |
| `rv/input/critical_factor` | smallest amplification of the test inputs at which a trajectory diverges |
| `rv/cert_input/critical_factor`, `rv/cert_state/critical_factor` | the same with the certificate as reference: input peak = factor · σ_U, or x0 at factor × the boundary of E. Up to 1 nothing can diverge, so a value near 1 means a tight certificate |
| `rv/*/stable_up_to` | largest factor below which nothing diverged (the largest tested if nothing did), always present so runs can be sorted |

Artifacts: `model.pt`, `config.yaml`, `results.json` (per-epoch history) and, under
`evaluation/<cat>/` (png, and tex with tikzplotlib):

| figure | content |
|---|---|
| `test_trajectories/predictions_{conv,div}` | test trajectory 0 (always) and four random others: measured vs predicted output (±ȳ), and the input |
| `test_trajectories/phase_plane_{conv,div}` | every test trajectory in the state space, driven by its input and then zero input; green/red: the model converges/diverges (the counts of `n_diverged`) |
| `test_trajectories/outputs_zero_input_tail` | outputs of five converging and five diverging test inputs followed by zero input |
| `initial_states/phase_plane` (`id`) | random initial states, zero input; green/red: the model converges/diverges |
| `violation/sweeps` (`id`) | diverged fraction over the violation factor, one panel per sweep |

`evaluation.json` holds the metrics and the diverged fraction per factor of every sweep.

Runs of the pre-merge pipeline used other names (`id/conv/eval_nrmse`, …);
`sysid.reporting.keys` maps them, so the paper tables can mix old and new runs.

## Layout

| path | content |
|---|---|
| `src/sysid/config.py` | dataclass config with strict keys |
| `src/sysid/data/` | CSV folders, normalization, windows, padding; benchmark preparation |
| `src/sysid/models/` | `drn.py` (rollout, `FreeDRN`, `DirectDRN`, `Certificate`), `parametrization.py` (Γ), `lmi.py` (`LmiDRN`), `lstm.py`, `ssm.py` (`S4D`) |
| `src/sysid/optimization/sdp.py` | MaxS, bootstrap and feasibility SDPs |
| `src/sysid/training/` | shared loop (`trainer.py`), `interior_point.py`, initialization, run pipeline |
| `src/sysid/evaluation/` | accuracy, divergence counts and sweeps (`stability.py`), figures, report |
| `src/sysid/legacy.py`, `runs.py` | loading runs from MLflow, including pre-merge ones |
| `src/sysid/reporting/` | LaTeX tables for the paper |
| `scripts/` | `train`, `evaluate`, `sweep`, dataset generators and preparation, table generators |
| `configs/` | experiment configs (`duffing_interior_point.yaml` = the reference regional model) |
| `tests/` | unit and regression tests (`resources/`: fixtures from the pre-merge code) |
| `notebooks/` | comparison (`compare_run_ids.ipynb`), dataset and analysis notebooks |
| `slurm/` | `train.sbatch`, `sweep.sbatch`, `submit_sweep.sh` |
| `results/` | tables and figures for the paper |
| `matlab/` | MATLAB scripts: simulation, data generation, analysis |
| `references.bib` | literature |

## Development

> **Note**: This project was developed with assistance from GitHub Copilot and Claude (Anthropic) AI coding assistants for architecture design, implementation, and documentation. The constrained RNN models that are based on Lur'e type systems where implemented by the author. This includes the LMIs that are used to verify feasibility of the learned parameters.

## License

See LICENSE file.
