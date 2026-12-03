# DopplerLab batch 2 review and batch 3 plan

## What actually happened

The completed supplied histories and val_metrics.json files agree:

| Model | Validation ADE (m) | Validation FDE (m) | Selected epoch | Deployable? |
|---|---:|---:|---:|---|
| p0 + time prior | 10.5366 | 15.9045 | 18 | No, diagnostic control |
| Range/radial-speed oracle | 3.4225 | 7.4305 | 25 | No, ground-truth cues |
| Frozen audio residual | 4.9634 | 8.5085 | 25 | Yes, but misses both targets |

Model selection uses ADE/2 + FDE/6, not ADE alone. Oracle ADE was slightly lower at epoch 22 (3.4014) but its FDE was worse (7.8807).

All three runs used 25 epochs and 20,850 optimizer steps. Real checkpoint integration was exercised locally, despite stale text at the top of ITERATION_STATE.md saying it had not yet been verified. Earlier 32-clip overfit runs passed eventually after multiple stages at C=16/width=256. The source files in feedback batch 2 match the supplied first implementation byte-for-byte. No research final-test evaluation is recorded in this feedback. The original historical test was used for development before this campaign.

The supplied event durations for eight training runs total 9,098.98 seconds, about 2.53 hours. This is a sum of recorded training durations, not a full wall-clock accounting including idle time and diagnostics. Eight of the initial twelve training runs were used; at most four remain. Do not silently reset either budget.

## Corrections to the previous interpretation

1. **The oracle is not an accuracy floor.** Its last selected epoch is the final epoch, its train ADE is 3.3108 m, and its late train/validation errors were still improving. A finite trained network that misses the goal does not establish non-identifiability. The old oracle reconstructs Cartesian coordinates from radial inputs; it does not enforce exact radius structurally.
2. **Radial-axis position error is not radius error.** The oracle's 1.4769 m radial_mae_m projects p_pred - p_true onto the true radial unit vector. It can be nonzero even when both points have identical radius, due to an angular difference. Measure mean abs(||p_pred|| - ||p_true||) separately before attributing error to range estimation.
3. **New validation results cannot be ranked against old test results.** Saying 4.9634/8.5085 is worse than a historical test score is not a valid experiment comparison. Evaluate raw direct, anchored direct, and calibrated/smoothed alternatives on the SAME validation examples.
4. **833 validation clips come from only TWO source hashes.** Their sample count does not imply 833 independent acoustic sources. Source-level uncertainty and variation are critical; a two-group bootstrap is too weak to justify broad source-generalization claims.
5. **The ideal counterfactual summary is not an irreducible FDE bound.** The log reports 12.23 m as the mean ideal equal-pair FDE half-separation, but only 15/833 constructed alternatives pass even the broad speed/acceleration filter. Actual generator support and source directivity were not established. Neither the all-pairs mean nor the 15 filtered cases proves an error floor on this dataset.
6. **The residual parameterization can retain the wrong errors.** The first implementation forces p0 by subtracting direct(0) from the entire trajectory; that can spread an unreliable first-frame offset throughout the clip. It also outputs noisy direct(t) + a smooth correction, so the full result can retain high-frequency direct-head errors even if the ground-truth path is well fit by a small spline. That was a design risk in the code I supplied; batch 3 measures it explicitly rather than assuming it caused the observed errors.

## Source breakdown recomputed from the 833 per-clip validation records

| Source hash prefix | Clips | Prior ADE/FDE | Oracle ADE/FDE | Residual ADE/FDE |
|---|---:|---:|---:|---:|
| 7f5d9ccc4bf6 | 416 | 10.4020 / 15.6860 | 3.3891 / 7.3326 | 5.7177 / 9.3966 |
| cb588e062ff1 | 417 | 10.6708 / 16.1224 | 3.4559 / 7.5282 | 4.2108 / 7.6225 |

The large residual source gap, absent from the oracle to the same extent, makes acoustic source generalization a serious hypothesis. It does not prove that this is the sole cause. Frozen encoder features, motion distributions by source and finite model training can all contribute.

## What this patch changes

- New `batch3_audit.py`: matched validation-only baseline and oracle diagnostics, per-source results, and prediction arrays.
- New `structured.py`: hard-range polar oracle and smooth continuous residual decoder with temporally localized control queries.
- Updated `runtime.py` and `train.py`: wire the two new kinds, mark polar_oracle diagnostic-only, and add source-group metrics to newly saved validation result files.
- New `batch3_feedback.py`: explicitly include audit files omitted by the first feedback selection.
- Guarded installer: verifies the exact feedback version of modified files, saves backups, refuses unexpected changes, and leaves all old weights/logs intact.
- New unit and stub-encoder end-to-end tests. Existing checkpoint kinds remain supported.

### Exact-radius oracle

Represent p(t) = r_true(t) [cos(theta(t)), sin(theta(t))], with theta(0) fixed by known p0, and angular trajectory represented by a cubic spline. Velocity is v_r_true e_r + r_true theta_dot e_t. This structurally preserves exact range/radial speed, including in evaluation. It must never be used for deployment or final test; it receives privileged labels.

Control queries contain explicit time features and a soft local attention bias. This avoids requiring almost-identical learned query vectors to discover their temporal roles from scratch.

A physical-range constraint can worsen a point-estimate ADE in a multimodal problem: an unconstrained conditional mean/median can lie inside the circle. Therefore compare both oracles, their angle/range errors and optimization curves. Exact-radius output is a diagnostic of angular inference, not a universal lower-bound estimator.

### Smooth residual model

First fit a full spline to direct-position predictions with known p0 as a hard constraint. Fit using the entire trajectory and quadrature weights, not a constant correction from one initial sample. Then predict residual control coefficients from audio states, the fitted direct path, integrated path, p0 and time. The resulting full trajectory is a spline with analytic derivative, so inherited direct-head jitter can be removed. The first residual coefficient is fixed to zero, eliminating a redundant coefficient offset.

The linear projection is differentiable, so this head supports top-encoder-layer fine-tuning. It is not a new loss-weight sweep. The initial zero-correction prediction equals the projected direct baseline exactly. It does not initialize to the old residual checkpoint because the representations differ.

## Exact local setup

Install while no research training process is running. Stop neither unrelated processes nor completed experiments. Run the installer from the extracted patch:

```bash
/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/.venv/bin/python \
  /absolute/path/to/DopplerLab_batch3_patch/install_batch3.py \
  --project /Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/DopplerLab/vehicle_motion_conformer_kinematics
```

Then:

```bash
cd /Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/DopplerLab/vehicle_motion_conformer_kinematics
export PYTHONPATH=.
export MPLCONFIGDIR=/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/.matplotlib
PY=/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/.venv/bin/python
DATA=/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/data/vs13_dopplersim_2d_5000
BASE=runs/ablations/direct_endpoint_stage3/best.pt
R2=runs/ablations/research_residual_s42_c16_w256
O2=runs/ablations/research_oracle_s42_c16_w256
"$PY" -m unittest discover -s research_handoff/tests -v
```

New tests use a stub encoder with the supplied real loader, not real NeMo. Real checkpoint/data are still absent from the collaborating chat. Local integration and accuracy must be verified again after installation.

## Step 0: no-training matched audit

```bash
"$PY" -m kinematics.research.batch3_audit --data "$DATA" --base-checkpoint "$BASE" \
  --research-checkpoints "$R2/best.pt" "$O2/best.pt" \
  --controls 16 --output runs/ablations/research_batch3_matched_audit
```

This reports:

- Raw direct, all-frame constant anchoring, a fixed .25 s taper anchor, unconstrained spline fit, and p0-constrained spline fit.
- Existing residual and original oracle on those exact validation clips.
- Separate range MAE/FDE and radial-axis position error, bearing errors and p0 error.
- Per-source metrics and per-clip arrays for further failure analysis.
- Two label-using DIAGNOSTICS: least-squares fit of a smooth residual to the old anchored direct path, and least-squares spline fit of ground truth itself. These are not deployable and cannot win model selection. They measure representational difficulty, not rigorous ADE lower bounds.

If smoothing alone reaches the target, do not spend four training runs to rediscover it. Confirm its behavior across development source groups and lock the complete deployable smoothing rule before any final evaluation. If constant anchoring is worse than raw direct, document that clearly. Do not choose an initialization solely because it enforces p0 elegantly.

## Runs 9–12: use the remaining budget scientifically

### Run 9: exact-radius polar oracle, diagnostic

```bash
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --output runs/ablations/research_polar_oracle_s42_c16_w256 \
  --name research_polar_oracle_s42_c16_w256 --kind polar_oracle \
  --controls 16 --width 256 --layers 2 --epochs 40 --patience 10 --lr 3e-4
```

Do not start new overfit sweeps. Check initial gradients, shape and radius invariance in the first training epoch; stop/debug if broken. If the run remains optimization-limited at its cap, report that honestly. It is not grounds for another blind oracle sweep within this budget.

### Run 10: bounded original-oracle continuation, diagnostic

```bash
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --init-head "$O2/best.pt" --output runs/ablations/research_oracle_continue_b3 \
  --name research_oracle_continue_b3 --kind oracle --controls 16 --width 256 \
  --epochs 25 --patience 8 --lr 7.5e-5
```

This is a new stage with a fresh optimizer and validation best score, not a resumed 25-epoch ceiling. Its purpose is to test whether the original oracle result was an optimization cap. Skip it if the exact-radius oracle plus matched audit already answers this question convincingly; budget is a ceiling, not an instruction to consume every run.

### Run 11: smooth full-trajectory residual, deployable

```bash
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --output runs/ablations/research_smooth_residual_b3_s42 \
  --name research_smooth_residual_b3_s42 --kind smooth_residual \
  --controls 16 --width 256 --layers 2 --epochs 25 --patience 8 --lr 3e-4
```

Then rerun the matched audit with this checkpoint added, under a new output directory. Compare against raw direct AND its own initial spline_p0 baseline. Improvement versus the poor prior alone is not an acceptance criterion. Log changes in both validation source groups, range versus angle, and early-quarter error.

### Run 12: conditional acoustic adaptation or independent replication

Use this slot only after reviewing Run 11 and the baseline audit:

- If smooth residual improves the matched target-normalized score by >=5% versus raw direct and does not worsen either source group's ADE by >5%, initialize the same architecture from its best.pt and unfreeze the top two encoder layers for 15 epochs, head LR=1e-4, encoder LR=1e-5. This tests source-sensitive acoustic adaptation.
- If frozen smooth residual already passes BOTH validation targets, use the slot for an independent seed from the SAME original base instead of adaptation. Do not use the existing improved checkpoint as seed initialization and call that independent replication.
- If smooth residual fails and its train loss is already low, do not fine-tune by reflex. Use one predeclared global decoder run (`--kind global`) or stop and return evidence for a representation-pretraining branch. No diffusion/foundation sweep in these last slots.

Example adaptation command (only if gate passes):

```bash
S3=runs/ablations/research_smooth_residual_b3_s42
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --init-head "$S3/best.pt" --output runs/ablations/research_smooth_top2_b3_s42 \
  --name research_smooth_top2_b3_s42 --kind smooth_residual \
  --controls 16 --width 256 --layers 2 --epochs 15 --patience 6 \
  --unfreeze-top 2 --lr 1e-4 --encoder-lr 1e-5
```

The above is a predeclared compute plan, not a guarantee of success. It stays within four additional stages maximum. Evaluate validation only. Keep the existing test closed. Never count diagnostic oracle target passage as audio-model success.

## Larger validation coverage: before a serious generalization claim

The two current validation sources cannot characterize unseen-source performance broadly. With only twelve declared source groups in the entire dataset, inspect original source identities (vehicle/recording grouping) and whether source_sha256 corresponds to a unique recording, one vehicle loop, or a rendered base source. Bootstrap at the actual independent unit.

After this budget, use grouped inner cross-validation over the eight current training source groups with a clean base trained without each inner holdout. Do NOT merely change a research split while reusing a base encoder previously trained on the new validation group; that contaminates the diagnostic. Preserve original test sources. More independent source recordings are likely more valuable than another hundred weight settings. Any new data generation must preserve the label clock and trajectory distribution and document the source inventory.

## Clock issue remains unresolved

The log reports average p95 motion over range/c delay of 5.69 m and a maximum of 14.88 m. That is a risk flag, not observed misalignment error. The feedback omitted the underlying capacity and ambiguity JSONs and renderer code, so clock semantics cannot be settled from this packet. Before changing labels, verify renderer support, emission-reception mapping, source offset geometry, final audible emission, and meaning of the requested final position. Use a controlled analytical trajectory with known source waveform to compare expected and rendered Doppler/envelope timing. Log results without changing the task definition silently.

## What to return

Run the new feedback collector with the capacity/ambiguity JSONs explicitly listed, the old and new run directories, and every matched audit directory. It collects JSON/log/source files and skips weights/audio/prediction arrays. Those arrays are useful locally; return a small failure-case subset separately if the next diagnosis requires them.

```bash
"$PY" -m kinematics.research.batch3_feedback \
  --run-dirs runs/ablations/research_capacity_audit.json \
    runs/ablations/research_ideal_ambiguity.json \
    runs/ablations/research_batch3_matched_audit \
    runs/ablations/research_polar_oracle_s42_c16_w256 \
    runs/ablations/research_oracle_continue_b3 \
    runs/ablations/research_smooth_residual_b3_s42 \
  --output runs/research_feedback_batch3.zip
```

Add the actual fourth run and second audit directories to this command. Omit skipped runs. Update ITERATION_STATE.md coherently rather than appending contradictory stale conclusions. Include matched baselines, both source groups, train/validation curves, actual range errors, old/new checkpoints and remaining budget. No new final test should be opened without a frozen validation-selected deployable pipeline and a genuinely untouched benchmark.
