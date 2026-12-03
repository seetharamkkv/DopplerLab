# DopplerLab research implementation and experiment plan

## Goal and evidence

Aim for one deployable trajectory per clip with held-out mean ADE < 2 m AND mean FDE < 6 m. Use the existing time-weighted per-clip Euclidean ADE convention, then average clips. Do not substitute axis MAE, orbit-aligned error, best-of-K, or radial error for Cartesian ADE/FDE.

The supplied code confirms a causal encoder, categorical-expectation direct position head, known p0, analytical piecewise-acceleration labels, source-hash group splits, reception-grid features, and a runner that evaluates test after every training run. Calibration fits validation and reports test after each configuration. The manifest and Markdown log show that test outcomes influenced accept/reject decisions. Preserve these historical results, but call that split the existing development-test benchmark. It is no longer strong evidence of a wholly untouched final evaluation.

Known best raw test ADE/FDE: 4.4881/7.8124 m. Best affine-calibrated ADE: 4.3298 m from another checkpoint. Best calibrated FDE: 7.3373 m. Those are historical test results, NOT the validation baselines to beat during this campaign.

The direct-position error is not explained solely by integration drift. Candidate causes: weak Cartesian observability, causal context, unsuitable output parameterization, source-content confounding, training continuation semantics, and emission/reception alignment. The new code tests these separately.

This bundle adds modules under `kinematics/research/`. It does not overwrite model.py, objective.py, run.py, data.py, calibration code, logs, or checkpoints. It calls the existing checkpoint loader and uses a forward hook to access encoder states. Real NeMo checkpoint integration must be verified locally. The supplied ZIP has neither the checkpoint nor dataset, nor the parent model.py/config.py dependencies.

## Priority and decision table

| Rank | Branch | Impact hypothesis | Cost | Risk | Implemented entry |
|---|---|---|---|---|---|
| 1 | Full-clip residual spline | Global context and compact corrections reduce bias | Medium | Embeddings lack cues | train --kind residual |
| 2 | Oracle/prior/timing/capacity | Find the limiting factor before scaling | Low–medium | Not a formal impossibility proof | audit, ambiguity, train --kind oracle/prior |
| 3 | Endpoint and shape decoder | Jointly predicts full path without integration | Medium | Learns source/dataset priors | train --kind global |
| 4 | Masked/contrastive radial pretraining | Makes encoder motion-sensitive | High | Pretraining objective mismatch | pretrain |
| 5 | Radial cues and physical fitting | Geometry regularizes uncertain estimates | High | Angular ambiguity remains | evaluate --physical-fit |
| 6 | Train-only motion primitives | Stronger multimodal path priors | Medium | Wrong primitive selection | train --kind primitive |
| 7 | Ensemble and train-fitted calibration | Reduces independent errors | Low–medium | Correlated errors | postprocess |
| 8 | Foundation/ASR branch | Richer transferable audio representation | High | Fine frequency shifts discarded | foundation adapter flags/export_external |
| 9 | Iterative / diffusion residuals | Corrects nonlinear residual structure | High | Plausibility without accuracy | train --kind iterative/diffusion |

## Environment and installation

Run on the Mac project, using its existing virtual environment. Do not install a second training environment on that machine.

```bash
cd /Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/DopplerLab/vehicle_motion_conformer_kinematics
export PYTHONPATH=.
export MPLCONFIGDIR=/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/.matplotlib
PY=/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/.venv/bin/python
DATA=/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/data/vs13_dopplersim_2d_5000
BASE=runs/ablations/direct_endpoint_stage3/best.pt
```

Extract the delivered ZIP somewhere separate. Run its `install.py --project <project-path>` with `$PY`. The installer preflights collisions and refuses differing existing files. It adds docs in `research_handoff/` and code in `kinematics/research/`. Keep the existing project dependencies, including NumPy, SciPy, Torch and NeMo. The new path adds no foundation download dependency. CPU is the default without CUDA. MPS/NeMo integration is unverified; use CPU for the smoke test, then an existing supported accelerator if available.

```bash
"$PY" -m unittest discover -s research_handoff/tests -v
"$PY" -m kinematics.research.train --help
```

Tests use a tiny encoder stub for end-to-end contracts. They do NOT certify NeMo compatibility or real accuracy. Run the 32-clip experiment before expensive jobs.

## Phase 0: audit, fixed baselines, and implementation checks

```bash
"$PY" -m kinematics.research.audit --data "$DATA" --checkpoint "$BASE" \
  --output runs/ablations/research_capacity_audit.json
"$PY" -m kinematics.research.ambiguity --data "$DATA" --checkpoint "$BASE" \
  --output runs/ablations/research_ideal_ambiguity.json
```

The audit chooses 8/16/32 cubic controls on TRAIN reconstruction only. Initial thresholds: ADE < .25 m and FDE < .5 m. It then reports reconstruction on validation for the chosen capacity. If none passes, increase controls or use the simulator's native piecewise basis before audio training. Do not assume every irregular path is well represented by 8 controls.

The timing audit estimates r/c and distance moved during that delay. Inspect the actual renderer and recording support before altering labels. The existing loader verifies analytical state(t), not acoustic emission alignment. Document whether output means p(t_receive) or p(t_emit). Do not silently swap the task. A reception-time endpoint can lie later than the last audible emission: quantify that extrapolation interval.

The ideal ambiguity script creates time-varying rotations preserving range, radial speed, p0, CPA orientation and CPA velocity. It reports broad speed/acceleration feasibility. It does NOT establish original-generator membership or audio equivalence for directional/extended sources. It is a diagnostic of the ideal monopole model, not proof the dataset target is impossible. Re-render supported pairs to test that stronger claim.

Choose C from the capacity audit; the remaining examples assume C=16.

```bash
C=16
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --output runs/ablations/research_overfit32 --name research_overfit32 \
  --kind residual --controls "$C" --width 128 --epochs 10 --overfit-clips 32
```

Require training ADE < 1 m before scaling. Ten epochs may be insufficient; inspect losses, gradients and capacity before deciding to extend. The gate is an implementation diagnostic, not a promise ten epochs will suffice. This run uses training clips for both fitting and debug measurement and is marked diagnostic-only. It cannot be frozen as a final model.

Check these before proceeding:

- Encoder hook output length equals the feature/label grid. No silent temporal interpolation of labels.
- Zero-initialized residual equals the exactly p0-anchored direct baseline.
- Frozen encoder dropout/normalization stays in eval mode while refiner trains.
- New head receives nonzero finite gradients and changes parameters.
- Initial, raw direct, anchored direct, and integrated baselines are exported separately.
- Checkpoint initialization resets optimizer, scheduler and selection. Resume restores them.
- Existing `--epochs` used a total ceiling. The NEW trainer uses local stage epochs. `--resume-run` uses the original stage's ceiling and resumes within that stage.

## Phase 1: observability controls and first architecture change

```bash
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --output runs/ablations/research_prior_s42 --name research_prior_s42 \
  --kind prior --controls "$C" --epochs 25
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --output runs/ablations/research_oracle_s42 --name research_oracle_s42 \
  --kind oracle --controls "$C" --epochs 25
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --output runs/ablations/research_residual_s42 --name research_residual_s42 \
  --kind residual --controls "$C" --epochs 25 --lr 3e-4
```

Prior uses only p0 and timestamps/duration. Oracle uses exact range and radial velocity plus those inputs. Oracle is explicitly diagnostic-only and cannot be used for deployment or final test. Poor oracle performance could mean insufficient decoder/training, not only insufficient physics.

Residual head input: full encoder sequence, p0-relative direct and integrated positions, their disagreement, p0, normalized/absolute time, duration, direct speed and range. A bidirectional Transformer and cross-attention control queries decode spline coefficients. Exact anchor:

`p_refined = p0 + direct(t) - direct(0) + [B(t)-B(0)] @ correction_coefficients`.

Continuous output has no position-bin support restriction. Whole-clip inference is offline. It must not be advertised as streaming or compared as equal-latency to the causal baseline.

Loss: time-weighted Euclidean ADE + .25 FDE + .1 multi-duration displacement + .02 velocity + .05 auxiliary radial Gaussian NLL. Displacement uses .5/1/2 s windows, normalized by 10 m. Velocity is Huber normalized by 10 m/s. Radial NLL uses range/25 m and radial speed/10 m/s with bounded predicted log sigma. Primitive CE and diffusion losses apply only to their variants. Log components separately. Start with no jerk penalty because true acceleration may jump at schedule boundaries. Consistency with the weaker integrated path is an input cue, not a constraint on the answer.

Selection is validation ADE/2 + FDE/6. Both thresholds must independently pass; a low sum alone is insufficient. History allows reconstructing a validation Pareto frontier. Initial continue gate: >=10% ADE improvement against the SAME-SPLIT anchored baseline, with FDE worsening <=5%. Do not compare validation improvements to historical test metrics.

```bash
R1=runs/ablations/research_residual_s42
"$PY" -m kinematics.research.evaluate --data "$DATA" --checkpoint "$R1/best.pt" \
  --output "$R1/validation_export"
"$PY" -m kinematics.research.evaluate --data "$DATA" --checkpoint "$R1/best.pt" \
  --output "$R1/shuffled_validation" --shuffle-audio
```

The shuffle diagnostic permutes frontend frames within a clip, including a cached external feature branch. It destroys order but retains marginal content. It is NOT a perfect test of acoustic value. For a live foundation waveform branch it refuses this diagnostic rather than leaving one branch unshuffled. Use prior controls and implement a matched waveform perturbation if needed.

If R1 passes, replicate from the SAME BASE checkpoint at seeds 43/44. Then initialize a new stage from R1 and unfreeze the top two layers:

```bash
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --init-head "$R1/best.pt" --output runs/ablations/research_residual_top2_s42 \
  --name research_residual_top2_s42 --kind residual --controls "$C" --epochs 15 \
  --unfreeze-top 2 --lr 1e-4 --encoder-lr 1e-5
```

`--init-head` is a new stage with fresh optimizer/selection. `--resume-run <same-output>/last.pt` restores an interrupted identical stage, including RNG, optimizer, scheduler, best score and patience. Do not change training configuration under resume. Base checkpoint path/hash is retained; do not move or replace it. Fine-tuned base state is saved inside the new research checkpoint.

## Phase 2: global, primitive, and deterministic iterative variants

Use separate new output directories and one structural change at a time:

```bash
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --output runs/ablations/research_global_s42 --name research_global_s42 \
  --kind global --controls "$C" --epochs 25
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --output runs/ablations/research_primitive_s42 --name research_primitive_s42 \
  --kind primitive --primitives 8 --controls "$C" --epochs 25
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --output runs/ablations/research_iterative_s42 --name research_iterative_s42 \
  --kind iterative --steps 3 --controls "$C" --epochs 25
```

Global decoder: `p0 + tau*d + tau*(1-tau)*shape(tau)`. The endpoint is d; interior shape cannot change the endpoint. Primitive decoder: training-only k-means on p0-relative spline coefficients, soft primitive mixture, coefficient residual and primitive classification loss. No ground-truth primitive is supplied at inference. The iterative decoder reuses acoustic context and re-encodes updated geometry for a fixed number of correction steps.

A global decoder can legitimately beat a residual head whose baseline is biased. Compare train/val error curves to distinguish underfit from a generalization ceiling. If angular error dominates and oracle/prior are close, do not simply scale width.

## Phase 3: acoustic representation experiments

```bash
"$PY" -m kinematics.research.pretrain --data "$DATA" --base-checkpoint "$BASE" \
  --output runs/ablations/research_ssl --name research_ssl --epochs 10 --batch-clips 4
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --pretrained-encoder runs/ablations/research_ssl/best_encoder.pt \
  --output runs/ablations/research_ssl_residual --name research_ssl_residual \
  --kind residual --controls "$C" --epochs 25
```

Pretraining combines masked linear-frequency log-magnitude reconstruction, two-view contrastive learning and supervised simulated radial cues. It uses train for updates and val for selection. No pitch shifting, time stretching, or amplitude normalization is introduced because these can corrupt the physical cues. Optional `--pairs pairs.json` maps training clips to identical-trajectory clips with different source hashes. The code checks label/time equality and source difference. Without that asset, positives are masked views of the same clip; do NOT call that cross-vehicle invariance. Re-render train-only trajectories with additional source recordings if that experiment is warranted. Generator integration is project-specific and is not fabricated in this package.

Audio foundation/ASR branch supports a supplied local trainable TorchScript adapter. Contract:

`forward(waveform[1,N], sample_rate_scalar_int64) -> (features[T,D], timestamps_seconds[T])`.

The adapter owns normalization, sample-rate handling and valid time support. The returned times must span the output frame grid. The branch interpolates FEATURES differentiably, never labels. Padding policy and future context must be documented in the adapter. Do not use a semantically pooled clip embedding as a purported frame-level Doppler signal.

```bash
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --output runs/ablations/research_foundation --name research_foundation \
  --kind residual --controls "$C" --epochs 25 \
  --foundation-adapter /absolute/path/to/local_audio_adapter.pt \
  --foundation-dim 768 --foundation-sample-rate 16000 \
  --train-foundation --foundation-lr 1e-6
```

The adapter path/dimension are illustrative, not bundled assets. Omit `--train-foundation` for a frozen feature branch. A trainable adapter is tested with a tiny scripted encoder, NOT real BEATs/wav2vec weights. Some optimized/frozen TorchScript exports have no trainable parameters; the trainer rejects them when fine-tuning is requested. Actual ASR/foundation model wrapper construction and its licensing/pretraining provenance remain asset-specific. The model's original spectral branch stays available to preserve fine frequency detail. CTC is not introduced: aligned continuous control targets do not need text-style blank/repeat decoding.

For cached frozen features, use `export_external --adapter ... --sample-rate ... --data ... --checkpoint ... --output ...`, then train with `--external-features DIR --external-dim D`. This accepts only train/val exports. Frozen-feature cache contents should be immutable and their adapter provenance retained. Never use an encoder trained on held-out project audio without disclosing transductive pretraining.

## Phase 4: predicted radial fitting, ensembles, and calibration

```bash
"$PY" -m kinematics.research.evaluate --data "$DATA" --checkpoint "$R1/best.pt" \
  --output "$R1/physical_validation" --physical-fit --fidelity 1 --smoothness .001
```

Inference fitting optimizes anchored spline coefficients against predicted positions, predicted range/radial speed with learned uncertainty, and weak acceleration regularity. No ground-truth cues enter this deployable fit. The objective is differentiable, but this implementation runs the optimizer at inference and does NOT unroll it through training. That more expensive bilevel experiment is a later extension if predicted cues prove useful. Cues currently target the same clock as labels. Do not enforce emission-domain cues against reception-domain trajectories without implementing the clock conversion.

```bash
"$PY" -m kinematics.research.evaluate --data "$DATA" --checkpoint "$R1/best.pt" \
  --partition train --output "$R1/train_export"
"$PY" -m kinematics.research.postprocess calibrate \
  --train-export "$R1/train_export" --val-export "$R1/validation_export" \
  --output runs/ablations/research_affine.json
"$PY" -m kinematics.research.postprocess ensemble \
  --val-exports "$R1/validation_export" runs/ablations/research_global_s42/validation_export \
  --controls "$C" --output runs/ablations/research_ensemble.json
```

Export global validation first. Calibration fits train-only p0-relative linear coefficients, with ridge toward identity and no intercept, preserving p0 exactly. Ensemble candidates are uniform, singleton, and equal pair mixtures, with a small smoothness grid. Avoid unrestricted per-clip weights or target-dependent selection. Choose diverse seeds/architectures before similarly trained continuation checkpoints. Saved postprocessing can be applied through evaluate/predict with `--postprocess FILE` and additional `--ensemble-checkpoints` in saved hash order. It is included in the final protocol lock. Physical cue fitting and saved ensemble/calibration are evaluated separately in this version; do not silently compose an unevaluated pipeline.

## Phase 5: experimental diffusion

```bash
"$PY" -m kinematics.research.train --data "$DATA" --base-checkpoint "$BASE" \
  --output runs/ablations/research_diffusion_s42 --name research_diffusion_s42 \
  --kind diffusion --controls "$C" --epochs 25
```

This is a small conditional coefficient residual diffusion prototype: noise prediction at 100 steps and deterministic zero-start DDIM-like inference. It is NOT a tuned large diffusion policy or a guaranteed sample from a calibrated distribution. The different residual distribution after end-to-end movement of the base correction can make training unstable. Prioritize the deterministic head. Only spend more budget if residual multimodality and validation gains justify it. Use one deployable output; no truth-based best-of-K result can satisfy the target.

## Validation protocol and stop/continue rules

1. Preserve the base split, p0 assumption and metric convention for development comparisons. Log source group counts and split hashes. Do not change group split with model seeds.
2. Export per-clip predictions, Cartesian/radial/tangential errors, quarter-clip ADE and signed endpoint plots as needed. Aggregate by source group, vehicle, duration, closest approach, speed and turning intensity using metadata after confirming field names.
3. Require 32-clip fit before full training. Require first structural branch improvement >=10% ADE with FDE no worse than +5%, then repeat seeds 43/44. These are predeclared practical gates, not universal statistical thresholds.
4. Use `evaluate --compare BASELINE_EXPORT/metrics.json` for matched source-group bootstrap confidence intervals. Report seed variation too. Tiny source-group counts imply weak intervals; report counts. Small gains within variability are not a breakthrough.
5. Check validation Pareto frontier and both absolute thresholds. If a smaller target-normalized combined score hides FDE regression, keep both results and select the intended tradeoff in advance.
6. Stop a branch after two meaningful architecture/training variants fail validation. Do not launch another ten near-identical loss sweeps. Test the next hypothesis: audio representation versus geometric ambiguity versus output representation.
7. If oracle radial remains poor, investigate multimodal geometry/priors and supported counterfactuals. If oracle is good and audio bad, prioritize source-disentangled pretraining and high-resolution spectral cues. If even train cannot fit, debug code/capacity first.
8. Treat training caps as budgets, not proof the target is impossible. At budget exhaustion, save last.pt, histories and the next hypothesis and stop cleanly. No endless GPU spending.

## Bounded automatic campaign

```bash
"$PY" -m kinematics.research.campaign --data "$DATA" --base-checkpoint "$BASE" \
  --output runs/ablations/research_campaign_01 --max-hours 12 --max-runs 12 --epochs 25
```

This launches audit, prior, oracle, 32-clip fit, frozen residual, and global variants. Successful structural branches queue seed replications and top-layer fine-tuning. It logs commands/stdout and persists campaign_state.json. It never launches test, foundation downloads, diffusion or broad search automatically. It stops on failed gates/errors/budgets. Re-run the same command to resume between runs. If interrupted before last.pt exists, inspect and explicitly archive the incomplete directory. If a partial evaluation directory exists, inspect it before retry. Do not delete evidence blindly.

## Freeze and final evaluation

Prefer a NEW benchmark from source recordings absent from all previous train/val/test development data. The renderer must keep generation settings, motion distribution and p0 contract fixed. Fresh audio alone from the same original source is not a new source holdout. The new evaluator checks new metadata source hashes against every development source hash saved during training. This detects declared overlap, not fraudulent metadata or undocumented historical use.

```bash
WINNER=runs/ablations/research_residual_s42/best.pt
FRESH=/absolute/path/to/new_source_holdout
"$PY" -m kinematics.research.freeze --checkpoint "$WINNER" \
  --output runs/ablations/research_final_lock.json \
  --benchmark-status fresh-source-holdout --fresh-data "$FRESH"
"$PY" -m kinematics.research.evaluate --data "$FRESH" --fresh-data \
  --checkpoint "$WINNER" --partition test \
  --final-lock runs/ablations/research_final_lock.json \
  --output runs/ablations/research_final_evaluation
```

For the existing split, use freeze `--benchmark-status existing-development-test` and evaluate with the original data root, omitting --fresh-data. Report its status honestly. A receipt is created before test inference; the same lock cannot be evaluated repeatedly. These controls prevent accidental loops, not deliberate circumvention. If final test misses, report it and return to development without tuning on its per-clip labels. A subsequent credible final claim requires another untouched benchmark.

No cross-process magic can guarantee the target is reachable. If adequately optimized oracles and supported indistinguishable cases expose a floor, document that result and specify the extra information required: second microphone, known lane/map, known heading, or synchronized visual labels at inference. Do not add those inputs silently and keep calling the task audio-only with known p0.

## Label-free inference and feedback loop

```bash
"$PY" -m kinematics.research.predict /path/to/audio.wav --p0 -80 12 \
  --checkpoint "$WINNER" --output runs/ablations/research_prediction.npz
"$PY" -m kinematics.research.feedback \
  --run-dirs runs/ablations/research_campaign_01 \
  --output runs/research_feedback_01.zip
```

The prediction path does not load trajectory metadata. Feedback excludes weights/audio/prediction arrays and contains code, logs, metrics and campaign state. Send that ZIP back to the collaborating chat with the current hypothesis and compute used. The prompt in AGENT_PROMPT.md directs the local agent to implement the next justified branch and preserve its decisions across sessions. This chat does not have a live connection to the Mac or an automatic communication channel to that agent.
