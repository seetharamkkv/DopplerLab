# Research Iteration State

Updated: 2026-11-28

## Current Objective

Reach deployable held-out Cartesian ADE < 2 m and FDE < 6 m for the DopplerLab vehicle-motion-from-audio task.

## Current Assumptions

- Current development data root: `/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/data/vs13_dopplersim_2d_5000`
- Current base checkpoint: `runs/ablations/direct_endpoint_stage3/best.pt` (`sha256: 043e068884296c196c0cb98577ef6fdde2a61297dbfc6e18ef621a4fa2ffebee`)
- Known `p0` is allowed at inference.
- Extra ground-truth heading, map, radial labels, or test-derived calibration are not allowed for deployable inference.
- Existing test split remains closed and treated as a development-test benchmark.

## Code And Checkpoint State

- Additive research bundle under `kinematics/research/` and `research_handoff/`.
- Added `kinematics/research/closure.py` (`BackwardBranch`, `SmoothResidualClosureHead`, `closure_objective`, `closure_clip_metrics`) and wired `smooth_residual_closure` into `runtime.py`, `train.py`, and `batch3_audit.py`.
- Added `research_handoff/tests/test_closure.py` verifying strict `p0`-invariance (`0.0` diff under changed `p0`), reverse-time parameterization zero at final frame, directional agreement gradients, and end-to-end pipeline contract.
- All unit/contract tests pass: `16/16` (`python -m unittest discover -s research_handoff/tests -v`).

## Current Matched Validation Pareto Table (833 Validation Clips)

Audit output: `runs/ablations/research_batch4_matched_audit/metrics.json`

| Model / Variant | Deployable? | Ep | `initial_error_m` | Overall ADE / FDE (m) | Range MAE / FDE (m) | Bearing MAE (deg) | Source `7f5d9ccc` (416) ADE / FDE | Source `cb588e06` (417) ADE / FDE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `direct` (base `direct_endpoint_stage3`) | Yes | 61 | 6.6539 | 4.3313 / 8.5574 | 1.8774 / 4.2634 | 5.1145 | 5.0155 / 9.3841 | 3.6487 / 7.7327 |
| `anchored` (`p0 + direct - direct[0]`) | Yes | — | 0.0000 | 8.1284 / 12.3549 | 5.0806 / 8.1175 | 8.4926 | 9.0291 / 13.6688 | 7.2298 / 11.0442 |
| `taper_0p25s` | Yes | — | 0.0000 | 4.2470 / 8.5574 | 1.8033 / 4.2634 | 5.0926 | 4.9111 / 9.3841 | 3.5845 / 7.7327 |
| `spline_p0` | Yes | — | 0.0000 | 4.2682 / 8.4468 | 1.8331 / 4.1842 | 5.0717 | 4.9551 / 9.1449 | 3.5828 / 7.7504 |
| `research_residual_s42_c16_w256` (Batch 2) | Yes | 25 | 0.0000 | 4.9634 / 8.5085 | 2.3646 / 3.5662 | 5.7795 | 5.7177 / 9.3966 | 4.2108 / 7.6225 |
| **`research_smooth_residual_b3_s42` (Run 9, BEST DEPLOYABLE)** | **Yes** | **21** | **0.0000** | **3.6378 / 7.6294** | **1.3731 / 2.6765** | **4.2690** | **4.1623 / 8.4019** | **3.1145 / 6.8588** |
| `research_closure_control_b4_s42` (Run 10, `agree=0.0`) | Yes | 1 | 0.0000 | 3.6732 / 7.6601 | 1.4093 / 2.6240 | 4.2811 | 4.2334 / 8.4879 | 3.1143 / 6.8343 |
| `research_closure_agree_b4_s42` (Run 11, `agree=0.25`) | Yes | 1 | 0.0000 | 3.6470 / 7.6533 | 1.3816 / 2.6400 | 4.2997 | 4.1150 / 8.4668 | 3.1801 / 6.8418 |
| `research_oracle_s42_c16_w256` (Batch 2 radial oracle) | No (oracle) | 25 | 0.0000 | 3.4225 / 7.4305 | 1.5080 / 2.9638 | 3.7982 | 3.3891 / 7.3326 | 3.4559 / 7.5282 |
| **`research_polar_oracle_s42_c16_w256` (Run 12 exact-radius)** | **No (oracle)** | **28** | **0.0000** | **2.4659 / 5.7138** | **0.0000 / 0.0000** | **3.4060** | **2.4438 / 5.6928** | **2.4880 / 5.7347** |
| `oracle_smooth_fit` (label spline fit) | No (labels) | — | 0.0000 | 0.0105 / 0.0123 | 0.0059 / 0.0056 | 0.0124 | 0.0105 / 0.0122 | 0.0104 / 0.0123 |

## Batch 4 Update (Runs 9–12)

### Run 9: `research_smooth_residual_b3_s42` (Forward Baseline)
- Checkpoint: `runs/ablations/research_smooth_residual_b3_s42/best.pt` (`sha256: b465faa01a05c6f9155c6beefa3fd3a78ee5b8410cd5b4055f42e9891badfd01`), selected epoch `21` of `25`, duration `5992.37 s`.
- Command: `PYTHONPATH=. python -m kinematics.research.train --data /Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/data/vs13_dopplersim_2d_5000 --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt --output runs/ablations/research_smooth_residual_b3_s42 --name research_smooth_residual_b3_s42 --kind smooth_residual --controls 16 --width 256 --layers 2 --epochs 25 --patience 8 --lr 3e-4 --seed 42`
- Result: Strong improvement over all deployable baselines on matched validation: ADE **3.6378 m** (vs `direct` 4.3313 m, -16.0%; vs `spline_p0` 4.2682 m, -14.8%; vs Batch 2 `residual` 4.9634 m, -26.7%) and FDE **7.6294 m** (vs `direct` 8.5574 m, `spline_p0` 8.4468 m). Both validation source groups improved substantially (`7f5d9ccc`: 5.0155 -> 4.1623 m; `cb588e06`: 3.6487 -> 3.1145 m).

### Runs 10 & 11: Matched Backward-Closure Ablation (`smooth_residual_closure`)
- Initialized identically from `research_smooth_residual_b3_s42/best.pt`, frozen backbone, `seed=42`, `lr=1.5e-4`, `epochs=15`, `patience=6`, selection `val_ade/2 + val_fde/6`.
- Run 10 Control (`closure_agreement=0.0`): `runs/ablations/research_closure_control_b4_s42/best.pt` (`sha256: 8d0850fa6193d652d67fe4f3cdf94165c234404412bd13fd3a0fc88d9b4b9c27`), selected epoch `1` (early stopped ep 7), `2626.05 s`.
  - Forward: ADE **3.6732 m**, FDE **7.6601 m**, `initial_error_m` **0.0**, Q1–Q4 ADE: `2.5393 / 3.0005 / 3.3593 / 5.8182`.
  - Backward (p0-blind): `backward_p0_error_m = 94.4634 m`, `backward_endpoint_error_m = 93.6425 m`, `backward_ade_m = 51.8070 m`, `branch_disagreement_m = 52.1390 m`.
- Run 11 Closure (`closure_agreement=0.25`, detached backward prediction): `runs/ablations/research_closure_agree_b4_s42/best.pt` (`sha256: 235248529dd78d3ab91e35e1ed85af3bc0f3fc3cfa5b63ecbfde94ae71fc6a2f`), selected epoch `1` (early stopped ep 7), `2620.34 s`.
  - Forward: ADE **3.6470 m**, FDE **7.6533 m**, `initial_error_m` **0.0**, Q1–Q4 ADE: `2.4520 / 2.9295 / 3.3690 / 5.8627`.
  - Source `7f5d9ccc`: 4.1150 / 8.4668 m; Source `cb588e06`: 3.1801 / 6.8418 m (slight regression on `cb588e06` vs Control 3.1143 m and Run 9 3.1145 m).
  - Backward (p0-blind): `backward_p0_error_m = 94.4634 m`, `backward_endpoint_error_m = 93.6425 m`, `backward_ade_m = 51.8070 m`, `branch_disagreement_m = 51.6056 m`.
- **Diagnosis of backward-branch collapse to origin**: Inspection of `DopplerSim/scripts/generate_dopplersim_2d.py` confirms trajectories are uniformly rotated over `[0, 2*pi)` around `(0, 0)` (`cos(theta_end) mean = -0.030`, `sin = 0.0005`) and the renderer depends only on retarded emitter ranges `r(t)` and radial speeds. Thus single-mic audio is strictly `SO(2)`-invariant around `(0, 0)`. Without `p0`, the Bayes-optimal Cartesian prediction for `p_end` and `p_back(t)` is `(0, 0)` (yielding errors equal to `E[||p_end||] = 93.68 m`, `E[||p_0||] = 94.25 m`, `E[||p(t)||] = 51.70 m`). Consequently, Cartesian backward closure without `p0` cannot supply directional guidance to the forward trajectory.

### Run 12: `research_polar_oracle_s42_c16_w256` (Diagnostic Exact-Radius Polar Oracle)
- Checkpoint: `runs/ablations/research_polar_oracle_s42_c16_w256/best.pt` (`sha256: b4db9ed3828f0e606de935058f483e64d19ae12574649c6c1bda791e52e0d943`), selected epoch `28` (early stopped ep 38), duration `2450.86 s`, diagnostic-only (receives label-derived exact `range` and `radial_speed` + `p0`).
- Command: `PYTHONPATH=. python -m kinematics.research.train --data /Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/data/vs13_dopplersim_2d_5000 --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt --output runs/ablations/research_polar_oracle_s42_c16_w256 --name research_polar_oracle_s42_c16_w256 --kind polar_oracle --controls 16 --width 256 --layers 2 --epochs 40 --patience 10 --lr 3e-4 --seed 42`
- Result: Validation ADE **2.4659 m**, FDE **5.7138 m**, `range_mae_m = 1.01e-6 m`, `radial_mae_m = 0.1232 m`, `tangential_mae_m = 2.4613 m`, `bearing_mae_deg = 3.4060 deg`, Q1–Q4 ADE `1.5010 / 1.7796 / 2.2128 / 4.3926 m`; Source `7f5d9ccc`: 2.4438 / 5.6928 m; Source `cb588e06`: 2.4880 / 5.7347 m. Even with exact range/radial speed and `p0`, angular uncertainty leaves ADE > 2 m.

## Compute Budget Reconciliation

- Initial budget: `12` new training runs, `12.0` wall-clock hours.
- Runs spent: `12 / 12` (`5` overfit debug runs + `prior` + `oracle` + `residual` + `smooth_residual` + `closure_control` + `closure_agree` + `polar_oracle`).
- Sum of logged training durations across all 12 runs in `runs/drift_ablation_manifest.jsonl`: `22,788.61 s` (`6.33 h` out of `12.0 h` ceiling).
- Remaining training runs under initial 12-run cap: `0`.

## Resume Commands & Next Steps

- Best deployable checkpoint so far: `runs/ablations/research_smooth_residual_b3_s42/best.pt` (ADE `3.6378 m`, FDE `7.6294 m`, exact `p0`).
- Resume command pattern (e.g., if continuing under an expanded budget for top-2 encoder adaptation or multi-hypothesis angular modeling):
  `PYTHONPATH=. /Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/.venv/bin/python -m kinematics.research.train --data /Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/data/vs13_dopplersim_2d_5000 --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt --init-head runs/ablations/research_smooth_residual_b3_s42/best.pt --output runs/ablations/research_smooth_top2_b5_s42 --name research_smooth_top2_b5_s42 --kind smooth_residual --controls 16 --width 256 --layers 2 --epochs 15 --patience 6 --unfreeze-top 2 --lr 1e-4 --encoder-lr 1e-5 --seed 42`
- **Key scientific takeaway for next stage**: Even with exact `p0`, exact `r(t)`, and exact `v_r(t)`, `polar_oracle` reaches ADE `2.4659 m` / FDE `5.7138 m` (`bearing_mae_deg = 3.406 deg`, `tangential_mae_m = 2.461 m`, Q4 ADE `4.393 m`), still above the `< 2 m` ADE target. Closing the remaining gap requires addressing rotational/mirror/turning angular observability (e.g., multi-hypothesis trajectory modeling or acoustic source/environmental disambiguation, plus checking top-2 encoder fine-tuning on `smooth_residual`) rather than `p0`-blind Cartesian closure.
