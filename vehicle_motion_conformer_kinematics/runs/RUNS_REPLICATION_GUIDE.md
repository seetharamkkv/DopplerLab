# Complete Replication Guide for `vehicle_motion_conformer_kinematics/runs`

> **Purpose:** Self-contained, deterministic replication specification for **every** training run, post-hoc blend/calibration sweep, diagnostic audit, and supporting artifact currently present under:
> `/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/DopplerLab/vehicle_motion_conformer_kinematics/runs`
>
> Feed this document (along with the codebase and dataset) and specify **either** `"all"` **or** any subset of Run IDs (`Run 0`–`Run 22`, `Sweep B1`–`B11`, `Audit C1`–`C5`) to replicate those exact experiments in dependency order.

---

## 1. Quick Selector: Which Runs Do You Need?

### 1.1 Minimum Prerequisite Chains (Dependency Recipes)

Every downstream run depends on a specific upstream checkpoint. You do **not** need to run rejected side-branches unless you want to reproduce them.

| Goal | Required Sequence (in exact order) | Total Training Runs |
|---|---|---:|
| **Replicate Best Deployable Model (`research_smooth_residual_b3_s42`, val ADE 3.6378 m / FDE 7.6294 m)** | `Run 0` → `Run 3` → `Run 5` → `Run 7` → `Run 8` → `Run 9` → `Run 19` (+ optional `Audit C4` or `C5`) | **7** |
| **Replicate Best Raw Base-Architecture Checkpoint (`direct_endpoint_stage3`, test Direct FDE 7.8124 m, val ADE 4.3313 m)** | `Run 0` → `Run 3` → `Run 5` → `Run 7` → `Run 8` → `Run 9` | **6** |
| **Replicate Best Calibrated Base-Architecture FDE (`direct_endpoint_stage3` + p0-affine, test FDE 7.3373 m)** | `Run 0` → `Run 3` → `Run 5` → `Run 7` → `Run 8` → `Run 9` → `Sweep B11` | **6** (+ 1 sweep) |
| **Replicate Best Calibrated Base-Architecture ADE (`direct_combo_stage1` + affine, test ADE 4.3298 m)** | `Run 0` → `Run 3` → `Run 5` → `Run 7` → `Run 8` → `Sweep B4` | **5** (+ 1 sweep) |
| **Replicate Batch 4 Closure Ablation (`Runs 20–21`)** | Best Deployable Chain (`Run 0` → `Run 3` → `Run 5` → `Run 7` → `Run 8` → `Run 9` → `Run 19`) → `Run 20` & `Run 21` | **9** |
| **Replicate Audio-Free Oracle/Prior Bounds (`Runs 16, 17, 22`)** | Any base checkpoint sharing `split.json` + `data_fingerprint` (specifically `Run 9` for exact `base_sha256` match) → `Run 16`, `Run 17`, `Run 22` | **6 + 3** (or **3** if `Run 9` exists) |
| **Replicate Entire `runs/` Directory (Everything)** | All of Phase A (`Runs 0–3`), Phase B (`Runs 4–10`, `Sweeps B1–B11`), Phase C (`Audits C1–C5`, `Runs 11–22`) | **23** (+ 11 sweeps, 5 audits) |

---

### 1.2 Full Dependency DAG

```mermaid
flowchart TD
    R0["Run 0: runs/kinematics<br/>(Baseline, ep 1-73, best ep 43)"]
    R0 -->|last.pt ep 73| R1["Run 1: kinematics_drift_finetune<br/>(Attempt 1, rejected)"]
    R0 -->|best.pt ep 43| R2["Run 2: kinematics_drift_best_finetune<br/>(Attempt 2, rejected)"]
    R0 -->|best.pt ep 43| R3["Run 3: kinematics_drift_endpoint_bias<br/>(Attempt 3, best ep 45)"]

    R3 -->|best.pt ep 45| R4["Run 4: stage2_integrated_endpoint_bias<br/>(Attempt 4, rejected)"]
    R3 -->|best.pt ep 45| B1["Sweep B1: blend_scan_endpoint_bias<br/>(Attempt 5)"]
    R3 -->|best.pt ep 45| R5["Run 5: direct_position_head_finetune<br/>(Attempt 6, best ep 50)"]

    R5 -->|best.pt ep 50| R6["Run 6: direct_endpoint_stage2<br/>(Attempt 7, rejected)"]
    R5 -->|best.pt ep 50| B23["Sweeps B2-B3: affine & quad calib<br/>(Attempts 8-9)"]
    R5 -->|best.pt ep 50| R7["Run 7: direct_ade_stage3<br/>(Attempt 10, best ep 53)"]

    R7 -->|best.pt ep 53| R8["Run 8: direct_combo_stage1<br/>(Attempt 11, best ep 56)"]
    R8 -->|best.pt ep 56| B49["Sweeps B4-B9: 6x calib sweep<br/>(Attempt 12)"]
    R8 -->|best.pt ep 56| R9["Run 9: direct_endpoint_stage3<br/>(Attempt 13, best ep 61 — RESEARCH BASE)"]

    R9 -->|best.pt ep 61| B1011["Sweeps B10-B11: 2x calib<br/>(Attempt 13)"]
    R9 -->|best.pt ep 61| R10["Run 10: direct_combo_stage2<br/>(Attempt 14, rejected)"]

    R9 --> C12["Audits C1-C2: capacity & ambiguity"]
    R9 --> R11["Run 11: research_overfit32"]
    R11 -->|init-head| R12["Run 12: research_overfit32_c8_stage2"]
    R9 --> R13["Run 13: research_overfit32_c16_w256"]
    R13 -->|init-head| R14["Run 14: research_overfit32_c16_w256_stage2"]
    R14 -->|init-head| R15["Run 15: research_overfit32_c16_w256_stage3"]

    R9 --> R16["Run 16: research_prior_s42_c16_w256<br/>(audio-free prior)"]
    R9 --> R17["Run 17: research_oracle_s42_c16_w256<br/>(audio-free radial oracle)"]
    R9 --> R18["Run 18: research_residual_s42_c16_w256<br/>(Batch 2 residual)"]
    R18 --> C3["Audit C3: research_batch3_matched_audit"]
    R17 --> C3

    R9 --> R19["Run 19: research_smooth_residual_b3_s42<br/>(BEST DEPLOYABLE, best ep 21)"]
    R19 --> C4["Audit C4: research_batch4_smooth_audit"]
    R19 -->|init-head| R20["Run 20: research_closure_control_b4_s42"]
    R19 -->|init-head| R21["Run 21: research_closure_agree_b4_s42"]
    R9 --> R22["Run 22: research_polar_oracle_s42_c16_w256<br/>(audio-free polar oracle)"]

    R19 --> C5["Audit C5: research_batch4_matched_audit"]
    R20 --> C5
    R21 --> C5
    R22 --> C5
```

---

### 1.3 Master Inventory Table

#### A. All 23 Trained Model Runs

| ID | Relative Path under `runs/` | Phase / Alias | Parent Checkpoint | Entrypoint | Selection Metric | Trained Epochs (Best Ep) | Key Val / Test Result | Status / Role |
|---|---|---|---|---|---|---:|---|---|
| **Run 0** | `kinematics` | Baseline | Scratch | `kinematics.run` | `velocity` | 1–73 (**43**) | Val vMAE 1.4223 m/s; Test Int ADE **7.8777 m**, Dir ADE **5.1281 m**, FDE **13.3550 m** | Root baseline |
| **Run 1** | `kinematics_drift_finetune` | Attempt 1 | `kinematics/last.pt` | `kinematics.run` | `drift` | 74–76 (**75**) | Val Int ADE 8.1794 m, FDE 13.1409 m (no test eval) | Rejected |
| **Run 2** | `kinematics_drift_best_finetune` | Attempt 2 | `kinematics/best.pt` | `kinematics.run` | `drift` | 44 (**44**) | Val Int ADE 8.8926 m, FDE 14.9268 m (no test eval) | Rejected |
| **Run 3** | `kinematics_drift_endpoint_bias` | Attempt 3 | `kinematics/best.pt` | `kinematics.run` | `fde` | 44–46 (**45**) | Val Int ADE 7.5772 m, FDE 11.9777 m; Test Int ADE **6.9195 m**, Dir ADE **4.6541 m**, FDE **11.9226 m** | Accepted (Phase A best) |
| **Run 4** | `ablations/stage2_integrated_endpoint_bias` | Attempt 4 | `Run 3/best.pt` | `kinematics.ablation_runner` | `fde` | 46–47 (**45***) | Val ep46 FDE 12.4896 m, ep47 12.9728 m (did not beat ep 45) | Rejected |
| **Run 5** | `ablations/direct_position_head_finetune` | Attempt 6 | `Run 3/best.pt` | `kinematics.ablation_runner` | `direct_fde` | 46–52 (**50**) | Val Dir FDE 8.4682 m; Test Int ADE **6.5341 m**, Dir ADE **4.5804 m**, Int FDE **10.8870 m**, Dir FDE **7.9827 m** | Accepted |
| **Run 6** | `ablations/direct_endpoint_stage2` | Attempt 7 | `Run 5/best.pt` | `kinematics.ablation_runner` | `direct_fde` | 51–54 (**50***) | Did not beat Run 5 ep 50 (best kept = Run 5 ep 50, identical SHA-256) | Rejected |
| **Run 7** | `ablations/direct_ade_stage3` | Attempt 10 | `Run 5/best.pt` | `kinematics.ablation_runner` | `direct_ade` | 51–53 (**53**) | Val Dir ADE 4.308 m; Test Int ADE **6.4371 m**, Dir ADE **4.5057 m**, Dir FDE **8.0166 m** | Accepted (ADE step) |
| **Run 8** | `ablations/direct_combo_stage1` | Attempt 11 | `Run 7/best.pt` | `kinematics.ablation_runner` | `direct_combo` | 54–58 (**56**) | Val combo 8.6939; Test Int ADE **6.4347 m**, Dir ADE **4.4629 m**, Int FDE **10.8554 m**, Dir FDE **7.9550 m** | Accepted (best raw Dir ADE) |
| **Run 9** | `ablations/direct_endpoint_stage3` | Attempt 13 | `Run 8/best.pt` | `kinematics.ablation_runner` | `direct_fde` | 57–62 (**61**) | Val Dir FDE 8.5574 m (Dir ADE 4.3313 m); Test Dir ADE **4.4881 m**, Dir FDE **7.8124 m** | **Frozen Research Base** |
| **Run 10** | `ablations/direct_combo_stage2` | Attempt 14 | `Run 9/best.pt` | `kinematics.ablation_runner` | `direct_combo` | 62–66 (**64**) | Val combo 8.6816; Test Dir ADE **4.4927 m**, Dir FDE **8.0368 m** | Rejected |
| **Run 11** | `ablations/research_overfit32` | Batch 1 (1/12) | Base=`Run 9` | `kinematics.research.train` | `ade/2 + fde/6` | 1–10 (**10**) | Train-debug (32 clips): ADE 4.6509 m, FDE 7.4120 m | Debug overfit gate |
| **Run 12** | `ablations/research_overfit32_c8_stage2` | Batch 1 (2/12) | Base=`Run 9`, Init=`Run 11` | `kinematics.research.train` | `ade/2 + fde/6` | 1–50 (**50**) | Train-debug (32 clips): ADE 2.3000 m, FDE 1.7719 m | Debug overfit gate |
| **Run 13** | `ablations/research_overfit32_c16_w256` | Batch 1 (3/12) | Base=`Run 9` | `kinematics.research.train` | `ade/2 + fde/6` | 1–80 (**80**) | Train-debug (32 clips): ADE 1.1726 m, FDE 0.1921 m | Debug overfit gate |
| **Run 14** | `ablations/research_overfit32_c16_w256_stage2` | Batch 1 (4/12) | Base=`Run 9`, Init=`Run 13` | `kinematics.research.train` | `ade/2 + fde/6` | 1–40 (**40**) | Train-debug (32 clips): ADE 1.0335 m, FDE 0.1499 m | Debug overfit gate |
| **Run 15** | `ablations/research_overfit32_c16_w256_stage3` | Batch 1 (5/12) | Base=`Run 9`, Init=`Run 14` | `kinematics.research.train` | `ade/2 + fde/6` | 1–25 (**25**) | Train-debug (32 clips): ADE **0.9660 m**, FDE **0.2234 m** | Debug overfit gate PASSED |
| **Run 16** | `ablations/research_prior_s42_c16_w256` | Batch 2 (6/12) | Base=`Run 9` (split only) | `kinematics.research.train` | `ade/2 + fde/6` | 1–25 (**18**) | Val (833 clips): ADE **10.5366 m**, FDE **15.9045 m** | Audio-free `p0` prior bound |
| **Run 17** | `ablations/research_oracle_s42_c16_w256` | Batch 2 (7/12) | Base=`Run 9` (split only) | `kinematics.research.train` | `ade/2 + fde/6` | 1–25 (**25**) | Val (833 clips): ADE **3.4225 m**, FDE **7.4305 m** | Audio-free radial oracle |
| **Run 18** | `ablations/research_residual_s42_c16_w256` | Batch 2 (8/12) | Base=`Run 9` | `kinematics.research.train` | `ade/2 + fde/6` | 1–25 (**25**) | Val (833 clips): ADE **4.9634 m**, FDE **8.5085 m** | Batch 2 residual baseline |
| **Run 19** | `ablations/research_smooth_residual_b3_s42` | Batch 4 (9/12) | Base=`Run 9` | `kinematics.research.train` | `ade/2 + fde/6` | 1–25 (**21**) | Val (833 clips): ADE **3.6378 m**, FDE **7.6294 m**, `init_err=0.0` | **BEST DEPLOYABLE MODEL** |
| **Run 20** | `ablations/research_closure_control_b4_s42` | Batch 4 (10/12) | Base=`Run 9`, Init=`Run 19` | `kinematics.research.train` | `ade/2 + fde/6` | 1–7 (**1**) | Val (833 clips): ADE **3.6732 m**, FDE **7.6601 m** (`agree=0.0`) | Closure control (`.pt` pruned on disk) |
| **Run 21** | `ablations/research_closure_agree_b4_s42` | Batch 4 (11/12) | Base=`Run 9`, Init=`Run 19` | `kinematics.research.train` | `ade/2 + fde/6` | 1–7 (**1**) | Val (833 clips): ADE **3.6470 m**, FDE **7.6533 m** (`agree=0.25`) | Closure ablation (`.pt` pruned on disk) |
| **Run 22** | `ablations/research_polar_oracle_s42_c16_w256` | Batch 4 (12/12) | Base=`Run 9` (split only) | `kinematics.research.train` | `ade/2 + fde/6` | 1–38 (**28**) | Val (833 clips): ADE **2.4659 m**, FDE **5.7138 m**, Range MAE `1e-6 m` | Exact-radius polar oracle |

*\*In `Run 4` and `Run 6`, no new epoch improved over the resumed checkpoint, so `best.pt` remained the copied parent `best.pt`.*

#### B. All 11 Post-Hoc Blend & Calibration Sweeps (`runs/ablations/*.json`)

| ID | Output File under `runs/ablations/` | Attempt | Target Checkpoint | Module | Mode / Options | Test ADE After | Test FDE After |
|---|---|---:|---|---|---|---:|---:|
| **Sweep B1** | `blend_scan_endpoint_bias.json` | 5 | `Run 3/best.pt` | `kinematics.blend_scan` | `step=0.05, score=fde_m` (`alpha=1.0`) | 4.6541 m | 8.9241 m |
| **Sweep B2** | `direct_position_affine_calibration.json` | 8 | `Run 5/best.pt` | `kinematics.calibrate_positions` | `direct, affine` | 4.4048 m | 7.6844 m |
| **Sweep B3** | `direct_position_quadratic_calibration.json` | 9 | `Run 5/best.pt` | `kinematics.calibrate_positions` | `direct, quadratic` | 4.4034 m | 7.6908 m |
| **Sweep B4** | `direct_combo_stage1_affine_calibration.json` | 12 | `Run 8/best.pt` | `kinematics.calibrate_positions` | `direct, affine` | **4.3298 m** | 7.4830 m |
| **Sweep B5** | `direct_combo_stage1_p0_affine_calibration.json` | 12 | `Run 8/best.pt` | `kinematics.calibrate_positions` | `direct, affine, --relative-p0` | 4.5445 m | 7.3412 m |
| **Sweep B6** | `direct_combo_stage1_p0_quadratic_ridge_calibration.json` | 12 | `Run 8/best.pt` | `kinematics.calibrate_positions` | `direct, quadratic, --relative-p0, --ridge 0.001` | 4.5501 m | 7.3597 m |
| **Sweep B7** | `direct_combo_stage1_affine_time_calibration.json` | 12 | `Run 8/best.pt` | `kinematics.calibrate_positions` | `direct, affine_time, --ridge 0.001` | 4.3443 m | 7.3799 m |
| **Sweep B8** | `direct_combo_stage1_p0_affine_time_calibration.json` | 12 | `Run 8/best.pt` | `kinematics.calibrate_positions` | `direct, affine_time, --relative-p0, --ridge 0.001` | 4.5394 m | 7.4065 m |
| **Sweep B9** | `direct_combo_stage1_quadratic_time_ridge_calibration.json` | 12 | `Run 8/best.pt` | `kinematics.calibrate_positions` | `direct, quadratic_time, --ridge 0.01` | 4.3521 m | 7.4251 m |
| **Sweep B10** | `direct_endpoint_stage3_affine_calibration.json` | 13 | `Run 9/best.pt` | `kinematics.calibrate_positions` | `direct, affine` | 4.3517 m | 7.4606 m |
| **Sweep B11** | `direct_endpoint_stage3_p0_affine_calibration.json` | 13 | `Run 9/best.pt` | `kinematics.calibrate_positions` | `direct, affine, --relative-p0` | 4.5750 m | **7.3373 m** |

#### C. All 5 Diagnostic & Matched Validation Audits

| ID | Output Path under `runs/ablations/` | Batch | Module | Evaluated Checkpoints / Scope |
|---|---|---|---|---|
| **Audit C1** | `research_capacity_audit.json` | Batch 1 | `kinematics.research.audit` | Spline control capacity (`8, 16, 32`) + acoustic delay timing on `Run 9` split |
| **Audit C2** | `research_ideal_ambiguity.json` | Batch 1 | `kinematics.research.ambiguity` | Ideal-monopole counterfactual ambiguity (`--angle-deg 15`) on 833 val clips |
| **Audit C3** | `research_batch3_matched_audit/` | Batch 3 | `kinematics.research.batch3_audit` | Base `Run 9` + `Run 18` (`residual`) + `Run 17` (`oracle`) on 833 val clips |
| **Audit C4** | `research_batch4_smooth_audit/` | Batch 4 | `kinematics.research.batch3_audit` | Base `Run 9` + `Run 19` (`smooth_residual`) on 833 val clips |
| **Audit C5** | `research_batch4_matched_audit/` | Batch 4 | `kinematics.research.batch3_audit` | Base `Run 9` + `Run 19` + `Run 20` + `Run 21` + `Run 22` on 833 val clips |

---

## 2. Environment, Dataset, Architecture & Critical Replication Caveats

### 2.1 Execution Environment

All commands are executed from the project directory:
```bash
export PROJECT_DIR="/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/DopplerLab/vehicle_motion_conformer_kinematics"
export DATA_DIR="/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/data/vs13_dopplersim_2d_5000"
export PY="/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/.venv/bin/python"
export MPLCONFIGDIR="/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/.matplotlib"
cd "$PROJECT_DIR"
```

Recorded software stack (from checkpoint provenance and `.venv`):
- **OS / Architecture:** `macOS-27.2.1-arm64` (Apple Silicon; all runs executed on CPU since `torch.cuda.is_available() == False` and `--device` defaulted to `cpu`)
- **Python:** `3.12.13`
- **PyTorch:** `2.15.0`
- **NVIDIA NeMo Toolkit:** `nemo_toolkit[asr]==3.0.0`
- **NumPy:** `2.5.5`
- **SciPy:** `1.18.1`
- **Git commit of `DopplerLab`:** `62b399400e106412ab3e5ee603ac17ea4488a2cf` (note: `vehicle_motion_conformer_kinematics/` is an untracked working-tree directory atop that commit)

> **Device note:** Both `kinematics.run` and `kinematics.research.train` default to `--device cuda` if CUDA is available else `cpu`. Bitwise identical RNG/weight trajectories require CPU; on CUDA, final validation/test metrics should reproduce within normal floating-point variance, and you may pass `--amp` to `kinematics.run train` if desired (original runs did **not** use `--amp`).

### 2.2 Dataset & Exact Source-Disjoint Partition

- **Dataset path:** `/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/data/vs13_dopplersim_2d_5000` (5,000 simulated 10-second clips at 44.1 kHz, 5 motion families of 1,000 clips each: cruise, accelerate, decelerate, brake, mixed)
- **Dataset fingerprint (`data_fingerprint`):** `31cc9bf29881ee4d7b581b67ab48d9659301bc71f3527ec7ef08c774bdaafe1a`
- **Feature extraction config (`feature_config`, identical across all 23 runs):**
  - `spec_sr`: `22050` Hz
  - `n_fft`: `2048` (1,025 frequency bins)
  - `hop`: `512` (~43.066 Hz frame rate; 431 frames per 10 s clip)
  - `centered`: `true`, `padding`: `"constant"` (zero-padded Hann window)
  - `transform`: `"log1p_magnitude"`
- **Partition (`split.json`, 100% byte-identical across ALL 23 runs):**
  - **Split SHA-256 (`split_hash`):** `6bd104300ba854a18ec67207199f6b8933e363bdfe2074642ecc940d6821df83`
  - **Seed:** `42` (source-recording SHA-256 grouped holdout; 0 identical motion schedules between train and val)
  - **Train:** `3,333` clips across **8** source groups:
    - `db74e7c5...` (417), `4e6cb5fc...` (417), `756ff131...` (417), `26a301c1...` (416), `5c94fc2d...` (417), `d24e3935...` (417), `1db1e3a6...` (416), `c1ab1a03...` (416)
  - **Validation:** `833` clips across **2** source groups:
    - `7f5d9ccc4bf63a07aa3d07540088e886aedcb838487996f64d592787e770bcad` (416 clips)
    - `cb588e062ff1fe014e64cf8dc7ed9543ad7c36d5340dfe15ecf99c6408faa4c5` (417 clips)
  - **Test (closed development-test benchmark for Phase C):** `834` clips across **2** source groups:
    - `1673c14affb8b4e25c2d92ffec21a7d53c3e1b851b771bbaf992e5eae47141b7` (417 clips)
    - `a6b66ecfb5979bfa44c159455e8db3fd941db647bacaab9d763e6e44d880f52e` (417 clips)

### 2.3 Base Model Architecture (`nemo_conformer_kinematics_v1`)

Defined in `model.py` + `kinematics/model.py` (`KinematicModel`, **1,875,148 parameters**, 166 state-dict tensors):
- **Input:** `log1p(|STFT|)` (`1025` dims) concatenated with constant normalized known initial position `p0 / 100.0` (`2` dims) → `1027` input channels per frame.
- **Encoder:** Causal NVIDIA NeMo `ConformerEncoder`:
  - `layers = 4`, `hidden (d_model) = 128`, `attention_heads = 4`, `left_context = 1024`, `right_context = 0` (`regular` causal masking), `conv_kernel = 15`, `dropout = 0.1`, no subsampling (`subsampling = "striding"` disabled / linear pre-encoder).
- **Heads:**
  - 4 categorical linear heads (`vx`, `vy`, `px`, `py`):
    - `vx`, `vy`: 161 bins, `[-160, 160]` km/h, step `2` km/h
    - `px`, `py`: 401 bins, `[-400, 400]` m, step `2` m
  - Continuous `velocity_residual`: `Linear(128, 2)` zero-initialized; predicted velocity `v = E[vx_cat, vy_cat]/3.6 + velocity_residual(z)` (m/s).
  - Continuous `acceleration_head`: `Linear(128, 2)` zero-initialized (m/s²).
  - `direct_position`: categorical expectation `E[px_cat, py_cat]` (m).
  - `integrated_position`: trapezoid integral of `v(t)` anchored at exact `p0`.

### 2.4 Critical Code-Evolution Caveats (Read Before Replicating!)

1. **`DEFAULT_WEIGHTS` drifted as features were added (`kinematics/objective.py`):**
   - When **Run 0** (`runs/kinematics`) was trained (Nov 13), `DEFAULT_WEIGHTS` had only **8** terms (`velocity=1.0, acceleration=0.3, integrated_position=0.2, direct_consistency=0.03, position_ce=0.05, velocity_ce=0.05, interval_acceleration=0.1, summary=0.1`) and default selection was `velocity`. Today, `DEFAULT_WEIGHTS` has **19** terms and defaults to `drift`. **The command for Run 0 below explicitly overrides the extra 11 terms to `0` and sets `--selection velocity` so it reproduces identically on the current code.**
   - When **Runs 1–4** (Attempts 1–4) were run (Nov 19), `direct_position=0.15` and `direct_endpoint=0.15` did **not** yet exist in `DEFAULT_WEIGHTS`. Because `kinematics/run.py` merges `DEFAULT_WEIGHTS` with `old["loss_weights"]`, **reproducing Runs 1–4 on the current code requires explicitly adding `--loss-weight direct_position=0 --loss-weight direct_endpoint=0`** (already included in the replication commands below).
2. **`--epochs` semantics differ between Phase A/B and Phase C:**
   - In `kinematics.run` / `kinematics.ablation_runner` (Runs 0–10), `--epochs` is the **cumulative total epoch number** (resuming from epoch 43 with `--epochs 70` trains epochs 44..70).
   - In `kinematics.research.train` (Runs 11–22), `--epochs` is the number of **new-stage epochs** (always starting from epoch 1 unless `--resume-run` is passed).
3. **Manual early stops in Phase A/B:**
   - Runs 1, 2, 3, 4, and 7 were stopped early manually once validation regressed. Their exact `--epochs` flag from the original command **and** the exact epoch at which they actually stopped are both listed below; set `--epochs` to the actual last epoch (e.g., `--epochs 46` for Run 3) to stop automatically at the exact same checkpoint!
4. **Immutable output directories in Phase C:**
   - `kinematics.research.train`, `audit`, `ambiguity`, and `batch3_audit` refuse to overwrite an existing `--output` directory/file. Always point to a fresh directory (or move/remove old outputs) when replicating.
5. **Pruned `.pt` files in Runs 20 & 21:**
   - `runs/ablations/research_closure_control_b4_s42` and `runs/ablations/research_closure_agree_b4_s42` currently retain `history.json`, `split.json`, and `val_metrics.json` on disk, while their `best.pt` and `last.pt` were removed after `Audit C5` completed. Their exact commands, metrics, and original `best.pt` SHA-256 hashes are preserved in Section 6.
6. **Feature caches:**
   - Phase A/B creates a per-run `feature_cache/` inside `--output` (~9 GB per run if unshared). Phase C shares a single cache at `runs/research_feature_cache` by default (`--feature-cache`).

---

## 3. Loss Functions, Selection Metrics & Optimizer Reference

### 3.1 Phase A & B (`kinematics/objective.py` & `kinematics/run.py`)

- **Optimizer:** `AdamW(lr=args.lr, weight_decay=1e-4)`; batch size = 1 clip with gradient accumulation (`--accumulation 4`, clipped to L2 norm `1.0`).
- **Scheduler:** `ReduceLROnPlateau(patience=5, factor=0.5)` stepped on validation selection score.
- **Early stopping:** `--patience 20` (default).
- **Selection metrics (`--selection`):**
  - `velocity`: `(vx_mae_mps + vy_mae_mps) / 2`
  - `fde`: `fde_m` (integrated endpoint Euclidean error)
  - `direct_fde`: `direct_fde_m` (direct head endpoint Euclidean error)
  - `direct_ade`: `direct_ade_m` (time-weighted direct head ADE)
  - `direct_combo`: `direct_ade_m + 0.5 * direct_fde_m`
  - `drift`: `fde_m + 0.5 * integrated_ade_m + 2.0 * velocity_bias_norm_mps`
- **Current `DEFAULT_WEIGHTS` in `kinematics/objective.py`:**
  ```python
  velocity=1.0, acceleration=0.3, integrated_position=0.25,
  endpoint=0.25, anchor_position=0.15, interval_displacement=0.15,
  direct_position=0.15, direct_endpoint=0.15,
  direct_consistency=0.05, direct_endpoint_consistency=0.1,
  velocity_bias=0.2, average_velocity_vector=0.15,
  range_profile=0.1, radial_velocity=0.08,
  jerk=0.03, position_ce=0.05, velocity_ce=0.05,
  interval_acceleration=0.1, summary=0.1
  ```

### 3.2 Phase C (`kinematics/research/losses.py`, `closure.py`, `train.py`)

- **Optimizer:** `AdamW(weight_decay=1e-4)`, head LR `--lr` (default `3e-4`), encoder LR `--encoder-lr` (default `1e-5`, only when `--unfreeze-top > 0`); accumulation `--accumulation 4`; grad clip L2 norm `1.0` (clipped separately for forward vs `head.backward.` in `smooth_residual_closure`).
- **Scheduler:** `ReduceLROnPlateau(patience=3, factor=0.5)` stepped on `score = val_ade_m / 2 + val_fde_m / 6`.
- **Standard research loss defaults (`DEFAULT` in `losses.py`):**
  - `ade=1.0`, `fde=0.25`, `displacement=0.1` (multi-horizon 0.5 s / 1.0 s / 2.0 s), `velocity=0.02`, `radial=0.05` (Gaussian NLL on range/25 & radial_speed/10 with learned `log_sigma`), `primitive=0.1`, `diffusion=0.1`.
- **Closure loss defaults (`CLOSURE_LOSS_DEFAULT` in `closure.py`, adds to `DEFAULT`):**
  - `backward_ade=1.0`, `backward_endpoint=0.5`, `backward_p0=0.5`, `backward_displacement=0.1`, `backward_velocity=0.02`, `closure_agreement=0.0` (detached backward target).
- **Research head architectures (`--kind`):**
  - `residual` (`TrajectoryHead`): frozen NeMo Conformer hidden states `z` + anchored direct/integrated cues → `layers`-layer TransformerEncoder (`width`, 4 heads) → `controls` cross-attention query tokens → spline residual added to `p0 + direct - direct[0]`.
  - `smooth_residual` (`SmoothResidualHead`): projects `direct` onto a `p0`-anchored `controls`-knot cubic B-spline (`anchored_projection`, exact `p0`, no `direct[0]` bias copy), uses Gaussian-localized cross-attention queries (`bandwidth=0.2`), and adds learned spline control corrections (`coeff[0] = 0`).
  - `smooth_residual_closure` (`SmoothResidualClosureHead`): `SmoothResidualHead` + independent `p0`-blind `BackwardBranch` operating solely on raw spectrogram `x` (`[T, 1025]`) + timestamps to predict endpoint and reverse-time spline.
  - `prior` / `oracle` (`CueDecoder`): audio-free (`self.base = None`) Transformer + cross-attention spline decoder using `(t, p0)` (`prior`) or `(t, p0, true_r, true_vr)` (`oracle`).
  - `polar_oracle` (`PolarOracleHead`): audio-free diagnostic decoder taking `(t, p0, true_r, true_vr)` and predicting angular spline `theta(t)` while enforcing exact `p(t) = r(t)[cos theta(t), sin theta(t)]` and `p(0) = p0`.

---

## 4. Phase A — Top-Level Baseline & Early Anti-Drift Runs (`runs/kinematics*`)

### Run 0: `runs/kinematics` (Root Baseline)

- **Role:** Original continuous-kinematics NeMo Conformer trained from scratch on `vs13_dopplersim_2d_5000`. All subsequent 22 runs descend from this run's weights and/or split.
- **Parent checkpoint:** None (scratch, `warm_start_report = None`).
- **Training epochs:** `1` → `73` (stopped via patience after epoch 73; best checkpoint at **epoch 43**; LR decayed from `3e-4` to `1.5e-4` at ep 43 and `4.6875e-6` by ep 73).
- **Exact `loss_weights` recorded in checkpoint:**
  `velocity=1.0, acceleration=0.3, integrated_position=0.2, direct_consistency=0.03, position_ce=0.05, velocity_ce=0.05, interval_acceleration=0.1, summary=0.1` (all other 11 terms = `0.0`).
- **Replication command (exact on current codebase):**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.run train \
    --data "$DATA_DIR" \
    --output runs/kinematics \
    --epochs 73 \
    --patience 30 \
    --lr 3e-4 \
    --seed 42 \
    --accumulation 4 \
    --selection velocity \
    --loss-weight integrated_position=0.2 \
    --loss-weight direct_consistency=0.03 \
    --loss-weight endpoint=0 \
    --loss-weight anchor_position=0 \
    --loss-weight interval_displacement=0 \
    --loss-weight direct_position=0 \
    --loss-weight direct_endpoint=0 \
    --loss-weight direct_endpoint_consistency=0 \
    --loss-weight velocity_bias=0 \
    --loss-weight average_velocity_vector=0 \
    --loss-weight range_profile=0 \
    --loss-weight radial_velocity=0 \
    --loss-weight jerk=0
  ```
- **Test evaluation command:**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.run evaluate \
    --data "$DATA_DIR" \
    --checkpoint runs/kinematics/best.pt \
    --partition test \
    --output runs/kinematics/test_metrics.json
  ```
- **Sample inference predictions present in `runs/kinematics/inference/`** (5 clips: `sample_00000`, `sample_00030`, `sample_00032`, `sample_00035`, `sample_00049`; each writes `.csv`, `.json`, `.npz`, `.png`):
  ```bash
  for s in sample_00000 sample_00030 sample_00032 sample_00035 sample_00049; do
    PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
    "$PY" -m kinematics.run predict \
      "$DATA_DIR/audio_clips/$s" \
      --checkpoint runs/kinematics/best.pt \
      --output "runs/kinematics/inference/$s"
  done
  ```
- **Recorded checkpoints & metrics:**
  - `best.pt` (ep 43, 21.85 MB): `sha256: fa7805b565ff0a83885ce36f2f2174c8b3ff58b87feaf437abb024e4a55fd64f`
  - `last.pt` (ep 73, 21.88 MB): `sha256: 051b83d39ac321ea0702ab3e9bbd703494a61a53b0518837a1836c13531080e1`
  - **Validation (ep 43, 833 clips):** `vx_mae=1.4183 m/s`, `vy_mae=1.4263 m/s` (mean `1.4223`), `integrated_ade=7.7766 m`, `direct_ade=4.9339 m`, `fde=12.7920 m`, `speed_mae=5.2966 km/h`.
  - **Test (`test_metrics.json`, ep 43, 834 clips):** `integrated_ade=7.8777 m`, `direct_ade=5.1281 m`, `fde=13.3550 m`, `vx_mae=1.4657 m/s`, `vy_mae=1.4118 m/s`, `ax_mae=0.8127 m/s²`, `ay_mae=0.8291 m/s²`, `speed_mae=5.1883 km/h`, `avg_speed_err=3.2770 km/h`, `avg_accel_err=0.3095 m/s²`.
  - Also contains `runs/kinematics/figures/` (`current_model_kinematics_fde_slide.{pdf,png}`, `current_model_results_comparison_slide.{pdf,png}`).

---

### Run 1: `runs/kinematics_drift_finetune` (Attempt 1 — Rejected)

- **Role:** Test full anti-drift objective resumed from `Run 0/last.pt` (ep 73).
- **Parent checkpoint:** `runs/kinematics/last.pt` (ep 73).
- **Training epochs:** Original CLI `--epochs 120`, manually stopped after **epoch 76** (trained ep 74–76; best ep **75**).
- **Optimizer LR in checkpoint:** `4.6875e-6` (note: original command omitted `--lr`, and at the time of Attempt 1 `--resume` kept the saved LR from `last.pt`; on the current `kinematics/run.py`, `--lr` always overwrites optimizer LR, so pass `--lr 4.6875e-6` explicitly!).
- **Exact `loss_weights` recorded in checkpoint:**
  `velocity=1.0, acceleration=0.3, integrated_position=0.2, endpoint=0.25, anchor_position=0.15, interval_displacement=0.15, direct_consistency=0.03, direct_endpoint_consistency=0.1, velocity_bias=0.2, average_velocity_vector=0.15, range_profile=0.1, radial_velocity=0.08, jerk=0.03, position_ce=0.05, velocity_ce=0.05, interval_acceleration=0.1, summary=0.1` (`direct_position=0, direct_endpoint=0`).
- **Replication command (exact on current codebase):**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.run train \
    --data "$DATA_DIR" \
    --resume runs/kinematics/last.pt \
    --output runs/kinematics_drift_finetune \
    --epochs 76 \
    --selection drift \
    --lr 4.6875e-6 \
    --accumulation 4 \
    --loss-weight direct_position=0 \
    --loss-weight direct_endpoint=0
  ```
- **Recorded checkpoints & metrics:**
  - `best.pt` (ep 75, 21.88 MB): `sha256: c1ec3afbd4655eeeaae3180e5a7a819872740a30f455acd10b10ec49f86e9fde`
  - `last.pt` (ep 76, 21.88 MB): `sha256: ed71cccbfa7aebb49c63b778f10f1f5b79ce5cac4aa00d900de6de3b6bf37a7e`
  - **Validation:** ep 74 `int_ade=8.4268 m, fde=13.7054 m`; ep 75 (best) `int_ade=8.1794 m, dir_ade=4.5136 m, fde=13.1409 m, vbias=1.3161 m/s`; ep 76 `int_ade=8.3811 m, fde=13.5173 m`. No test eval (rejected).

---

### Run 2: `runs/kinematics_drift_best_finetune` (Attempt 2 — Rejected)

- **Role:** Test full anti-drift objective resumed from `Run 0/best.pt` (ep 43) with `--lr 1e-4`.
- **Parent checkpoint:** `runs/kinematics/best.pt` (ep 43).
- **Training epochs:** Original CLI `--epochs 80`, manually stopped after **epoch 44** (1 epoch; best ep **44**).
- **Exact `loss_weights` recorded in checkpoint:** Same 17-term full anti-drift set as Run 1 (`integrated_position=0.2, direct_consistency=0.03, direct_position=0, direct_endpoint=0`).
- **Replication command (exact on current codebase):**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.run train \
    --data "$DATA_DIR" \
    --resume runs/kinematics/best.pt \
    --output runs/kinematics_drift_best_finetune \
    --epochs 44 \
    --selection drift \
    --lr 1e-4 \
    --accumulation 4 \
    --loss-weight direct_position=0 \
    --loss-weight direct_endpoint=0
  ```
- **Recorded checkpoints & metrics:**
  - `best.pt` (ep 44, 21.85 MB): `sha256: 98f648b0a6935cb73d09699a9b2843147f5097a9e51f64da77a50c3b6b8a3955`
  - `last.pt` (ep 44, 21.85 MB): `sha256: 2e804a77c37e1ce80b1c10c7784639d7146874af7b7fa5b43984a28210d4569e`
  - **Validation:** ep 44 `int_ade=8.8926 m, dir_ade=5.1269 m, fde=14.9268 m, vx=1.6315 m/s, vy=1.4861 m/s, vbias=1.4950 m/s`. No test eval (rejected).

---

### Run 3: `runs/kinematics_drift_endpoint_bias` (Attempt 3 — Accepted, Phase A Best)

- **Role:** Conservative endpoint + velocity-bias fine-tune from `Run 0/best.pt`. Disables anchor, interval displacement, range, radial, and jerk terms. Required parent for `Run 4`, `Sweep B1`, and `Run 5` (and thus the entire downstream direct + research chain).
- **Parent checkpoint:** `runs/kinematics/best.pt` (ep 43).
- **Training epochs:** Original CLI `--epochs 70`, manually stopped after **epoch 46** (trained ep 44–46; best ep **45**).
- **Replication command (exact on current codebase):**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.run train \
    --data "$DATA_DIR" \
    --resume runs/kinematics/best.pt \
    --output runs/kinematics_drift_endpoint_bias \
    --epochs 46 \
    --selection fde \
    --lr 3e-5 \
    --accumulation 4 \
    --loss-weight endpoint=0.08 \
    --loss-weight anchor_position=0 \
    --loss-weight interval_displacement=0 \
    --loss-weight direct_position=0 \
    --loss-weight direct_endpoint=0 \
    --loss-weight direct_endpoint_consistency=0.05 \
    --loss-weight velocity_bias=0.08 \
    --loss-weight average_velocity_vector=0.08 \
    --loss-weight range_profile=0 \
    --loss-weight radial_velocity=0 \
    --loss-weight jerk=0
  ```
- **Test evaluation command:**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.run evaluate \
    --data "$DATA_DIR" \
    --checkpoint runs/kinematics_drift_endpoint_bias/best.pt \
    --partition test \
    --output runs/kinematics_drift_endpoint_bias/test_metrics.json
  ```
- **Recorded checkpoints & metrics:**
  - `best.pt` (ep 45, 21.85 MB): `sha256: 040d18905ea5c80474e9868b2cc627d8fa77c7a74505128a7cee448a6fd0eef8`
  - `last.pt` (ep 46, 21.86 MB): `sha256: 83f10a56c00b79f061f990915baedc8e153f00052d37ca80c823cf01b670ca05`
  - **Validation:** ep 44 `int_ade=7.7010 m, fde=12.7457 m`; ep 45 (best) `int_ade=7.5772 m, dir_ade=4.5384 m, fde=11.9777 m, vbias=1.1996 m/s`; ep 46 `int_ade=7.8829 m, fde=12.8247 m`.
  - **Test (`test_metrics.json`, ep 45, 834 clips):** `integrated_ade=6.9195 m`, `direct_ade=4.6541 m`, `fde=11.9226 m`, `vx_mae=1.3910 m/s`, `vy_mae=1.4128 m/s`, `ax_mae=0.8019 m/s²`, `ay_mae=0.8177 m/s²`, `speed_mae=5.0066 km/h`, `endpoint_x=7.4399 m`, `endpoint_y=7.7657 m`, `velocity_bias_norm=1.1941 m/s`, `avg_speed_err=2.8100 km/h`, `avg_accel_err=0.3053 m/s²`.

---

## 5. Phase B — Drift & Direct-Position Ablation Chain (`runs/ablations/`)

> All training runs in Phase B were launched via `python -m kinematics.ablation_runner`, which runs `kinematics.run train` (logging to `runs/drift_ablation_logs/<name>_train.log`), records JSONL entries in `runs/drift_ablation_manifest.jsonl`, and upon completion runs `kinematics.run evaluate --partition test` (logging to `<name>_test.log` and writing `<output>/test_metrics.json`).

### Run 4: `runs/ablations/stage2_integrated_endpoint_bias` (Attempt 4 — Rejected)

- **Role:** Stage-2 continuation from `Run 3/best.pt` with stronger integrated-position and endpoint pressure.
- **Parent checkpoint:** `runs/kinematics_drift_endpoint_bias/best.pt` (ep 45).
- **Training epochs:** Original CLI `--epochs 48`, manually stopped after **epoch 47** (trained ep 46–47; neither improved over ep 45, so `best.pt` stayed identical to `Run 3/best.pt`).
- **Replication command (exact on current codebase):**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.ablation_runner \
    --name stage2_integrated_endpoint_bias \
    --data "$DATA_DIR" \
    --resume runs/kinematics_drift_endpoint_bias/best.pt \
    --output runs/ablations/stage2_integrated_endpoint_bias \
    --epochs 47 \
    --selection fde \
    --lr 2e-5 \
    --accumulation 4 \
    --loss-weight integrated_position=0.35 \
    --loss-weight endpoint=0.12 \
    --loss-weight anchor_position=0 \
    --loss-weight interval_displacement=0 \
    --loss-weight direct_position=0 \
    --loss-weight direct_endpoint=0 \
    --loss-weight direct_consistency=0.08 \
    --loss-weight direct_endpoint_consistency=0.08 \
    --loss-weight velocity_bias=0.08 \
    --loss-weight average_velocity_vector=0.08 \
    --loss-weight range_profile=0 \
    --loss-weight radial_velocity=0 \
    --loss-weight jerk=0
  ```
- **Recorded checkpoints & metrics:**
  - `best.pt` (ep 45, copied from Run 3): `sha256: 040d18905ea5c80474e9868b2cc627d8fa77c7a74505128a7cee448a6fd0eef8`
  - `last.pt` (ep 47, 21.86 MB): `sha256: c80fc55bab2028bfd63c8672b5d22d37e3f4cd06647190d4224a78d18c33167e`
  - **Validation:** ep 46 `int_ade=7.6551 m, fde=12.4896 m`; ep 47 `int_ade=8.1315 m, fde=12.9728 m`. No test eval (rejected).

---

### Sweep B1: `runs/ablations/blend_scan_endpoint_bias.json` (Attempt 5)

- **Role:** No-training validation scan of `p_blend = (1 - alpha) * p_integrated + alpha * p_direct` over `alpha ∈ [0.0, 1.0]` step `0.05` on `Run 3/best.pt`, selecting `alpha` on validation FDE and reporting on test.
- **Replication command:**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.blend_scan \
    --data "$DATA_DIR" \
    --checkpoint runs/kinematics_drift_endpoint_bias/best.pt \
    --output runs/ablations/blend_scan_endpoint_bias.json \
    --step 0.05 \
    --score fde_m
  ```
- **Recorded result:** `chosen_alpha = 1.0` (100% direct head).
  - Val (`alpha=0.0` → `1.0`): ADE `7.5772 m` → `4.5384 m`, FDE `11.9777 m` → `9.8876 m`.
  - Test (`alpha=1.0`, 834 clips): ADE `4.6541 m`, FDE `8.9241 m`.

---

### Run 5: `runs/ablations/direct_position_head_finetune` (Attempt 6 — Accepted)

- **Role:** Introduces direct-position (`direct_position=0.6`) and direct-endpoint (`direct_endpoint=0.6`) regression supervision and switches checkpoint selection to `direct_fde`. Required parent for `Run 6`, `Sweeps B2–B3`, and `Run 7`.
- **Parent checkpoint:** `runs/kinematics_drift_endpoint_bias/best.pt` (ep 45).
- **Training epochs:** `46` → `52` (completed; best ep **50**; train wall time `2747.82 s`, eval `53.07 s`).
- **Replication command:**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.ablation_runner \
    --name direct_position_head_finetune \
    --data "$DATA_DIR" \
    --resume runs/kinematics_drift_endpoint_bias/best.pt \
    --output runs/ablations/direct_position_head_finetune \
    --epochs 52 \
    --selection direct_fde \
    --lr 5e-5 \
    --accumulation 4 \
    --loss-weight direct_position=0.6 \
    --loss-weight direct_endpoint=0.6 \
    --loss-weight direct_consistency=0.02 \
    --loss-weight direct_endpoint_consistency=0.02 \
    --loss-weight integrated_position=0.15 \
    --loss-weight endpoint=0.04 \
    --loss-weight velocity_bias=0.04 \
    --loss-weight average_velocity_vector=0.04 \
    --loss-weight anchor_position=0 \
    --loss-weight interval_displacement=0 \
    --loss-weight range_profile=0 \
    --loss-weight radial_velocity=0 \
    --loss-weight jerk=0
  ```
- **Recorded checkpoints & metrics:**
  - `best.pt` (ep 50, 21.86 MB): `sha256: 1d791c02b30ecc69ee32016b9b0d0a7e9cd2f35625090543974d6769af7483dc`
  - `last.pt` (ep 52, 21.87 MB): `sha256: f68c7cde9598757dd408be7dd8c20ef603405477f874b76f9302d8ee46dec905`
  - **Validation (best ep 50):** `int_ade=7.836 m`, `int_fde=12.966 m`, `direct_fde=8.4682 m` (LR halved by plateau scheduler to `2.5e-5` by ep 50).
  - **Test (`test_metrics.json`, ep 50, 834 clips):** `integrated_ade=6.5341 m`, `direct_ade=4.5804 m`, `fde=10.8870 m`, `direct_fde=7.9827 m`, `vx_mae=1.3526 m/s`, `vy_mae=1.3644 m/s`, `speed_mae=4.8479 km/h`, `velocity_bias_norm=1.0904 m/s`.

---

### Run 6: `runs/ablations/direct_endpoint_stage2` (Attempt 7 — Rejected)

- **Role:** Stronger direct-endpoint fine-tune from `Run 5/best.pt` (`direct_endpoint=1.2`, `lr=2e-5`).
- **Parent checkpoint:** `runs/ablations/direct_position_head_finetune/best.pt` (ep 50).
- **Training epochs:** `51` → `54` (completed; train wall time `1589.59 s`, eval `53.65 s`). No epoch beat Run 5 ep 50 (`direct_fde=8.4682 m`), so `best.pt` stayed byte-identical to `Run 5/best.pt`.
- **Replication command:**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.ablation_runner \
    --name direct_endpoint_stage2 \
    --data "$DATA_DIR" \
    --resume runs/ablations/direct_position_head_finetune/best.pt \
    --output runs/ablations/direct_endpoint_stage2 \
    --epochs 54 \
    --selection direct_fde \
    --lr 2e-5 \
    --accumulation 4 \
    --loss-weight direct_position=0.8 \
    --loss-weight direct_endpoint=1.2 \
    --loss-weight direct_consistency=0.01 \
    --loss-weight direct_endpoint_consistency=0.01 \
    --loss-weight integrated_position=0.1 \
    --loss-weight endpoint=0.02 \
    --loss-weight velocity_bias=0.03 \
    --loss-weight average_velocity_vector=0.03 \
    --loss-weight anchor_position=0 \
    --loss-weight interval_displacement=0 \
    --loss-weight range_profile=0 \
    --loss-weight radial_velocity=0 \
    --loss-weight jerk=0
  ```
- **Recorded checkpoints & metrics:**
  - `best.pt` (ep 50, identical to Run 5): `sha256: 1d791c02b30ecc69ee32016b9b0d0a7e9cd2f35625090543974d6769af7483dc`
  - `last.pt` (ep 54, 21.87 MB): `sha256: 5eb6f4630b6778c1281a182671f801b31b49fa660f8fec9a1338900958e67508`
  - **Validation:** ep 51–54 `direct_fde = 8.878, 9.497, 8.522, 8.538 m`. Test matches Run 5 ep 50.

---

### Sweeps B2–B3: Calibration on `Run 5` (Attempts 8–9)

Fit global post-hoc calibration on 833 validation direct-position predictions from `Run 5/best.pt` and apply to 834 test clips:

- **Sweep B2 (`direct_position_affine_calibration.json`, Attempt 8):**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.calibrate_positions \
    --data "$DATA_DIR" \
    --checkpoint runs/ablations/direct_position_head_finetune/best.pt \
    --output runs/ablations/direct_position_affine_calibration.json \
    --source direct --mode affine --ridge 0.0
  ```
  - Val: ADE `4.4456` → `4.1901 m`, FDE `8.4682` → `7.8237 m`. Test: ADE `4.5870` → `4.4048 m`, FDE `7.9827` → `7.6844 m`.
- **Sweep B3 (`direct_position_quadratic_calibration.json`, Attempt 9):**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.calibrate_positions \
    --data "$DATA_DIR" \
    --checkpoint runs/ablations/direct_position_head_finetune/best.pt \
    --output runs/ablations/direct_position_quadratic_calibration.json \
    --source direct --mode quadratic --ridge 0.0
  ```
  - Val: ADE `4.4456` → `4.1866 m`, FDE `8.4682` → `7.8220 m`. Test: ADE `4.5870` → `4.4034 m`, FDE `7.9827` → `7.6908 m`.

---

### Run 7: `runs/ablations/direct_ade_stage3` (Attempt 10 — Accepted)

- **Role:** Direct-ADE continuation from `Run 5/best.pt` (`direct_position=1.2`, `direct_endpoint=0.4`, `--selection direct_ade`). Required parent for `Run 8`.
- **Parent checkpoint:** `runs/ablations/direct_position_head_finetune/best.pt` (ep 50).
- **Training epochs:** Original CLI `--epochs 55`, stopped after **epoch 53** (best ep **53**; test evaluated manually via `kinematics.run evaluate`).
- **Replication command:**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.ablation_runner \
    --name direct_ade_stage3 \
    --data "$DATA_DIR" \
    --resume runs/ablations/direct_position_head_finetune/best.pt \
    --output runs/ablations/direct_ade_stage3 \
    --epochs 53 \
    --selection direct_ade \
    --lr 1e-5 \
    --accumulation 4 \
    --loss-weight direct_position=1.2 \
    --loss-weight direct_endpoint=0.4 \
    --loss-weight direct_consistency=0.01 \
    --loss-weight direct_endpoint_consistency=0.01 \
    --loss-weight integrated_position=0.08 \
    --loss-weight endpoint=0.01 \
    --loss-weight velocity_bias=0.02 \
    --loss-weight average_velocity_vector=0.02 \
    --loss-weight anchor_position=0 \
    --loss-weight interval_displacement=0 \
    --loss-weight range_profile=0 \
    --loss-weight radial_velocity=0 \
    --loss-weight jerk=0
  ```
- **Recorded checkpoints & metrics:**
  - `best.pt` (ep 53, 21.87 MB): `sha256: 8f0e2f438d1eecc51f82fcc27f09944314816ed26e785f5907231e4bf9a9acc3`
  - `last.pt` (ep 53, 21.87 MB): `sha256: 08a56a1775a860dbc224c8cf517b9cd57b3213766c0d00b433399110254bcb66`
  - **Validation:** ep 51 `dir_ade=4.357 m`; ep 52 `4.500 m`; ep 53 (best) `int_ade=7.700 m, int_fde=12.823 m, dir_ade=4.308 m, dir_fde=8.676 m`.
  - **Test (`test_metrics.json`, ep 53, 834 clips):** `integrated_ade=6.4371 m`, `direct_ade=4.5057 m`, `fde=10.8733 m`, `direct_fde=8.0166 m`, `vx_mae=1.3382 m/s`, `vy_mae=1.3493 m/s`, `speed_mae=4.7773 km/h`.

---

### Run 8: `runs/ablations/direct_combo_stage1` (Attempt 11 — Accepted)

- **Role:** Combined direct ADE+FDE selection (`direct_combo = direct_ade_m + 0.5 * direct_fde_m`) resumed from `Run 7/best.pt`. Best raw test Direct ADE (`4.4629 m`) and Integrated ADE (`6.4347 m`) among Phase A/B runs; required parent for `Sweeps B4–B9` and `Run 9`.
- **Parent checkpoint:** `runs/ablations/direct_ade_stage3/best.pt` (ep 53).
- **Training epochs:** `54` → `58` (completed; best ep **56**; train wall time `1131.64 s`, eval `29.57 s`; LR halved to `4e-6` by ep 56).
- **Replication command:**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.ablation_runner \
    --name direct_combo_stage1 \
    --data "$DATA_DIR" \
    --resume runs/ablations/direct_ade_stage3/best.pt \
    --output runs/ablations/direct_combo_stage1 \
    --epochs 58 \
    --selection direct_combo \
    --lr 8e-6 \
    --accumulation 4 \
    --loss-weight direct_position=1.0 \
    --loss-weight direct_endpoint=0.8 \
    --loss-weight direct_consistency=0.01 \
    --loss-weight direct_endpoint_consistency=0.02 \
    --loss-weight integrated_position=0.06 \
    --loss-weight endpoint=0.01 \
    --loss-weight velocity_bias=0.02 \
    --loss-weight average_velocity_vector=0.02 \
    --loss-weight anchor_position=0 \
    --loss-weight interval_displacement=0 \
    --loss-weight range_profile=0 \
    --loss-weight radial_velocity=0 \
    --loss-weight jerk=0
  ```
- **Recorded checkpoints & metrics:**
  - `best.pt` (ep 56, 21.88 MB): `sha256: aa6b7984c753564837c80bb472b6eea9005b6528437e61a6b03c8058771e4e1d`
  - `last.pt` (ep 58, 21.88 MB): `sha256: c8648039da7d1b2b0d7696cf103ec443315a88f74919ee754e4f789e49334714`
  - **Validation (best ep 56):** `direct_combo=8.6939`, `int_ade=7.938 m`, `int_fde=13.113 m`.
  - **Test (`test_metrics.json`, ep 56, 834 clips):** `integrated_ade=6.4347 m`, `direct_ade=4.4629 m`, `fde=10.8554 m`, `direct_fde=7.9550 m`, `vx_mae=1.3302 m/s`, `vy_mae=1.3485 m/s`, `speed_mae=4.7730 km/h`, `velocity_bias_norm=1.0872 m/s`.

---

### Sweeps B4–B9: 6-Variant Calibration Sweep on `Run 8` (Attempt 12)

All 6 sweeps calibrate `runs/ablations/direct_combo_stage1/best.pt` (`--source direct`; pre-calibration Val ADE `4.3427 m` / FDE `8.7180 m`, Test ADE `4.4692 m` / FDE `7.9550 m`):

```bash
# Sweep B4: absolute affine (Val 4.1468/7.9531 -> Test 4.3298/7.4830 m)
PYTHONPATH=. "$PY" -m kinematics.calibrate_positions --data "$DATA_DIR" \
  --checkpoint runs/ablations/direct_combo_stage1/best.pt \
  --output runs/ablations/direct_combo_stage1_affine_calibration.json \
  --source direct --mode affine --ridge 0.0

# Sweep B5: p0-relative affine (Val 4.2035/7.8786 -> Test 4.5445/7.3412 m)
PYTHONPATH=. "$PY" -m kinematics.calibrate_positions --data "$DATA_DIR" \
  --checkpoint runs/ablations/direct_combo_stage1/best.pt \
  --output runs/ablations/direct_combo_stage1_p0_affine_calibration.json \
  --source direct --mode affine --relative-p0 --ridge 0.0

# Sweep B6: p0-relative quadratic ridge (Val 4.1953/7.8124 -> Test 4.5501/7.3597 m)
PYTHONPATH=. "$PY" -m kinematics.calibrate_positions --data "$DATA_DIR" \
  --checkpoint runs/ablations/direct_combo_stage1/best.pt \
  --output runs/ablations/direct_combo_stage1_p0_quadratic_ridge_calibration.json \
  --source direct --mode quadratic --relative-p0 --ridge 0.001

# Sweep B7: absolute affine_time ridge (Val 4.1337/7.7869 -> Test 4.3443/7.3799 m)
PYTHONPATH=. "$PY" -m kinematics.calibrate_positions --data "$DATA_DIR" \
  --checkpoint runs/ablations/direct_combo_stage1/best.pt \
  --output runs/ablations/direct_combo_stage1_affine_time_calibration.json \
  --source direct --mode affine_time --ridge 0.001

# Sweep B8: p0-relative affine_time ridge (Val 4.1495/7.7926 -> Test 4.5394/7.4065 m)
PYTHONPATH=. "$PY" -m kinematics.calibrate_positions --data "$DATA_DIR" \
  --checkpoint runs/ablations/direct_combo_stage1/best.pt \
  --output runs/ablations/direct_combo_stage1_p0_affine_time_calibration.json \
  --source direct --mode affine_time --relative-p0 --ridge 0.001

# Sweep B9: absolute quadratic_time ridge (Val 4.1262/7.7388 -> Test 4.3521/7.4251 m)
PYTHONPATH=. "$PY" -m kinematics.calibrate_positions --data "$DATA_DIR" \
  --checkpoint runs/ablations/direct_combo_stage1/best.pt \
  --output runs/ablations/direct_combo_stage1_quadratic_time_ridge_calibration.json \
  --source direct --mode quadratic_time --ridge 0.01
```

---

### Run 9: `runs/ablations/direct_endpoint_stage3` (Attempt 13 — **Frozen Research Base Checkpoint**)

- **Role:** Endpoint-focused fine-tune from `Run 8/best.pt`. Achieves best raw test Direct FDE (`7.8124 m`) among Phase A/B runs and serves as the **mandatory `--base-checkpoint` for all 12 Phase C research runs (`Runs 11–22`) and all 5 audits (`Audits C1–C5`)**.
- **Parent checkpoint:** `runs/ablations/direct_combo_stage1/best.pt` (ep 56).
- **Training epochs:** `57` → `62` (completed; best ep **61**; train wall time `1341.79 s`, eval `29.52 s`; LR halved to `2.5e-6` by ep 61).
- **Replication command:**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.ablation_runner \
    --name direct_endpoint_stage3 \
    --data "$DATA_DIR" \
    --resume runs/ablations/direct_combo_stage1/best.pt \
    --output runs/ablations/direct_endpoint_stage3 \
    --epochs 62 \
    --selection direct_fde \
    --lr 5e-6 \
    --accumulation 4 \
    --loss-weight direct_position=0.8 \
    --loss-weight direct_endpoint=1.2 \
    --loss-weight direct_consistency=0.01 \
    --loss-weight direct_endpoint_consistency=0.03 \
    --loss-weight integrated_position=0.04 \
    --loss-weight endpoint=0.01 \
    --loss-weight velocity_bias=0.015 \
    --loss-weight average_velocity_vector=0.015 \
    --loss-weight anchor_position=0 \
    --loss-weight interval_displacement=0 \
    --loss-weight range_profile=0 \
    --loss-weight radial_velocity=0 \
    --loss-weight jerk=0
  ```
- **Recorded checkpoints & metrics:**
  - `best.pt` (ep 61, 21.89 MB): `sha256: 043e068884296c196c0cb98577ef6fdde2a61297dbfc6e18ef621a4fa2ffebee`
  - `last.pt` (ep 62, 21.89 MB): `sha256: fbb756bcec6a58c97a76eabb09e880fb75d7446c733f64d388f879c31aa53564`
  - **Validation (best ep 61, 833 clips):** `direct_ade=4.3313 m` (time-weighted; `4.3389 m` unweighted), `direct_fde=8.5574 m`, `int_ade=7.741 m`, `int_fde=12.683 m`, `initial_error_m=6.6539 m`.
  - **Test (`test_metrics.json`, ep 61, 834 clips):** `integrated_ade=6.5449 m`, `direct_ade=4.4881 m`, `fde=10.9543 m`, `direct_fde=7.8124 m`, `vx_mae=1.3365 m/s`, `vy_mae=1.3541 m/s`, `speed_mae=4.7809 km/h`, `velocity_bias_norm=1.0971 m/s`.

#### Sweeps B10–B11: Calibration on `Run 9` (Attempt 13)

```bash
# Sweep B10: absolute affine (Val 4.1429/7.8819 -> Test 4.3517/7.4606 m)
PYTHONPATH=. "$PY" -m kinematics.calibrate_positions --data "$DATA_DIR" \
  --checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
  --output runs/ablations/direct_endpoint_stage3_affine_calibration.json \
  --source direct --mode affine --ridge 0.0

# Sweep B11: p0-relative affine (Val 4.2125/7.8321 -> Test 4.5750/7.3373 m — best calibrated FDE)
PYTHONPATH=. "$PY" -m kinematics.calibrate_positions --data "$DATA_DIR" \
  --checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
  --output runs/ablations/direct_endpoint_stage3_p0_affine_calibration.json \
  --source direct --mode affine --relative-p0 --ridge 0.0
```

---

### Run 10: `runs/ablations/direct_combo_stage2` (Attempt 14 — Rejected)

- **Role:** Balanced `direct_combo` recovery attempt from `Run 9/best.pt`.
- **Parent checkpoint:** `runs/ablations/direct_endpoint_stage3/best.pt` (ep 61).
- **Training epochs:** `62` → `66` (completed; best ep **64**; train wall time `1109.89 s`, eval `29.17 s`).
- **Replication command:**
  ```bash
  PYTHONPATH=. MPLCONFIGDIR="$MPLCONFIGDIR" \
  "$PY" -m kinematics.ablation_runner \
    --name direct_combo_stage2 \
    --data "$DATA_DIR" \
    --resume runs/ablations/direct_endpoint_stage3/best.pt \
    --output runs/ablations/direct_combo_stage2 \
    --epochs 66 \
    --selection direct_combo \
    --lr 3e-6 \
    --accumulation 4 \
    --loss-weight direct_position=1.2 \
    --loss-weight direct_endpoint=0.9 \
    --loss-weight direct_consistency=0.01 \
    --loss-weight direct_endpoint_consistency=0.02 \
    --loss-weight integrated_position=0.05 \
    --loss-weight endpoint=0.01 \
    --loss-weight velocity_bias=0.015 \
    --loss-weight average_velocity_vector=0.015 \
    --loss-weight anchor_position=0 \
    --loss-weight interval_displacement=0 \
    --loss-weight range_profile=0 \
    --loss-weight radial_velocity=0 \
    --loss-weight jerk=0
  ```
- **Recorded checkpoints & metrics:**
  - `best.pt` (ep 64, 21.89 MB): `sha256: 8f0b1f9bce8d20ed0bf07ca64d9a19aa9b44b6d22a185f95c9332e387aac16cf`
  - `last.pt` (ep 66, 21.89 MB): `sha256: 8a70970537f3f4229873d3126bd5cd4f4b1c1d63d414cf2481dd8e356c6d0c06`
  - **Validation (best ep 64):** `direct_combo=8.6816`, `int_ade=7.856 m`, `int_fde=12.994 m`.
  - **Test (`test_metrics.json`, ep 64, 834 clips):** `integrated_ade=6.5302 m`, `direct_ade=4.4927 m`, `fde=11.0285 m`, `direct_fde=8.0368 m`, `vx_mae=1.3381 m/s`, `vy_mae=1.3527 m/s` (regressed vs Run 9).

---

## 6. Phase C — Research Bundle Batches 1–4 (`runs/ablations/research_*`)

> **Shared conventions for all Phase C runs (`Runs 11–22`):**
> - **Architecture tag:** `doppler_research_v1`
> - **Base checkpoint (`--base-checkpoint`):** `runs/ablations/direct_endpoint_stage3/best.pt` (`Run 9`, `sha256: 043e068884296c196c0cb98577ef6fdde2a61297dbfc6e18ef621a4fa2ffebee`)
> - **Frozen backbone:** `--unfreeze-top 0` on all 12 runs (for `prior`, `oracle`, `polar_oracle`, no encoder is loaded at all).
> - **Shared defaults (when omitted on CLI):** `--layers 2 --steps 3 --primitives 8 --patience 8 --lr 3e-4 --accumulation 4 --seed 42 --feature-cache runs/research_feature_cache`.
> - **Selection metric:** `val_ade / 2 + val_fde / 6` (on validation set, or on the 32 training clips when `--overfit-clips 32`).
> - **Test split policy:** Test split (834 clips) was **never opened** in Phase C.
> - **Unit/contract verification:** Before running Phase C, verify `PYTHONPATH=. "$PY" -m unittest discover -s research_handoff/tests -v` passes (`16/16`).

### Audits C1–C2 (Batch 1 Pre-Training Diagnostics)

- **Audit C1 — Spline Capacity & Delay Audit (`runs/ablations/research_capacity_audit.json`):**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.audit \
    --data "$DATA_DIR" \
    --checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --output runs/ablations/research_capacity_audit.json \
    --controls 8 16 32
  ```
  - **Recorded targets:** `split_hash = 6bd10430...`, `source_groups = {train: 8, val: 2, test: 2}`, `identical_motion_schedules_train_val = 0`; train spline fit ADE/FDE: `8` knots = `0.1157 / 0.1965 m`, `16` knots = `0.0104 / 0.0102 m`, `32` knots = `0.0010 / 0.0004 m`; `selected_controls = 8`, val reconstruction = `0.1163 / 0.1977 m`; median `delay_p50_s = 0.1467 s`, max `delay_max_s = 0.5265 s`, median `motion_during_delay_p95_m = 5.3201 m`.

- **Audit C2 — Ideal-Monopole Ambiguity Bound (`runs/ablations/research_ideal_ambiguity.json`):**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.ambiguity \
    --data "$DATA_DIR" \
    --checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --output runs/ablations/research_ideal_ambiguity.json \
    --angle-deg 15.0 --max-speed 30.0 --max-acceleration 5.0
  ```
  - **Recorded targets:** 833 val clips, `15` pass broad kinematic bounds; all-clip mean equal-pair lower bound ADE `1.3276 m` / FDE `12.2279 m`; bound-passing subset mean ADE `0.7959 m` / FDE `6.5609 m`.

---

### Runs 11–15 (Batch 1 — 32-Clip Overfit Gate, Runs 1–5 of 12)

All 5 runs verify that the `residual` (`TrajectoryHead`) spline head can memorize 32 training clips (`--overfit-clips 32`, evaluated on those same 32 clips as `train-debug`).

#### Run 11: `runs/ablations/research_overfit32`
- **Config:** `kind=residual, controls=8, width=128, layers=2, epochs=10, lr=3e-4, overfit_clips=32` (`435,959` head params).
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.train \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --output runs/ablations/research_overfit32 \
    --name research_overfit32 \
    --kind residual --controls 8 --width 128 --epochs 10 --overfit-clips 32
  ```
- **Recorded:** ep 10/10, 80 steps, `23.20 s`; `best.pt` `sha256: c5b45232ad03aca24cfe57703b7d1ddcbacf5aed36153bd34bc7a025ab60dbc4`; train-debug ADE `4.6509 m`, FDE `7.4120 m`, score `3.5608`.

#### Run 12: `runs/ablations/research_overfit32_c8_stage2`
- **Parent:** `--init-head runs/ablations/research_overfit32/best.pt`.
- **Config:** `kind=residual, controls=8, width=128, layers=2, epochs=50, lr=3e-4, overfit_clips=32`.
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.train \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --init-head runs/ablations/research_overfit32/best.pt \
    --output runs/ablations/research_overfit32_c8_stage2 \
    --name research_overfit32_c8_stage2 \
    --kind residual --controls 8 --width 128 --epochs 50 --overfit-clips 32
  ```
- **Recorded:** ep 50/50, 400 steps, `87.05 s`; `best.pt` `sha256: 46b80e3cc2f4f0ef7470d759d4728834831e513c410e5bac8c71efe7f9217e9b`; train-debug ADE `2.3000 m`, FDE `1.7719 m`, score `1.4453`.

#### Run 13: `runs/ablations/research_overfit32_c16_w256`
- **Config:** `kind=residual, controls=16, width=256, layers=2, epochs=80, lr=5e-4, overfit_clips=32` (`1,693,047` head params).
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.train \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --output runs/ablations/research_overfit32_c16_w256 \
    --name research_overfit32_c16_w256 \
    --kind residual --controls 16 --width 256 --epochs 80 --overfit-clips 32 --lr 5e-4
  ```
- **Recorded:** ep 80/80, 640 steps, `151.49 s`; `best.pt` `sha256: 262d76d100dc5de7e8425677e58b1b3e0ea99ed55b429bb0e4e6efb14aa5b9b4`; train-debug ADE `1.1726 m`, FDE `0.1921 m`, score `0.6183`.

#### Run 14: `runs/ablations/research_overfit32_c16_w256_stage2`
- **Parent:** `--init-head runs/ablations/research_overfit32_c16_w256/best.pt`.
- **Config:** `kind=residual, controls=16, width=256, layers=2, epochs=40, lr=1e-4, overfit_clips=32`.
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.train \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --init-head runs/ablations/research_overfit32_c16_w256/best.pt \
    --output runs/ablations/research_overfit32_c16_w256_stage2 \
    --name research_overfit32_c16_w256_stage2 \
    --kind residual --controls 16 --width 256 --epochs 40 --overfit-clips 32 --lr 1e-4
  ```
- **Recorded:** ep 40/40, 320 steps, `78.59 s`; `best.pt` `sha256: de5014e80b42734db354cb8be054be1f40571fa1d47e4948ca671be15eb9c598`; train-debug ADE `1.0335 m`, FDE `0.1499 m`, score `0.5417`.

#### Run 15: `runs/ablations/research_overfit32_c16_w256_stage3`
- **Parent:** `--init-head runs/ablations/research_overfit32_c16_w256_stage2/best.pt`.
- **Config:** `kind=residual, controls=16, width=256, layers=2, epochs=25, lr=5e-5, overfit_clips=32`.
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.train \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --init-head runs/ablations/research_overfit32_c16_w256_stage2/best.pt \
    --output runs/ablations/research_overfit32_c16_w256_stage3 \
    --name research_overfit32_c16_w256_stage3 \
    --kind residual --controls 16 --width 256 --epochs 25 --overfit-clips 32 --lr 5e-5
  ```
- **Recorded:** ep 25/25, 200 steps, `51.14 s`; `best.pt` `sha256: 6b47fdc4556ac42ea44ef7f5e06493231f894b0b8e8c051f916cf663140d395a`; train-debug ADE `0.9660 m`, FDE `0.2234 m`, score `0.5203` (**gate passed: < 1.0 m ADE**).

---

### Runs 16–18 (Batch 2 — Full-Dataset Prior, Radial Oracle & Residual Spline, Runs 6–8 of 12)

#### Run 16: `runs/ablations/research_prior_s42_c16_w256` (Audio-Free `p0` Prior Bound)
- **Role:** Diagnostic lower-information baseline (`CueDecoder`, `use_radial=False`, `1,587,202` head params); receives only `(t, p0)` — no audio, no NeMo encoder.
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.train \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --output runs/ablations/research_prior_s42_c16_w256 \
    --name research_prior_s42_c16_w256 \
    --kind prior --controls 16 --width 256 --epochs 25
  ```
- **Recorded:** 25 epochs (best ep **18**), 20,850 steps (best at 15,012), `1673.21 s`; `best.pt` `sha256: 22b988b5b602ff509dc164bf6046554d8bb663fc0cb20359353254328a5b53df`.
  - **Val (833 clips):** ADE `10.5366 m`, FDE `15.9045 m`, score `7.9190`, Q1–Q4 ADE `4.3411 / 9.9315 / 13.0497 / 14.8553 m`.

#### Run 17: `runs/ablations/research_oracle_s42_c16_w256` (Audio-Free Radial Cue Oracle)
- **Role:** Diagnostic upper-bound proxy (`CueDecoder`, `use_radial=True`, `1,587,714` head params); receives label-derived `(t, p0, r(t), v_r(t))` — no audio, not deployable.
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.train \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --output runs/ablations/research_oracle_s42_c16_w256 \
    --name research_oracle_s42_c16_w256 \
    --kind oracle --controls 16 --width 256 --epochs 25
  ```
- **Recorded:** 25 epochs (best ep **25**), 20,850 steps, `1580.88 s`; `best.pt` `sha256: f3cc2e2a1d7ba5ccdc9c21cd01490aa6eb54f7466c8d90c07a732ccda05094f8`.
  - **Val (833 clips):** ADE `3.4225 m`, FDE `7.4305 m`, score `2.9497`, Range MAE `1.5080 m`, Bearing MAE `3.7982°`, Q1–Q4 ADE `1.8112 / 2.6859 / 3.3810 / 5.8381 m`.

#### Run 18: `runs/ablations/research_residual_s42_c16_w256` (Batch 2 Residual Spline)
- **Role:** First full-dataset deployable research head (`TrajectoryHead`, `kind=residual`, `1,693,047` head params, frozen `Run 9` NeMo Conformer). Later diagnosed in Audit C3 as suffering from anchored `direct[0]` bias propagation (`anchored` baseline ADE = `8.1284 m`).
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.train \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --output runs/ablations/research_residual_s42_c16_w256 \
    --name research_residual_s42_c16_w256 \
    --kind residual --controls 16 --width 256 --epochs 25 --lr 3e-4
  ```
- **Recorded:** 25 epochs (best ep **25**), 20,850 steps, `5453.43 s`; `best.pt` `sha256: a4b4078511fc4bd5b3b2639130fe1fd0b9823c9932314740ab148c8a46a3633f`.
  - **Val (833 clips):** ADE `4.9634 m`, FDE `8.5085 m`, score `3.8998`, Range MAE `2.3646 m`, Bearing MAE `5.7795°`, Q1–Q4 ADE `3.7027 / 5.0311 / 4.6397 / 6.4955 m`.

---

### Audit C3: `runs/ablations/research_batch3_matched_audit/` (Batch 3 Matched Validation Audit)

- **Role:** Compares base `Run 9` no-training post-processors (`direct`, `anchored`, `taper_0p25s`, `spline_free`, `spline_p0`, plus label-using `oracle_residual_fit` and `oracle_smooth_fit`) against `Run 18` and `Run 17` on all 833 validation clips.
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.batch3_audit \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --research-checkpoints \
      runs/ablations/research_residual_s42_c16_w256/best.pt \
      runs/ablations/research_oracle_s42_c16_w256/best.pt \
    --controls 16 \
    --output runs/ablations/research_batch3_matched_audit
  ```
- **Key recorded validation results (ADE / FDE):** `direct` `4.3313 / 8.5574 m` (`init_err=6.6539 m`), `anchored` `8.1284 / 12.3549 m`, `taper_0p25s` `4.2470 / 8.5574 m`, `spline_free` `4.3102 / 8.4574 m`, `spline_p0` `4.2682 / 8.4468 m`, `oracle_residual_fit` `0.3776 / 0.7417 m`, `oracle_smooth_fit` `0.0105 / 0.0123 m`, `Run 18 (residual)` `4.9634 / 8.5085 m`, `Run 17 (oracle)` `3.4225 / 7.4305 m`.

---

### Run 19: `runs/ablations/research_smooth_residual_b3_s42` (Batch 4, Run 9/12 — **BEST DEPLOYABLE MODEL**)

- **Role:** Trains `SmoothResidualHead` (`1,695,095` head params) atop frozen `Run 9` NeMo Conformer, eliminating `direct[0]` bias via `anchored_projection` and adding time-localized cross-attention. Achieves **best deployable validation ADE (`3.6378 m`) and FDE (`7.6294 m`) with exact `p0` (`initial_error_m = 0.0`)**. Required parent for `Audit C4`, `Run 20`, `Run 21`, and `Audit C5`.
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.train \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --output runs/ablations/research_smooth_residual_b3_s42 \
    --name research_smooth_residual_b3_s42 \
    --kind smooth_residual \
    --controls 16 --width 256 --layers 2 \
    --epochs 25 --patience 8 --lr 3e-4 --seed 42
  ```
- **Recorded checkpoints & metrics:**
  - `best.pt` (ep 21, 18.94 MB, 17,514 steps, LR `1.5e-4`): `sha256: b465faa01a05c6f9155c6beefa3fd3a78ee5b8410cd5b4055f42e9891badfd01`
  - `last.pt` (ep 25, 18.94 MB, 20,850 steps, LR `7.5e-5`): `sha256: 12fa52905902fbdf5c962efd1f9efd5ca4ed04510e9fbeb4bc60f45e5a16d1df`
  - Wall-clock duration: `5992.37 s` (25 epochs).
  - **Validation (best ep 21, 833 clips):** ADE **`3.6378 m`**, FDE **`7.6294 m`**, score `3.0905`, `initial_error_m = 0.0`, Range MAE `1.3731 m`, Range FDE `2.6765 m`, Bearing MAE `4.2690°`, Radial MAE `1.3921 m`, Tangential MAE `3.0710 m`, Q1–Q4 ADE `2.5082 / 2.9414 / 3.3083 / 5.8183 m`.
  - **Per validation source group:** `7f5d9ccc` (416 clips): ADE `4.1623 m` / FDE `8.4019 m`; `cb588e06` (417 clips): ADE `3.1145 m` / FDE `6.8588 m`.

---

### Audit C4: `runs/ablations/research_batch4_smooth_audit/`

- **Role:** Matched validation audit immediately after `Run 19` completes.
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.batch3_audit \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --research-checkpoints runs/ablations/research_smooth_residual_b3_s42/best.pt \
    --controls 16 \
    --output runs/ablations/research_batch4_smooth_audit
  ```

---

### Runs 20–21 (Batch 4, Runs 10–11/12 — Matched Backward-Closure Ablation)

Both runs initialize identically from `Run 19/best.pt` (`--init-head`, copying all forward `SmoothResidualHead` weights and freshly initializing `BackwardBranch`), keep `Run 9` frozen, and differ **only** in `--loss-weight closure_agreement` (`0.0` vs `0.25`). Both early-stopped at epoch 7 (best ep **1**).

> **Disk note:** In the current workspace, `best.pt` and `last.pt` were removed from `research_closure_control_b4_s42/` and `research_closure_agree_b4_s42/` after `Audit C5` completed; running the commands below recreates both checkpoints from scratch.

#### Run 20: `runs/ablations/research_closure_control_b4_s42` (`closure_agreement=0.0`)
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.train \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --init-head runs/ablations/research_smooth_residual_b3_s42/best.pt \
    --output runs/ablations/research_closure_control_b4_s42 \
    --name research_closure_control_b4_s42 \
    --kind smooth_residual_closure \
    --controls 16 --width 256 --layers 2 \
    --epochs 15 --patience 6 --lr 1.5e-4 --seed 42 \
    --loss-weight closure_agreement=0.0
  ```
- **Recorded:** 7 epochs (best ep **1**, early stopped), 5,838 steps, `2626.05 s`; original `best.pt` `sha256: 8d0850fa6193d652d67fe4f3cdf94165c234404412bd13fd3a0fc88d9b4b9c27`.
  - **Val (ep 1, 833 clips):** Forward ADE `3.6732 m`, FDE `7.6601 m`, Range MAE `1.4093 m`, Bearing MAE `4.2811°`, `init_err = 0.0`; Backward (`p0`-blind) `backward_p0_error = 94.4634 m`, `backward_endpoint_error = 93.6425 m`, `backward_ade = 51.8070 m`, `branch_disagreement = 52.1390 m`.

#### Run 21: `runs/ablations/research_closure_agree_b4_s42` (`closure_agreement=0.25`)
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.train \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --init-head runs/ablations/research_smooth_residual_b3_s42/best.pt \
    --output runs/ablations/research_closure_agree_b4_s42 \
    --name research_closure_agree_b4_s42 \
    --kind smooth_residual_closure \
    --controls 16 --width 256 --layers 2 \
    --epochs 15 --patience 6 --lr 1.5e-4 --seed 42 \
    --loss-weight closure_agreement=0.25
  ```
- **Recorded:** 7 epochs (best ep **1**, early stopped), 5,838 steps, `2620.34 s`; original `best.pt` `sha256: 235248529dd78d3ab91e35e1ed85af3bc0f3fc3cfa5b63ecbfde94ae71fc6a2f`.
  - **Val (ep 1, 833 clips):** Forward ADE `3.6470 m`, FDE `7.6533 m`, Range MAE `1.3816 m`, Bearing MAE `4.2997°`, `init_err = 0.0`; Backward `backward_p0_error = 94.4634 m`, `backward_endpoint_error = 93.6425 m`, `backward_ade = 51.8070 m`, `branch_disagreement = 51.6056 m`.

---

### Run 22: `runs/ablations/research_polar_oracle_s42_c16_w256` (Batch 4, Run 12/12 — Diagnostic Exact-Radius Polar Oracle)

- **Role:** Audio-free diagnostic (`PolarOracleHead`, `1,589,505` head params) enforcing exact ground-truth radius `r(t)` and `p0` while learning angular trajectory `theta(t)` from `(t, p0, r, v_r)`. Establishes that even with zero range error, angular uncertainty leaves ADE `2.4659 m` (> 2.0 m target).
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.train \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --output runs/ablations/research_polar_oracle_s42_c16_w256 \
    --name research_polar_oracle_s42_c16_w256 \
    --kind polar_oracle \
    --controls 16 --width 256 --layers 2 \
    --epochs 40 --patience 10 --lr 3e-4 --seed 42
  ```
- **Recorded checkpoints & metrics:**
  - `best.pt` (ep 28, 18.26 MB, 23,352 steps, LR `7.5e-5`): `sha256: b4db9ed3828f0e606de935058f483e64d19ae12574649c6c1bda791e52e0d943`
  - `last.pt` (ep 38, 18.27 MB, 31,692 steps, early stopped): `sha256: d93ab828eb8ef552f5470d5704ec71cfdb8e9f291d0f001e713ba0223edf9ae9`
  - Wall-clock duration: `2450.86 s`.
  - **Val (ep 28, 833 clips):** ADE **`2.4659 m`**, FDE **`5.7138 m`**, score `2.1853`, `range_mae_m = 1.01e-6 m`, `radial_mae_m = 0.1232 m`, `tangential_mae_m = 2.4613 m`, `bearing_mae_deg = 3.4060°`, Q1–Q4 ADE `1.5010 / 1.7796 / 2.2128 / 4.3926 m`.

---

### Audit C5: `runs/ablations/research_batch4_matched_audit/` (Final Batch 4 Pareto Table)

- **Role:** Final matched validation audit comparing all Batch 4 models (`Run 19`, `Run 20`, `Run 21`, `Run 22`) against `Run 9` baselines on all 833 validation clips.
- **Command:**
  ```bash
  PYTHONPATH=. "$PY" -m kinematics.research.batch3_audit \
    --data "$DATA_DIR" \
    --base-checkpoint runs/ablations/direct_endpoint_stage3/best.pt \
    --research-checkpoints \
      runs/ablations/research_smooth_residual_b3_s42/best.pt \
      runs/ablations/research_closure_control_b4_s42/best.pt \
      runs/ablations/research_closure_agree_b4_s42/best.pt \
      runs/ablations/research_polar_oracle_s42_c16_w256/best.pt \
    --controls 16 \
    --output runs/ablations/research_batch4_matched_audit
  ```
- **Recorded Matched Validation Summary (833 clips):**

| Model / Variant | Deployable? | `init_err` (m) | Val ADE (m) | Val FDE (m) | Range MAE (m) | Bearing MAE (°) |
|---|---|---:|---:|---:|---:|---:|
| `direct` (`Run 9`) | Yes | 6.6539 | 4.3313 | 8.5574 | 1.8774 | 5.1145 |
| `anchored` | Yes | 0.0000 | 8.1284 | 12.3549 | 5.0806 | 8.4926 |
| `taper_0p25s` | Yes | 0.0000 | 4.2470 | 8.5574 | 1.8033 | 5.0926 |
| `spline_free` | Yes | 5.9489 | 4.3102 | 8.4574 | 1.8648 | 5.0862 |
| `spline_p0` | Yes | 0.0000 | 4.2682 | 8.4468 | 1.8331 | 5.0717 |
| **`research_0_research_smooth_residual_b3_s42` (`Run 19`)** | **Yes** | **0.0000** | **3.6378** | **7.6294** | **1.3731** | **4.2690** |
| `research_1_research_closure_control_b4_s42` (`Run 20`) | Yes | 0.0000 | 3.6732 | 7.6601 | 1.4093 | 4.2811 |
| `research_2_research_closure_agree_b4_s42` (`Run 21`) | Yes | 0.0000 | 3.6470 | 7.6533 | 1.3816 | 4.2997 |
| `research_3_research_polar_oracle_s42_c16_w256` (`Run 22`) | No (oracle) | 0.0000 | 2.4659 | 5.7138 | 0.0000 | 3.4060 |
| `oracle_residual_fit` (label spline) | No (labels) | 0.0000 | 0.3776 | 0.7417 | 0.2677 | 0.3271 |
| `oracle_smooth_fit` (label spline) | No (labels) | 0.0000 | 0.0105 | 0.0123 | 0.0059 | 0.0124 |

---

## 7. Non-Run Supporting Artifacts Present in `runs/`

These files/directories exist in `runs/` as logs, caches, or handoff archives and are **auto-generated or archival** (no separate training needed):

| Path under `runs/` | Purpose |
|---|---|
| `DRIFT_ABLATION_LOG.md` | Auto-appended narrative & JSON event log covering Attempts 1–14 and Research Batches 1–4. |
| `drift_ablation_manifest.jsonl` | Machine-readable JSONL event stream (411 lines) appended automatically by `ablation_runner` and `kinematics.research.*`. |
| `drift_ablation_logs/*.log` | 12 stdout/stderr train/test logs captured automatically by `kinematics.ablation_runner` for Phase B runs. |
| `research_feature_cache/` | Shared cached `log1p(|STFT|)` `.npy` feature tensors (4,166 files) created automatically by `kinematics.research.train`. |
| `research_feedback_batch{1,2,2_final,3,4}.zip` | Exported handoff bundles packaged via `kinematics.research.feedback` / `batch3_feedback`. |
| `research_patch_backups/` | Automated pre-patch backups created during Batch 3 installer (`batch3_20261121T030450684170Z/` & `batch3_conflict_20261121T030448Z/`). |

---

## 8. Replication & Verification Checklist

When replicating any target run(s) from this document:

1. **Resolve dependencies via Section 1.2:** Run every ancestor node in topological order before the target run (or skip ancestors whose `best.pt` already exists and matches its recorded `sha256`).
2. **Verify dataset & split:** Confirm `data_fingerprint == 31cc9bf29881ee4d7b581b67ab48d9659301bc71f3527ec7ef08c774bdaafe1a` and `split_hash == 6bd104300ba854a18ec67207199f6b8933e363bdfe2074642ecc940d6821df83` (`3333 / 833 / 834` clips across `8 / 2 / 2` source groups).
3. **Avoid overwriting immutable outputs:** For Phase C (`kinematics.research.*`), always pass a fresh `--output` directory/file if reusing a workspace that already contains prior runs.
4. **Verify reproduced metrics:** Compare the replicated run's `history.json`, `val_metrics.json`, `test_metrics.json`, and `metrics.json` against the recorded numbers in Sections 4–6 (on identical CPU + Python 3.12 / PyTorch 2.15 / NeMo 3.0 stack, metrics match closely; on different hardware/CUDA, confirm within ~0.05–0.15 m ADE/FDE tolerance).
