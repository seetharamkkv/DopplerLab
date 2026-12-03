# Continuous kinematics using the uploaded NeMo Conformer

Run the new commands from this directory, containing config.py and model.py.

## Review of the original model

The uploaded model already predicts vx, vy, x and y with four categorical heads.
Velocity bins are spaced 2 km/h apart and the loader schedules outputs at 10 Hz.
Its optional maximum-acceleration penalty is disabled by default. It has no
supervised acceleration output.

This extension uses the same causal NeMo Conformer configuration, retains the
four-head architecture with wider bin support for world-axis paths, and adds
continuous velocity residual and acceleration heads. Velocity is the categorical
expectation in m/s plus a real-valued residual. Acceleration is directly
supervised in m/s². The model receives the known initial position, following
the original model's input convention.

## Setup and manual diagnosis

Use your working original-model environment if available, then install SciPy:

    python -m pip install scipy matplotlib tqdm
    python -m kinematics.diagnose --data "/path/to/vs13_waypoint_5000" --output diagnosis.json

For a fresh environment, use Python 3.12 and install your appropriate CPU/CUDA
PyTorch build first. Then run:

    python -m pip install -r requirements_kinematics.txt
    python -m kinematics.diagnose --data "/path/to/vs13_waypoint_5000" --output diagnosis.json

The original dependency specification pins nemo_toolkit[asr]==3.0.0.
Keep it for the first manual check. PyTorch/NeMo installation and a real model
forward/backward have NOT been verified in the authoring environment.
This package contains implementation code, not trained weights.

Send diagnosis.json if checks fail. The command captures package versions, full
exceptions, process exit codes and logs, including failed PyTorch/NeMo imports.
Each diagnostic stage runs in a subprocess with a 600-second timeout, adjustable
with --timeout. It checks analytical labels, frame loss behavior, integration,
gradients, the real NeMo forward/backward and optimizer step, causal/cache
equivalence, checkpoint round trip, and old-model parameter transfer.
With --data it also checks all frame labels, source-group separation and one
sample's forward/backward. A one-source smoke dataset intentionally fails the
three-way source holdout check. Run without --data to test the environment alone.

## Dataset

Point --data at the generated 5,000-clip OUTPUT directory, not source WAVs:

    vs13_waypoint_5000/
      audio_clips/
        sample_00000/
          audio.wav
          metadata/
            frame_times.npy
            state_frames.npy
            accel_frames.npy
            motion.json

The loader computes log1p magnitude STFT features from each WAV and caches them
during training. Defaults are 22,050 Hz, Hann n_fft=2048, hop=512, centered with
constant-zero padding. There are 1,025 spectral channels. Every saved frame is
supervised, approximately 43.07 Hz. Frame labels are [x,vx,y,vy], acceleration
labels [ax,ay], in SI units. Compact generator output is supported. Audio-rate
state arrays and precomputed spectrogram files are unnecessary.

The loader verifies frame targets against the exact analytical schedule in
motion.json. Supervised acceleration comes from accel_frames.npy and that
schedule. Centered frames need approximately 46.44 ms acoustic lookahead.
The causal encoder is causal relative to the acoustic frame sequence. Outputs
are indexed by geometric frame-center time. Interpolation between frames is
an approximation.

The task uses fixed world axes, matching state_frames.npy. A previous canonical
position checkpoint can initialize the encoder, then needs training on the new
labels. The known starting position remains required. Inference reads only p0
from metadata or accepts --p0 X Y for an ordinary WAV. A single microphone still
has geometric ambiguities. Statistical axis balance alone cannot guarantee
identifiability of arbitrary Cartesian motion.

## Train

    DATA="/absolute/path/to/vs13_waypoint_5000"
    python -m kinematics.run train --data "$DATA" --output runs/kinematics --epochs 100 --amp

The only required training argument is --data. AMP is optional and active on
CUDA only. One clip is processed at a time with four-clip gradient accumulation
by default. The first epoch extracts features. The feature cache uses roughly
9 GB for 5,000 ten-second clips.

The drift-reduction objective is enabled by default in the current code. To
select checkpoints for endpoint performance rather than frame velocity, use:

    python -m kinematics.run train --data "$DATA" --output runs/kinematics_drift --epochs 120 --selection drift --amp

For a pure endpoint-selection ablation:

    python -m kinematics.run train --data "$DATA" --output runs/kinematics_fde --epochs 120 --selection fde --amp

Individual loss weights can be changed without editing code:

    python -m kinematics.run train --data "$DATA" --output runs/kinematics_drift_hi_fde --selection drift \
      --loss-weight endpoint=0.4 --loss-weight velocity_bias=0.3 --loss-weight interval_displacement=0.25

To initialize from your best trained original-model checkpoint:

    python -m kinematics.run train --data "$DATA" --warm-start "/path/to/model.pt" --output runs/kinematics_warm --epochs 100 --amp

The old checkpoint must use architecture nemo_conformer_motion_v1, as written by
the uploaded train.py. Encoder parameters are copied. Existing bin-head weights
are interpolated onto wider bins. Continuous heads start at zero. Transfer
does not establish the new model's ADE or kinematic accuracy.

Resume:

    python -m kinematics.run train --data "$DATA" --resume runs/kinematics/last.pt --output runs/kinematics --epochs 100 --amp

--epochs means the total, including completed epochs. Resume restores optimizer,
scheduler, scaler, random states, splits, history and model selection state.
Keep best.pt next to last.pt.

Source recording SHA-256 defines the train/validation/test groups. With 13 source
recordings there are 9 training, 2 validation and 2 test groups. This is also a
vehicle holdout if each vehicle has one source recording. Clip counts vary with
group size. At least three distinct source hashes are required. split.json
records the partition, and test data is excluded from checkpoint selection.

best.pt minimizes validation mean axis velocity MAE. last.pt is for resume.
Default early stopping is 20 epochs without improvement. LR decreases after
validation plateaus.

## Loss

Main term: time-weighted SmoothL1(v_pred/10, v_true/10), on BOTH axes at EVERY frame.

Default total:

    L = 1.0 * frame_velocity
      + 0.3 * frame_acceleration
      + 0.25 * integrated_position
      + 0.25 * endpoint
      + 0.15 * anchor_position
      + 0.15 * interval_displacement
      + 0.05 * direct_position_consistency
      + 0.1 * direct_endpoint_consistency
      + 0.2 * velocity_bias
      + 0.15 * average_velocity_vector
      + 0.1 * range_profile
      + 0.08 * radial_velocity
      + 0.03 * jerk
      + 0.05 * position_cross_entropy
      + 0.05 * velocity_cross_entropy
      + 0.1 * interval_acceleration
      + 0.1 * clip_summaries

Regression scales are 10 m/s, 2 m/s² and 25 m, respectively. Weights are in
kinematics/objective.py and are stored in checkpoints. Trapezoid frame weights
normalize by profile duration. Every clip contributes equally.

The anti-drift additions target the observed failure mode where frame-level
velocity is usable but endpoint error remains high:

- endpoint and anchor_position directly supervise the final point and a few
  fixed path anchors.
- interval_displacement supervises one-second displacement windows.
- velocity_bias and average_velocity_vector penalize persistent clip-level
  vector bias.
- direct_endpoint_consistency keeps the direct position head and integrated
  velocity endpoint compatible.
- range_profile and radial_velocity add range/radial supervision, which is
  closer to what single-microphone pass-by audio exposes.
- jerk penalizes unnecessary acceleration roughness.

Acceleration is supervised directly. The interval term compares velocity change
over each interval to exact analytical target velocity change over the same
interval. This constrains velocity dynamics without noisy measured derivatives.

Position is p0 plus the trapezoid integral of predicted velocity. Integrated
positions are supervised against the trajectory labels. The retained direct
position heads also get categorical supervision. Both integrated and direct
positions are exported. A motion boundary between frame centers creates a small
integration discretization floor even for exact ground-truth velocity.
The previous lowest ADE has not been reproduced for the adapted model.

## Evaluate

    python -m kinematics.run evaluate --data "$DATA" --checkpoint runs/kinematics/best.pt --output test_metrics.json

Reports axis velocity and acceleration MAE, speed MAE, integrated/direct ADE,
FDE, endpoint axis errors, velocity-bias norm, and final scalar errors on the
saved test partition.

## Predict

    python -m kinematics.run predict "$DATA/audio_clips/sample_00000" --checkpoint runs/kinematics/best.pt --output predictions/sample_00000

For an ordinary WAV with known initial position in metres:

    python -m kinematics.run predict "/path/to/audio.wav" --p0 -65 14 --checkpoint runs/kinematics/best.pt --output predictions/recording

Output files:
- JSON with scalar values, units, interval and definitions.
- CSV with time, vx, vy, ax, ay, speed, integrated x and y at every frame.
- NPZ with arrays plus the direct position-head estimates.
- PNG with velocity, acceleration and the integrated path.

The console prints the requested two scalars. For illustration:

    {"average_velocity_kmh": 54.2, "acceleration_mps2": -0.63}

The average-velocity scalar is TIME-AVERAGE SPEED MAGNITUDE:

    average_velocity_kmh = 3.6 * integral ||v(t)|| dt / T

The acceleration scalar is SIGNED AVERAGE TANGENTIAL ACCELERATION:

    acceleration_mps2 = (||v(T)|| - ||v(0)||) / T

Positive means net speeding up, negative means net slowing down. Acceleration
and braking can cancel in this summary. JSON also saves mean acceleration
magnitude, average velocity vector, and average acceleration vector. CSV/NPZ
contain full ax and ay profiles. The summary interval is the reported frame
interval, which may end less than one hop before the final audio sample.

## Added implementation files

- kinematics/model.py customizes the uploaded MotionModel.
- kinematics/data.py loads the generated dataset and analytical labels.
- kinematics/objective.py defines losses, integration and scalar summaries.
- kinematics/run.py provides train/resume/evaluate/predict commands.
- kinematics/checks.py and kinematics/diagnose.py provide manual diagnostics.
- requirements_kinematics.txt adds SciPy to the original dependencies.

The original position-model scripts are included. For the kinematic adaptation,
use python -m kinematics.run as above.
