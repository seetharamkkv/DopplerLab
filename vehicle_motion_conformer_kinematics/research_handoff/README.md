# DopplerLab iterative trajectory research bundle

Start with PLAN.md. Give AGENT_PROMPT.md to the agent running on your Mac.

Contents:
- Additive implementation in kinematics/research/, leaving all existing baseline code intact.
- Residual spline, global endpoint/shape, primitive, iterative and experimental diffusion decoders.
- Explicit prior-only and oracle-radial controls, capacity/timing/ideal ambiguity audits.
- Train/validation training, checkpoint initialization/resume, per-clip exports and source-group bootstrap.
- Masked/contrastive/radial pretraining, cached audio feature bridge, trainable local audio-adapter branch.
- Predicted radial physical fitting, validation ensemble selection, train-fitted anchored calibration.
- Label-free inference, frozen final evaluation, lightweight feedback ZIP and bounded campaign.
- Numerical and stub-encoder integration tests. See STATUS.md for actual validation scope.

Install with the existing project Python:

```bash
/Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/.venv/bin/python \
  /absolute/path/to/extracted_bundle/install.py \
  --project /Users/seetharamkkv/Desktop/Seetharam/CMU/projects/doppler/DopplerLab/vehicle_motion_conformer_kinematics
```

Then follow PLAN.md. The installer rejects differing existing files before writing. This ZIP is an additive patch, not a standalone copy of the original repository. It does not contain trained checkpoints, dataset audio, a simulator implementation, or pretrained foundation weights.

The campaign runs within explicit budgets and never evaluates test automatically. It cannot guarantee that the single-microphone accuracy target is attainable. This chat is not connected to your Mac or your other agent. Use feedback ZIPs to carry evidence between them.
