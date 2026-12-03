# Authoring checks

Completed locally:
- Python syntax compilation of all new kinematics modules.
- Analytical position/velocity/acceleration tests, including segment boundaries.
- Analytical reconstruction agrees with saved state and acceleration labels for
  all 15 available generated smoke clips.
- Diagnostic harness completes and writes a structured report despite missing
  PyTorch.

Pending in your environment:
- PyTorch/NeMo forward and backward, optimizer step, causal/cache equivalence,
  checkpoint reload, legacy parameter transfer, and sample forward/backward.
- Full 5,000-clip dataset audit and source-group validation.
- Model training, held-out ADE and kinematic accuracy.

PyTorch is absent in the current authoring environment. The local loss and NeMo
diagnostic stages therefore reported ModuleNotFoundError for torch.
No trained weights or measured performance improvements are included.

Run from the extracted project root:

    python -m kinematics.diagnose --data "/path/to/vs13_waypoint_5000" --output diagnosis.json

Send diagnosis.json, including failed stages, for follow-up.
