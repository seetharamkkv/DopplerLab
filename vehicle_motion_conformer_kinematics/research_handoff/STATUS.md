# Implementation and validation status

Date: 2026-11-20.

Input inspected: the supplied doppler_agent_handoff.zip, including current model, objective, run, data, calibration, ablation runner, context, Markdown log, manifest, and stored metric/calibration JSONs. Parent model.py/config.py, the virtual environment, best.pt and full 5,000-clip dataset were not in the handoff.

Implemented: additive research package and installer, all decoder variants described in PLAN.md, validation-first training/resume, source split checks, audit tools, pretraining, trainable local audio-adapter bridge, frozen feature export, calibration/ensemble fitting, predicted radial physical optimization, deployable WAV inference, protocol locks, bounded campaign and feedback collection.

Validation: numerical tests plus a synthetic end-to-end contract test using the supplied real loader and a tiny encoder stub. The stub test exercises optimizer updates, exactly matching uninterrupted/resumed CPU weights, saved checkpoint restoration, top-layer fine-tuning, trainable scripted adapter, train/validation exports, calibration, final locks and repeat-evaluation rejection, capacity audit and one pretraining epoch. See TEST_RESULTS.txt for final executed results. Tests do not establish real NeMo compatibility or real trajectory accuracy.

External assets still required for full real experiments:
- Original repository dependencies/configuration and current checkpoint.
- Full dataset and renderer/source provenance for the timing audit and supported indistinguishable-pair renders.
- A compatible local foundation/ASR adapter with weights if that branch is used.
- Identical-trajectory cross-source rerenders if cross-source contrastive positives are desired.
- A genuinely fresh source-disjoint final benchmark for strong untouched-test evidence.

Experimental limitations:
- Offline full-clip context; not a streaming implementation.
- Diffusion is a small conditional residual prototype with deterministic zero-start inference, not a tuned sampling system.
- Physical fitting optimizes at inference; it is not a differentiably unrolled training layer.
- Ideal ambiguity counterfactuals need actual renderer/support verification before dataset-specific impossibility claims.
- Actual foundation model wrapper creation/normalization is model-specific; only the generic trainable adapter contract is bundled.
- Cached external features should be kept immutable and provenance audited; framewise cache content hashes are not scanned at every epoch.
- Source-disjoint checks rely on the source hashes declared by dataset metadata.
- No real project experiment or ADE/FDE improvement has been measured in this environment.
