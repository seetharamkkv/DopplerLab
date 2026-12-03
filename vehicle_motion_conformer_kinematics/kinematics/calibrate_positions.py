"""Fit validation-set affine calibration for predicted position trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data import load
from .objective import integrate_velocity, time_weights
from .run import data_fingerprint, json_write, model_from_checkpoint, to_tensor


def collect(model, checkpoint, root, partition, device, source):
    predicted, truth, origins, times, clip_slices = [], [], [], [], []
    start = 0
    for relative in tqdm(checkpoint["split"][partition], desc=f"calib-{partition}", unit="clip"):
        target = to_tensor(load(root / relative, checkpoint["feature_config"], None), device)
        with torch.inference_mode():
            raw, _ = model(target["x"][None], target["p0"][None])
            output = {key: value[0].float() for key, value in raw.items() if key != "logits"}
            if source == "direct":
                pos = output["direct_position"]
            elif source == "integrated":
                pos = integrate_velocity(output["velocity"], target["times"], target["p0"])
            else:
                raise ValueError(source)
        n = len(pos)
        predicted_np = pos.cpu().numpy()
        truth_np = target["position"].cpu().numpy()
        predicted.append(predicted_np)
        truth.append(truth_np)
        origins.append(np.repeat(target["p0"].cpu().numpy()[None, :], n, axis=0))
        times.append(target["times"].cpu().numpy()[:, None])
        clip_slices.append(slice(start, start + n))
        start += n
    return np.vstack(predicted), np.vstack(truth), np.vstack(origins), np.vstack(times), clip_slices


def design_matrix(predicted, mode, times=None):
    x, y = predicted[:, :1], predicted[:, 1:2]
    if mode == "affine":
        return np.concatenate((x, y, np.ones((len(predicted), 1))), axis=1)
    if mode == "quadratic":
        return np.concatenate((x, y, x*x, x*y, y*y, np.ones((len(predicted), 1))), axis=1)
    if times is None:
        raise ValueError(f"{mode} requires times")
    t = times
    if mode == "affine_time":
        return np.concatenate((x, y, x*t, y*t, t, np.ones((len(predicted), 1))), axis=1)
    if mode == "quadratic_time":
        return np.concatenate((x, y, x*x, x*y, y*y, x*t, y*t, t, t*t,
                               np.ones((len(predicted), 1))), axis=1)
    raise ValueError(mode)


def fit_calibration(predicted, truth, mode, ridge, times=None):
    design = design_matrix(predicted, mode, times)
    if ridge <= 0:
        coef, *_ = np.linalg.lstsq(design, truth, rcond=None)
        return coef
    penalty = ridge * np.eye(design.shape[1])
    penalty[-1, -1] = 0.0
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ truth)
    return coef


def apply_calibration(predicted, coef, mode, times=None):
    design = design_matrix(predicted, mode, times)
    return design @ coef


def score(predicted, truth, slices):
    ade, fde = [], []
    for s in slices:
        error = np.linalg.norm(predicted[s] - truth[s], axis=1)
        ade.append(float(error.mean()))
        fde.append(float(error[-1]))
    return dict(ade_m=float(np.mean(ade)), fde_m=float(np.mean(fde)), clips=len(slices))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", choices=("direct", "integrated"), default="direct")
    parser.add_argument("--mode", choices=("affine", "quadratic", "affine_time", "quadratic_time"),
                        default="affine")
    parser.add_argument("--relative-p0", action="store_true",
                        help="Fit and apply calibration in p0-relative displacement space.")
    parser.add_argument("--ridge", type=float, default=0.0,
                        help="Optional L2 regularization for non-bias calibration coefficients.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    root = args.data.expanduser().resolve()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if data_fingerprint(root) != checkpoint["data_fingerprint"]:
        raise ValueError("Dataset differs from checkpoint split")
    model = model_from_checkpoint(checkpoint, device).eval()
    val_pred, val_truth, val_origins, val_times, val_slices = collect(model, checkpoint, root, "val", device, args.source)
    test_pred, test_truth, test_origins, test_times, test_slices = collect(model, checkpoint, root, "test", device, args.source)
    val_fit_pred = val_pred - val_origins if args.relative_p0 else val_pred
    val_fit_truth = val_truth - val_origins if args.relative_p0 else val_truth
    test_fit_pred = test_pred - test_origins if args.relative_p0 else test_pred
    coef = fit_calibration(val_fit_pred, val_fit_truth, args.mode, args.ridge, val_times)
    val_after = apply_calibration(val_fit_pred, coef, args.mode, val_times)
    test_after = apply_calibration(test_fit_pred, coef, args.mode, test_times)
    if args.relative_p0:
        val_after = val_after + val_origins
        test_after = test_after + test_origins
    result = dict(checkpoint=str(args.checkpoint), source=args.source,
                  mode=args.mode, relative_p0=args.relative_p0, ridge=args.ridge,
                  coefficients=coef.tolist(),
                  val_before=score(val_pred, val_truth, val_slices),
                  val_after=score(val_after, val_truth, val_slices),
                  test_before=score(test_pred, test_truth, test_slices),
                  test_after=score(test_after, test_truth, test_slices))
    json_write(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
