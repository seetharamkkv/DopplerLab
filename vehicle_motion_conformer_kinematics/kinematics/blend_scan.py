"""Scan fixed blends of integrated and direct position trajectories.

alpha=0 uses integrated velocity position. alpha=1 uses direct position head.
Choose alpha on validation, then report the same alpha on test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data import load
from .objective import integrate_velocity, time_weights
from .run import data_fingerprint, json_write, model_from_checkpoint, to_tensor


def evaluate_blends(model, checkpoint, root, partition, alphas, device):
    totals = {float(alpha): dict(ade=0., fde=0., clips=0) for alpha in alphas}
    for relative in tqdm(checkpoint["split"][partition], desc=f"blend-{partition}", unit="clip"):
        target = to_tensor(load(root / relative, checkpoint["feature_config"], None), device)
        with torch.inference_mode():
            prediction, _ = model(target["x"][None], target["p0"][None])
            output = {key: value[0].float() for key, value in prediction.items() if key != "logits"}
            integrated = integrate_velocity(output["velocity"], target["times"], target["p0"])
        truth = target["position"]
        weights = time_weights(target["times"])
        for alpha in alphas:
            blended = (1 - alpha) * integrated + alpha * output["direct_position"]
            totals[float(alpha)]["ade"] += float(((blended - truth).norm(dim=-1) * weights).sum())
            totals[float(alpha)]["fde"] += float((blended[-1] - truth[-1]).norm())
            totals[float(alpha)]["clips"] += 1
    return {str(alpha): dict(ade_m=v["ade"] / v["clips"], fde_m=v["fde"] / v["clips"],
                             clips=v["clips"])
            for alpha, v in totals.items()}


def best_alpha(results, score):
    return min(results, key=lambda a: results[a][score])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--score", choices=("ade_m", "fde_m"), default="fde_m")
    args = parser.parse_args()

    device = torch.device(args.device)
    root = args.data.expanduser().resolve()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if data_fingerprint(root) != checkpoint["data_fingerprint"]:
        raise ValueError("Dataset differs from checkpoint split")
    model = model_from_checkpoint(checkpoint, device).eval()
    alphas = np.round(np.arange(0., 1. + args.step / 2, args.step), 6)
    val = evaluate_blends(model, checkpoint, root, "val", alphas, device)
    chosen = best_alpha(val, args.score)
    test_all = evaluate_blends(model, checkpoint, root, "test", np.array([float(chosen)]), device)
    result = dict(checkpoint=str(args.checkpoint), score=args.score, val=val,
                  chosen_alpha=float(chosen), test=test_all[chosen])
    json_write(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
