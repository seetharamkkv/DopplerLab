"""Train, evaluate, and infer continuous kinematics. Run from the project root."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from tqdm import tqdm

from config import model_config
from .data import FEATURES, discover, features, info, load, partition
from .model import ARCHITECTURE, KinematicModel, warm_start
from .objective import DEFAULT_WEIGHTS, integrate_velocity, loss_function, metrics, summaries


def parse_loss_overrides(items, base):
    result = dict(base)
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Loss override must be name=value, got {item!r}")
        name, raw = item.split("=", 1)
        if name not in result:
            raise ValueError(f"Unknown loss term {name!r}. Known terms: {', '.join(sorted(result))}")
        value = float(raw)
        if value < 0:
            raise ValueError(f"Loss weight {name} must be nonnegative")
        result[name] = value
    return result


def selection_score(metrics, name):
    if name == "velocity":
        return (metrics["vx_mae_mps"]+metrics["vy_mae_mps"])/2
    if name == "fde":
        return metrics["fde_m"]
    if name == "direct_fde":
        return metrics["direct_fde_m"]
    if name == "direct_ade":
        return metrics["direct_ade_m"]
    if name == "direct_combo":
        return metrics["direct_ade_m"] + 0.5*metrics["direct_fde_m"]
    if name == "drift":
        return metrics["fde_m"]+.5*metrics["integrated_ade_m"]+2*metrics["velocity_bias_norm_mps"]
    raise ValueError(f"Unknown selection metric {name!r}")


def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def save_checkpoint(path, checkpoint):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".partial")
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)


def to_tensor(item, device):
    return {key: torch.as_tensor(value, dtype=torch.float32, device=device)
            for key, value in item.items()}


def model_from_checkpoint(checkpoint, device):
    if checkpoint.get("architecture") != ARCHITECTURE:
        raise ValueError("Expected a kinematic checkpoint. Use --warm-start for the old position model.")
    model = KinematicModel(checkpoint["bins"], checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model


def data_fingerprint(root):
    records = [(str(p.relative_to(root)), info(p).get("source_sha256"),
                hashlib.sha256((p/"metadata/motion.json").read_bytes()).hexdigest(),
                (p/"audio.wav").stat().st_size) for p in discover(root)]
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def run_epoch(model, paths, root, cfg, device, cache, loss_weights,
              optimizer=None, accumulation=1, scaler=None):
    training = optimizer is not None
    model.train(training)
    totals = {}
    if training:
        optimizer.zero_grad(set_to_none=True)
    for i, relative in enumerate(tqdm(paths, desc="train" if training else "validation", unit="clip")):
        target = to_tensor(load(root/relative, cfg, cache), device)
        context = torch.autocast(device_type="cuda", dtype=torch.float16) if (
            scaler is not None and scaler.is_enabled()) else nullcontext()
        with torch.set_grad_enabled(training):
            with context:
                prediction, _ = model(target["x"][None], target["p0"][None])
            # Regression, integration and timestamp math stay float32 under AMP.
            output = {key: ([z[0].float() for z in value] if key == "logits"
                           else value[0].float()) for key, value in prediction.items()}
            loss, terms, position = loss_function(output, target, model.bins, loss_weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss on {relative}")
            if training:
                group_start = (i//accumulation)*accumulation
                group_size = min(accumulation, len(paths)-group_start)
                scaled_loss = loss/group_size
                scaler.scale(scaled_loss).backward()
                if (i+1) % accumulation == 0 or i+1 == len(paths):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
        values = dict(loss=loss.detach(), **{f"loss_{k}": v.detach() for k, v in terms.items()})
        values.update(metrics(output, target, position))
        for key, value in values.items():
            totals[key] = totals.get(key, 0.)+float(value.detach())
    if not paths:
        raise ValueError("Empty partition")
    return {key: value/len(paths) for key, value in totals.items()}


def train(args):
    device = torch.device(args.device)
    root = args.data.expanduser().resolve()
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    last = out/"last.pt"
    if last.exists() and not args.resume:
        raise ValueError("Run directory already has last.pt. Use --resume or a new --output.")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    fingerprint = data_fingerprint(root)
    old = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if old and old["data_fingerprint"] != fingerprint:
        raise ValueError("Dataset differs from resume checkpoint")
    cfg = old["feature_config"] if old else dict(FEATURES)
    split = old["split"] if old else partition(discover(root), root, args.seed)
    json_write(out/"split.json", split)
    transfer = None
    if old:
        model = model_from_checkpoint(old, device)
    else:
        settings = model_config()
        if args.warm_start:
            transfer_checkpoint = torch.load(args.warm_start, map_location="cpu", weights_only=True)
            if transfer_checkpoint.get("architecture") != "nemo_conformer_motion_v1":
                raise ValueError("Use --resume for a new kinematic model checkpoint.")
            settings = transfer_checkpoint["model_config"]
        model = KinematicModel(settings=settings)
        if args.warm_start:
            transfer = warm_start(model, transfer_checkpoint)
        model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=.5)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    rng = np.random.default_rng(args.seed)
    start, best, bad = 0, float("inf"), 0
    history = []
    loss_weights = parse_loss_overrides(args.loss_weight, DEFAULT_WEIGHTS)
    selection = args.selection or "drift"
    if old:
        optimizer.load_state_dict(old["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        scheduler.load_state_dict(old["scheduler"])
        scaler.load_state_dict(old["scaler"])
        start, best, bad = old["epoch"], old["best_velocity_mae"], old["bad_epochs"]
        history = old["history"]
        loss_weights = dict(DEFAULT_WEIGHTS)
        loss_weights.update(old["loss_weights"])
        loss_weights = parse_loss_overrides(args.loss_weight, loss_weights)
        saved_selection = old.get("selection_metric_name", "velocity")
        selection = args.selection or saved_selection
        if selection != saved_selection:
            best, bad = float("inf"), 0
        rng.bit_generator.state = json.loads(old["shuffle_rng"])
        torch.set_rng_state(old["torch_rng"])
        if device.type == "cuda" and old.get("cuda_rng"):
            torch.cuda.set_rng_state_all(old["cuda_rng"])
        # A resumed run has a usable best checkpoint even in a new output directory.
        if not (out/"best.pt").exists():
            previous_best = Path(args.resume).parent/"best.pt"
            if not previous_best.is_file():
                raise ValueError("Resume directory needs its best.pt for model selection history.")
            import shutil
            shutil.copyfile(previous_best, out/"best.pt")
    print(f"{len(split['train'])} train / {len(split['val'])} val / {len(split['test'])} test")
    cache = out/"feature_cache"
    for epoch in range(start, args.epochs):
        shuffled = list(split["train"])
        rng.shuffle(shuffled)
        tr = run_epoch(model, shuffled, root, cfg, device, cache, loss_weights,
                       optimizer, args.accumulation, scaler)
        val = run_epoch(model, split["val"], root, cfg, device, cache, loss_weights)
        score = selection_score(val, selection)
        scheduler.step(score)
        improved = score < best
        if improved:
            best, bad = score, 0
        else:
            bad += 1
        record = dict(epoch=epoch+1, train=tr, val=val, lr=optimizer.param_groups[0]["lr"])
        history.append(record)
        checkpoint = dict(architecture=ARCHITECTURE, epoch=epoch+1, model=model.state_dict(),
            model_config=model.settings, bins=[b.tolist() for b in model.bins],
            feature_config=cfg, split=split, data_fingerprint=fingerprint,
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
            best_velocity_mae=best, bad_epochs=bad, history=history, loss_weights=loss_weights,
            shuffle_rng=json.dumps(rng.bit_generator.state), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            warm_start_report=transfer, seed=args.seed, known_initial_position=True,
            selection_metric_name=selection, selection_metric=f"{selection} on source-disjoint validation clips")
        save_checkpoint(last, checkpoint)
        if improved:
            save_checkpoint(out/"best.pt", checkpoint)
        json_write(out/"history.json", history)
        print(f"Epoch {epoch+1}: val {selection} score={score:.4f}, "
              f"ADE={val['integrated_ade_m']:.3f} m, "
              f"FDE={val['fde_m']:.3f} m, "
              f"ax/ay MAE={val['ax_mae_mps2']:.3f}/{val['ay_mae_mps2']:.3f} m/s²")
        if bad >= args.patience:
            print(f"Early stopping. Best validation {selection} score {best:.4f}")
            break
    print(f"Best checkpoint: {out/'best.pt'}")


def evaluate(args):
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = model_from_checkpoint(checkpoint, device)
    root = args.data.expanduser().resolve()
    if data_fingerprint(root) != checkpoint["data_fingerprint"]:
        raise ValueError("Evaluation dataset differs from the dataset used for this split.")
    values = run_epoch(model, checkpoint["split"][args.partition], root,
                       checkpoint["feature_config"], device, None, checkpoint["loss_weights"])
    json_write(args.output, dict(partition=args.partition, clips=len(checkpoint["split"][args.partition]),
                                checkpoint_epoch=checkpoint["epoch"], metrics=values))
    print(json.dumps(values, indent=2))


def infer(args):
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = model_from_checkpoint(checkpoint, device).eval()
    cfg = checkpoint["feature_config"]
    sample = args.sample.expanduser()
    # Ground truth is optional. A WAV plus explicit --p0 is sufficient.
    if args.p0 is not None:
        p0 = np.asarray(args.p0, dtype=np.float32)
    elif sample.is_dir() and (sample/"metadata/motion.json").is_file():
        p0 = np.asarray(info(sample)["motion"]["initial_position_m"], dtype=np.float32)
    else:
        raise ValueError("Supply --p0 X Y for a WAV without initial-position metadata.")
    if not np.isfinite(p0).all():
        raise ValueError("Initial position must be finite")
    x = features(sample, cfg)
    times = np.arange(len(x))*cfg["hop"]/cfg["spec_sr"]
    if len(times) < 2:
        raise ValueError("Clip is too short")
    with torch.inference_mode():
        prediction, _ = model(torch.from_numpy(x)[None].to(device),
                              torch.from_numpy(p0)[None].to(device))
        output = {k: v[0].float() for k, v in prediction.items() if k != "logits"}
        t = torch.as_tensor(times, dtype=torch.float32, device=device)
        position = integrate_velocity(output["velocity"], t,
                                      torch.as_tensor(p0, device=device))
        summary = summaries(output["velocity"], output["acceleration"], t)
    speed = output["velocity"].norm(dim=-1)
    summary = {key: value.cpu().tolist() for key, value in summary.items()}
    summary["average_velocity_kmh"] = summary["mean_speed_mps"]*3.6
    summary["acceleration_mps2"] = summary["average_tangential_acceleration_mps2"]
    summary["definitions"] = dict(average_velocity_kmh="time-average speed magnitude",
        acceleration_mps2="signed net speed change divided by elapsed profile time")
    summary["profile_interval_s"] = [float(times[0]), float(times[-1])]
    summary["frame_interval_s"] = cfg["hop"]/cfg["spec_sr"]
    summary["acoustic_lookahead_s"] = cfg["n_fft"]/(2*cfg["spec_sr"]) if cfg["centered"] else 0.
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    json_write(out.with_suffix(".json"), summary)
    arrays = dict(times_s=times, velocity_mps=output["velocity"].cpu().numpy(),
                  acceleration_mps2=output["acceleration"].cpu().numpy(),
                  speed_kmh=speed.cpu().numpy()*3.6, integrated_position_m=position.cpu().numpy(),
                  direct_position_m=output["direct_position"].cpu().numpy(), initial_position_m=p0)
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    columns = np.column_stack((times, arrays["velocity_mps"], arrays["acceleration_mps2"],
                               arrays["speed_kmh"], arrays["integrated_position_m"]))
    np.savetxt(out.with_suffix(".csv"), columns, delimiter=",",
               header="time_s,vx_mps,vy_mps,ax_mps2,ay_mps2,speed_kmh,x_m,y_m", comments="")
    plot_profile(out.with_suffix(".png"), arrays)
    print(json.dumps({"average_velocity_kmh": summary["average_velocity_kmh"],
                      "acceleration_mps2": summary["acceleration_mps2"]}, indent=2))


def plot_profile(path, arrays):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), layout="constrained")
    t = arrays["times_s"]
    for j, axis in enumerate(("x", "y")):
        axes[0].plot(t, arrays["velocity_mps"][:, j], label=f"v{axis}")
        axes[1].plot(t, arrays["acceleration_mps2"][:, j], label=f"a{axis}")
    axes[0].set_ylabel("Velocity (m/s)")
    axes[1].set_ylabel("Acceleration (m/s²)")
    p = arrays["integrated_position_m"]
    axes[2].plot(p[:, 0], p[:, 1])
    axes[2].set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
    for ax in axes[:2]:
        ax.legend()
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = commands.add_parser("train")
    tr.add_argument("--data", type=Path, required=True)
    tr.add_argument("--output", type=Path, default=Path("runs/kinematics"))
    tr.add_argument("--epochs", type=int, default=100)
    tr.add_argument("--patience", type=int, default=20)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--accumulation", type=int, default=4)
    tr.add_argument("--amp", action="store_true")
    tr.add_argument("--selection", choices=("velocity", "fde", "direct_fde", "direct_ade", "direct_combo", "drift"), default=None,
                    help="Checkpoint selection metric. New runs default to drift; resumed runs keep their saved metric unless this is set.")
    tr.add_argument("--loss-weight", action="append", default=[],
                    metavar="NAME=VALUE", help="Override one anti-drift loss weight.")
    start = tr.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path)
    start.add_argument("--warm-start", type=Path)
    tr.set_defaults(action=train)
    ev = commands.add_parser("evaluate")
    ev.add_argument("--data", type=Path, required=True)
    ev.add_argument("--checkpoint", type=Path, default=Path("runs/kinematics/best.pt"))
    ev.add_argument("--partition", choices=("val", "test"), default="test")
    ev.add_argument("--output", type=Path, default=Path("test_metrics.json"))
    ev.set_defaults(action=evaluate)
    inf = commands.add_parser("predict")
    inf.add_argument("sample", type=Path)
    inf.add_argument("--checkpoint", type=Path, default=Path("runs/kinematics/best.pt"))
    inf.add_argument("--p0", nargs=2, type=float, metavar=("X", "Y"))
    inf.add_argument("--output", type=Path, default=Path("prediction"))
    inf.set_defaults(action=infer)
    for command in (tr, ev, inf):
        command.add_argument("--device", default=default_device)
    args = parser.parse_args()
    if args.command == "train" and (args.epochs < 1 or args.patience < 1
                                    or args.accumulation < 1 or args.lr <= 0):
        parser.error("epochs, patience, accumulation and lr must be positive")
    args.action(args)


if __name__ == "__main__":
    main()
