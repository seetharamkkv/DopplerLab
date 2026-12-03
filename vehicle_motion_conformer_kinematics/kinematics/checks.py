"""Checks executed by diagnose.py in isolated subprocesses."""
from pathlib import Path
import tempfile

import numpy as np

from .data import evaluate_motion, info, discover, load, partition


def analytical_checks():
    schedule = dict(boundaries_s=[0., 1., 3.], initial_position_m=[2., 5.],
                    initial_velocity_mps=[10., 2.],
                    acceleration_vectors_mps2=[[2., -1.], [-1., 0.]])
    t = np.array([0., .5, 1., 2., 3.])
    s, a = evaluate_motion(schedule, t)
    np.testing.assert_allclose(s[:, 0], [2., 7.25, 13., 24.5, 35.])
    np.testing.assert_allclose(s[:, 1], [10., 11., 12., 11., 10.])
    np.testing.assert_allclose(s[:, 2], [5., 5.875, 6.5, 7.5, 8.5])
    np.testing.assert_allclose(a, [[2., -1.], [2., -1.], [-1., 0.], [-1., 0.], [-1., 0.]])
    return dict(status="passed", checks=["analytical position, velocity, acceleration",
        "right-hand acceleration at internal knots", "left-hand acceleration at clip end"])


def loss_checks():
    import torch
    from .objective import loss_function, integrate_velocity, summaries
    torch.manual_seed(7)
    t = torch.linspace(0, 2, 21)
    v = torch.stack((10+2*t, torch.full_like(t, 3.)), -1)
    a = torch.stack((torch.full_like(t, 2.), torch.zeros_like(t)), -1)
    p0 = torch.tensor([-20., 5.])
    position = integrate_velocity(v, t, p0)
    analytic = torch.stack((-20+10*t+t*t, 5+3*t), -1)
    torch.testing.assert_close(position, analytic)
    centers = [torch.arange(-160., 162., 2.)]*2+[torch.arange(-400., 402., 2.)]*2
    logits = [torch.zeros(len(t), len(b), requires_grad=True) for b in centers]
    prediction = dict(velocity=v.clone().requires_grad_(), acceleration=a.clone().requires_grad_(),
                      direct_position=position.clone().requires_grad_(), logits=logits)
    target = dict(velocity=v, acceleration=a, position=position, times=t, p0=p0)
    loss, terms, _ = loss_function(prediction, target, centers)
    assert terms["velocity"] == 0 and terms["acceleration"] == 0
    prediction2 = dict(prediction)
    changed = v.clone()
    changed[10, 0] += 8.
    prediction2["velocity"] = changed.requires_grad_()
    loss2, terms2, _ = loss_function(prediction2, target, centers)
    assert terms2["velocity"] > 0 and terms2["interval_acceleration"] > 0 and loss2 > loss
    loss2.backward()
    assert torch.isfinite(prediction2["velocity"].grad).all()
    summary = summaries(v, a, t)
    torch.testing.assert_close(summary["average_velocity_vector_mps"], torch.tensor([12., 3.]))
    torch.testing.assert_close(summary["average_acceleration_vector_mps2"], torch.tensor([2., 0.]))
    expected = (v[-1].norm()-v[0].norm())/2
    torch.testing.assert_close(summary["average_tangential_acceleration_mps2"], expected)
    return dict(status="passed", checks=["linear-velocity integration", "axis and scalar units",
        "one bad frame raises the velocity and interval losses", "finite velocity gradients"])


def nemo_checks(device="cpu", data=None):
    import torch
    from config import model_config
    from model import MotionModel
    from .model import KinematicModel, warm_start
    from .objective import loss_function
    torch.manual_seed(7)
    torch.set_num_threads(2)
    settings = model_config()
    settings.update(hidden=32, layers=2, left_context=64, conv_kernel=7, dropout=0.)
    model = KinematicModel(settings=settings).to(device).eval()
    x = torch.randn(1, 75, settings["feat_in"], device=device)
    p0 = torch.tensor([[-20., 12.]], device=device)
    with torch.inference_mode():
        original, _ = model(x, p0)
        modified = x.clone()
        modified[:, 40:] += 5*torch.randn_like(modified[:, 40:])
        other, _ = model(modified, p0)
        for key in ("velocity", "acceleration", "direct_position"):
            torch.testing.assert_close(original[key][:, :40], other[key][:, :40], atol=2e-5, rtol=2e-4)
        chunks = {key: [] for key in ("velocity", "acceleration", "direct_position")}
        cache = None
        for start in range(0, len(x[0]), 9):
            out, cache = model.predict_chunk(x[:, start:start+9], p0, cache)
            for key in chunks:
                chunks[key].append(out[key])
        for key, pieces in chunks.items():
            torch.testing.assert_close(original[key], torch.cat(pieces, 1), atol=5e-5, rtol=5e-4)

    model.train()
    n = 27
    raw, _ = model(x[:, :n], p0)
    out = {key: ([head[0] for head in value] if key == "logits" else value[0])
           for key, value in raw.items()}
    t = torch.arange(n, device=device)*512/22050
    v = torch.stack((12+1.5*t, 1+t*.2), -1)
    a = torch.stack((torch.full_like(t, 1.5), torch.full_like(t, .2)), -1)
    p = p0[0]+torch.stack((12*t+.75*t*t, t+.1*t*t), -1)
    target = dict(velocity=v, acceleration=a, position=p, times=t, p0=p0[0])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss, _, _ = loss_function(out, target, model.bins)
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and (parameter.grad is None or not torch.isfinite(parameter.grad).all()):
            raise AssertionError(f"Missing/nonfinite gradient: {name}")
    optimizer.step()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"checkpoint.pt"
        torch.save(dict(model=model.state_dict(), settings=settings,
                        bins=[b.tolist() for b in model.bins]), path)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        restored = KinematicModel(saved["bins"], saved["settings"]).to(device)
        restored.load_state_dict(saved["model"])
        model.eval()
        restored.eval()
        with torch.inference_mode():
            one, _ = model(x[:, :n], p0)
            two, _ = restored(x[:, :n], p0)
            torch.testing.assert_close(one["velocity"], two["velocity"])

    legacy = MotionModel(settings=settings)
    transferred = KinematicModel(settings=settings)
    report = warm_start(transferred, dict(model=legacy.state_dict(), bins=[b.tolist() for b in legacy.bins]))
    torch.testing.assert_close(transferred.encoder.pre_encode.weight, legacy.encoder.pre_encode.weight)
    result = dict(status="passed", loss=float(loss.detach()),
        checks=["real NeMo forward and backward", "causality", "streaming/cache equivalence",
                "gradients on every trainable parameter", "optimizer step", "checkpoint round trip",
                "legacy encoder/bin-head transfer"], transfer_tensors=len(report["copied"]))
    if data:
        paths = discover(data)
        sample = load(paths[0])
        model.train()
        target = {key: torch.as_tensor(value, device=device) for key, value in sample.items()}
        raw, _ = model(target["x"][None], target["p0"][None])
        out = {key: ([head[0] for head in value] if key == "logits" else value[0])
               for key, value in raw.items()}
        loss, _, _ = loss_function(out, target, model.bins)
        optimizer.zero_grad()
        loss.backward()
        assert torch.isfinite(loss)
        result["sample"] = str(paths[0])
        result["sample_frames"] = len(sample["times"])
        result["sample_backward_loss"] = float(loss.detach())
    return result


def dataset_checks(data):
    if not data:
        return dict(status="skipped", reason="Supply --data to check the generated dataset.")
    paths = discover(data)
    groups = {info(p).get("source_sha256") for p in paths}
    for p in paths:
        meta = info(p)
        times = np.load(p/"metadata/frame_times.npy")
        state = np.load(p/"metadata/state_frames.npy")
        accel = np.load(p/"metadata/accel_frames.npy")
        analytical, analytical_a = evaluate_motion(meta["motion"], times)
        np.testing.assert_allclose(state, analytical, atol=1e-5, rtol=1e-6)
        np.testing.assert_allclose(accel, analytical_a, atol=1e-5, rtol=1e-6)
    split = partition(paths, data)
    hashes = {tag: {info(Path(data)/p)["source_sha256"] for p in part} for tag, part in split.items()}
    assert not (hashes["train"] & hashes["val"] or hashes["train"] & hashes["test"] or hashes["val"] & hashes["test"])
    return dict(status="passed", clips=len(paths), unique_source_hashes=len(groups),
                split_counts={k: len(v) for k, v in split.items()},
                checks=["all frame labels match analytical schedule", "source groups do not overlap"])
