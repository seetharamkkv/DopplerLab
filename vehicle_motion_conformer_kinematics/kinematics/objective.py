import torch
import torch.nn.functional as F


DEFAULT_WEIGHTS = dict(velocity=1.0, acceleration=.3, integrated_position=.25,
                       endpoint=.25, anchor_position=.15, interval_displacement=.15,
                       direct_position=.15, direct_endpoint=.15,
                       direct_consistency=.05, direct_endpoint_consistency=.1,
                       velocity_bias=.2, average_velocity_vector=.15,
                       range_profile=.1, radial_velocity=.08,
                       jerk=.03, position_ce=.05, velocity_ce=.05,
                       interval_acceleration=.1, summary=.1)


def integrate_velocity(velocity, times, p0):
    """Trapezoid integration, anchored to the known initial position."""
    dt = torch.diff(times)
    delta = .5*(velocity[1:]+velocity[:-1])*dt[:, None]
    return torch.cat((p0[None], p0[None]+torch.cumsum(delta, 0)), 0)


def time_weights(times):
    if times.ndim != 1 or len(times) < 2 or torch.any(torch.diff(times) <= 0):
        raise ValueError("Need at least two increasing timestamps")
    dt = torch.diff(times)
    weights = torch.cat((dt[:1]/2, (dt[:-1]+dt[1:])/2, dt[-1:]/2))
    return weights/(times[-1]-times[0])


def summaries(velocity, acceleration, times):
    w = time_weights(times)
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    duration = times[-1]-times[0]
    return dict(mean_speed_mps=(speed*w).sum(),
                average_velocity_vector_mps=(velocity*w[:, None]).sum(0),
                average_tangential_acceleration_mps2=(speed[-1]-speed[0])/duration,
                mean_acceleration_magnitude_mps2=(torch.linalg.vector_norm(acceleration, dim=-1)*w).sum(),
                average_acceleration_vector_mps2=(velocity[-1]-velocity[0])/duration)


def weighted_huber(predicted, target, scale, weights):
    error = F.smooth_l1_loss(predicted/scale, target/scale, reduction="none")
    if error.ndim > 1:
        error = error.mean(-1)
    return (error*weights).sum()


def point_huber(predicted, target, scale):
    return F.smooth_l1_loss(predicted/scale, target/scale)


def anchor_indices(n, device):
    """Fixed trajectory anchors: start, quartiles and endpoint."""
    if n < 2:
        return torch.arange(n, device=device)
    values = torch.round(torch.linspace(0, n-1, 5, device=device)).long()
    return torch.unique(values)


def interval_displacement_loss(position, target, times, scale):
    """Match finite-window displacements so velocity errors cannot drift freely."""
    if len(times) < 3:
        return position.new_zeros(())
    frame_dt = torch.diff(times).median().clamp_min(torch.finfo(times.dtype).eps)
    stride = int(torch.round(torch.as_tensor(1.0, device=times.device)/frame_dt).clamp(1, len(times)-1).item())
    predicted_delta = position[stride:]-position[:-stride]
    target_delta = target[stride:]-target[:-stride]
    weights = torch.diff(times[stride-1:]) if len(times)-stride > 1 else times.new_ones(1)
    weights = weights/weights.sum().clamp_min(torch.finfo(weights.dtype).eps)
    return weighted_huber(predicted_delta, target_delta, scale, weights)


def radial_velocity(position, velocity):
    radius = torch.linalg.vector_norm(position, dim=-1).clamp_min(1e-4)
    return (position*velocity).sum(-1)/radius


def jerk_loss(acceleration, times, scale):
    if len(times) < 3:
        return acceleration.new_zeros(())
    dt = torch.diff(times)
    jerk = torch.diff(acceleration, dim=0)/dt[:, None]
    weights = dt/dt.sum().clamp_min(torch.finfo(dt.dtype).eps)
    return weighted_huber(jerk, torch.zeros_like(jerk), scale, weights)


def loss_function(output, target, bins, weights=DEFAULT_WEIGHTS):
    v, a = output["velocity"], output["acceleration"]
    t, p0 = target["times"], target["p0"]
    frame_weights = time_weights(t)
    position = integrate_velocity(v, t, p0)
    true_v, true_a, true_p = target["velocity"], target["acceleration"], target["position"]
    terms = dict(velocity=weighted_huber(v, true_v, 10., frame_weights),
        acceleration=weighted_huber(a, true_a, 2., frame_weights),
        integrated_position=weighted_huber(position, true_p, 25., frame_weights),
        direct_consistency=weighted_huber(output["direct_position"], position, 25., frame_weights))
    terms["endpoint"] = point_huber(position[-1], true_p[-1], 25.)
    terms["direct_position"] = weighted_huber(output["direct_position"], true_p, 25., frame_weights)
    terms["direct_endpoint"] = point_huber(output["direct_position"][-1], true_p[-1], 25.)
    anchors = anchor_indices(len(t), t.device)
    anchor_weights = torch.full((len(anchors),), 1/len(anchors), dtype=t.dtype, device=t.device)
    terms["anchor_position"] = weighted_huber(position[anchors], true_p[anchors], 20., anchor_weights)
    terms["interval_displacement"] = interval_displacement_loss(position, true_p, t, 15.)
    terms["direct_endpoint_consistency"] = point_huber(output["direct_position"][-1], position[-1], 25.)
    velocity_bias = (v-true_v)*frame_weights[:, None]
    terms["velocity_bias"] = F.smooth_l1_loss(velocity_bias.sum(0)/2., torch.zeros(2, device=t.device, dtype=t.dtype))

    # Both sides describe interval-average acceleration. Targets use analytical
    # velocity evaluated on the saved frame grid, avoiding noisy measured labels.
    dt = torch.diff(t)
    interval_weights = dt/dt.sum()
    predicted_interval = torch.diff(v, dim=0)/dt[:, None]
    true_interval = torch.diff(true_v, dim=0)/dt[:, None]
    terms["interval_acceleration"] = weighted_huber(predicted_interval, true_interval, 2., interval_weights)
    categorical_truth = torch.cat((true_v*3.6, true_p), -1)
    ce = []
    for j, (logits, centers) in enumerate(zip(output["logits"], bins)):
        values = categorical_truth[:, j]
        if torch.any(values < centers[0]) or torch.any(values > centers[-1]):
            raise ValueError(f"Head {j} labels outside bin support. Increase DEFAULT_BINS and retrain.")
        labels = (values[:, None]-centers[None]).abs().argmin(-1)
        ce.append((F.cross_entropy(logits, labels, reduction="none")*frame_weights).sum())
    terms["velocity_ce"] = (ce[0]+ce[1])/2
    terms["position_ce"] = (ce[2]+ce[3])/2
    pred_summary = summaries(v, a, t)
    true_summary = summaries(true_v, true_a, t)
    terms["average_velocity_vector"] = F.smooth_l1_loss(
        pred_summary["average_velocity_vector_mps"]/10,
        true_summary["average_velocity_vector_mps"]/10)
    terms["summary"] = F.smooth_l1_loss(pred_summary["mean_speed_mps"]/10,
                                       true_summary["mean_speed_mps"]/10)
    terms["summary"] += F.smooth_l1_loss(pred_summary["average_tangential_acceleration_mps2"]/2,
                                        true_summary["average_tangential_acceleration_mps2"]/2)
    pred_range = torch.linalg.vector_norm(position, dim=-1)
    true_range = torch.linalg.vector_norm(true_p, dim=-1)
    terms["range_profile"] = weighted_huber(pred_range, true_range, 25., frame_weights)
    terms["radial_velocity"] = weighted_huber(radial_velocity(position, v),
                                             radial_velocity(true_p, true_v), 10., frame_weights)
    terms["jerk"] = jerk_loss(a, t, 8.)
    total = sum(weights.get(name, 0.)*term for name, term in terms.items())
    return total, terms, position


def metrics(output, target, position):
    w = time_weights(target["times"])
    v, a = output["velocity"], output["acceleration"]
    vs, truth = summaries(v, a, target["times"]), summaries(
        target["velocity"], target["acceleration"], target["times"])
    velocity_bias = ((v-target["velocity"])*w[:, None]).sum(0)
    endpoint_error = position[-1]-target["position"][-1]
    return dict(vx_mae_mps=((v[:, 0]-target["velocity"][:, 0]).abs()*w).sum(),
                vy_mae_mps=((v[:, 1]-target["velocity"][:, 1]).abs()*w).sum(),
                ax_mae_mps2=((a[:, 0]-target["acceleration"][:, 0]).abs()*w).sum(),
                ay_mae_mps2=((a[:, 1]-target["acceleration"][:, 1]).abs()*w).sum(),
                speed_mae_kmh=((v.norm(dim=-1)-target["velocity"].norm(dim=-1)).abs()*w).sum()*3.6,
                integrated_ade_m=((position-target["position"]).norm(dim=-1)*w).sum(),
                direct_ade_m=((output["direct_position"]-target["position"]).norm(dim=-1)*w).sum(),
                fde_m=(position[-1]-target["position"][-1]).norm(),
                direct_fde_m=(output["direct_position"][-1]-target["position"][-1]).norm(),
                endpoint_x_error_m=endpoint_error[0].abs(),
                endpoint_y_error_m=endpoint_error[1].abs(),
                velocity_bias_norm_mps=velocity_bias.norm(),
                average_speed_error_kmh=(vs["mean_speed_mps"]-truth["mean_speed_mps"]).abs()*3.6,
                average_acceleration_error_mps2=(vs["average_tangential_acceleration_mps2"]-
                                               truth["average_tangential_acceleration_mps2"]).abs())
