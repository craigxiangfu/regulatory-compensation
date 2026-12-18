"""Train-only diagnostic of dropout contrast noise and initial loss gradients."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .malinois import MalinoisK562
from .objective import contrasts, objective, preference_labels, utility
from .pilot import cycle_batches, load_fold, predict_batch, sample_batch
from .prepare import digest


def train_mode(model):
    model.train()
    for layer in model.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.eval()


def terms(p, y, se, counts):
    err = F.smooth_l1_loss(p, y, beta=.5, reduction="none")
    n = torch.tensor(counts, device=p.device, dtype=p.dtype)
    act = ((err[:, 0, :2].mean(1) + n * err[:, :, 2:].mean((1, 2))) / (n + 1)).mean()
    pd, pi = contrasts(p)
    yd, yi = contrasts(y)
    ew = (.15 / (.15 + se[:, :, :2] + se[:, :, 2:])).clamp_min(.2)
    iw = (.15 / (.15 + se.sum(2))).clamp_min(.2)
    effect = ((ew * F.smooth_l1_loss(pd, yd, beta=.25, reduction="none")).sum((1, 2)) / ew.sum((1, 2))).mean()
    interaction = ((iw * F.smooth_l1_loss(pi, yi, beta=.25, reduction="none")).sum(1) / iw.sum(1)).mean()
    ordered = preference_labels(y, se, 1., .25)
    scores = utility(p, 1.)
    pref = ((F.softplus(-(scores[:, :, None] - scores[:, None, :]) / .5) * ordered).sum((1, 2))
            / ordered.sum((1, 2)).clamp_min(1)).mean()
    return {"activity": act, "effect": effect, "interaction": interaction, "preference": pref}, ordered


def run(quartets, split_path, checkpoint):
    torch.set_num_threads(4)
    torch.manual_seed(9146)
    device = torch.device("mps")
    data, partition = load_fold(quartets, json.loads(split_path.read_text()), 0)
    counts = {e: len(data[e].edits) for e in partition["train"]}
    model = MalinoisK562().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    parameters = list(model.parameters())
    before_buffers = {k: v.clone() for k, v in model.named_buffers()}
    reports = []
    weights = {"activity": 1., "effect": .5, "interaction": .5, "preference": .25}
    for batch_index, (elements, indices) in enumerate(cycle_batches(counts, np.random.default_rng(4762), 1, 8, 8)):
        codes, y, se = sample_batch(data, elements, indices, device)
        model.eval()
        with torch.no_grad():
            deterministic = predict_batch(model, codes, True)
            # Grouped versus flat inference should be identical in evaluation.
            flat = predict_batch(model, codes, False)
            assert torch.max(torch.abs(deterministic - flat)).item() < 1e-5
        train_mode(model)
        samples = []
        with torch.no_grad():
            for _ in range(32):
                samples.append(predict_batch(model, codes, True).cpu().numpy())
        draws = np.stack(samples)
        det = deterministic.cpu().numpy()
        target = y.cpu().numpy()
        def q(a):
            return {"activity": a, "high_effect": a[..., 2] - a[..., 0],
                    "low_effect": a[..., 3] - a[..., 1],
                    "interaction": a[..., 3] - a[..., 1] - a[..., 2] + a[..., 0]}
        qs, qd, qt = q(draws), q(det), q(target)
        dropout = {key: {"rms_stochastic_sd": float(np.sqrt(np.mean(np.var(qs[key], axis=0)))),
                         "rms_difference_from_eval": float(np.sqrt(np.mean((qs[key] - qd[key][None]) ** 2))),
                         "observed_rms": float(np.sqrt(np.mean(qt[key] ** 2)))} for key in qs}
        p = predict_batch(model, codes, True)
        parts, ordered = terms(p, y, se, [counts[e] for e in elements])
        total = sum(weights[k] * v for k, v in parts.items())
        actual, _ = objective(p, y, se, True, 1., .25, candidate_counts=[counts[e] for e in elements])
        assert torch.abs(total - actual).item() < 1e-6
        vectors = {}
        for key, loss in parts.items():
            gradients = torch.autograd.grad(loss * weights[key], parameters, retain_graph=True)
            vectors[key] = torch.cat([g.flatten() for g in gradients])
        gradient_report = {}
        for key, gradient in vectors.items():
            norm = gradient.norm()
            den = norm * vectors["activity"].norm()
            gradient_report[key] = {"unweighted_loss": float(parts[key].detach()),
                                    "weighted_gradient_norm": float(norm),
                                    "cosine_with_activity": float(torch.dot(gradient, vectors["activity"]) / den) if den > 0 else None}
        summed = sum(vectors.values())
        norm = float(summed.norm())
        report = {"batch": batch_index, "elements": list(elements), "dropout": dropout,
                  "resolved_pairs": int(ordered.sum()),
                  "loci_with_resolved_pairs": int(ordered.any(-1).any(-1).sum()),
                  "gradient": gradient_report, "total_preclip_gradient_norm": norm,
                  "clip_multiplier_at_5": min(1., 5. / norm)}
        reports.append(report)
        print(json.dumps(report), flush=True)
    assert all(torch.equal(v, before_buffers[k]) for k, v in model.named_buffers())
    return {"scope": "Clean initializer; first training round of fold zero only; no optimization or test inference",
            "checkpoint_sha256": digest(checkpoint, "sha256"),
            "source_sha256": digest(Path(__file__), "sha256"), "batchnorm_buffers_unchanged": True,
            "interpretation": "Initial stochastic-gradient and dropout diagnostics describe optimization conditions, not causal explanations of held-out performance. Gradients were evaluated on one dropout draw per batch; SD uses 32 draws.",
            "batches": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quartets", "split", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = run(args.quartets, args.split, args.checkpoint)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
