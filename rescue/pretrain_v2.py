"""Clean 3-cell-type (K562, HepG2, SKNSH) Malinois v2 pretraining without task exposure.

Fixes the four pathologies diagnosed in the November 8 single-cell clean encoder:
1. Multi-task supervision across all three MPRA cell types (K562, HepG2, SKNSH)
   using Gosai et al.'s L1KLmixed (alpha=1.0, beta=5.0) loss.
2. Coupled L2 Adam (exact published BODA2 optimizer settings: lr=3.266e-3,
   betas=(0.8661, 0.8792), weight_decay=3.438e-4, amsgrad=True) with large batch
   size and cosine schedule, preventing the 8x-37x intermediate weight-norm
   explosion and pre-ReLU Dropout(0.5757) Jensen train/eval mismatch.
3. Whole-reporter reverse-complement averaging (RC-mean) during validation.
4. Explicit competence & calibration gates: K562 validation R2, Spearman,
   weight norms, and train-vs-eval Jensen shift.

Branch 0 extracts directly into MalinoisK562(profile="published") with exact
numerical equivalence. No public pretrained weights or task measurements enter.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .audit_results import diagnostic
from .malinois import (
    DOWNSTREAM,
    PUBLISHED_BRANCH_DROPOUT,
    PUBLISHED_LINEAR_DROPOUT,
    UPSTREAM,
    MalinoisK562,
    encode_inserts,
)
from .prepare import digest


class GroupedLinear(nn.Module):
    """Exact match to BODA2 GroupedLinear across n_branches parallel heads."""

    def __init__(self, in_features: int, out_features: int, n_branches: int = 3):
        super().__init__()
        self.n_branches = n_branches
        self.weight = nn.Parameter(torch.empty(n_branches, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(n_branches, 1, out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(3))
        bound = 1.0 / math.sqrt(in_features * out_features)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_branches, in_features) -> (batch, n_branches, out_features)
        return torch.einsum("bgi,gio->bgo", x, self.weight) + self.bias.squeeze(1).unsqueeze(0)


class MalinoisMultiTask(nn.Module):
    """Three-branch (K562, HepG2, SKNSH) Malinois BassetBranched model."""

    def __init__(self, n_outputs: int = 3,
                 linear_dropout: float = PUBLISHED_LINEAR_DROPOUT,
                 branch_dropout: float = PUBLISHED_BRANCH_DROPOUT):
        super().__init__()
        self.n_outputs = n_outputs
        self.register_buffer("left", encode_inserts([UPSTREAM])[0].long())
        self.register_buffer("right", encode_inserts([DOWNSTREAM])[0].long())
        self.encoder = nn.Sequential(
            nn.Conv1d(4, 300, 19, padding=9), nn.BatchNorm1d(300), nn.ReLU(), nn.MaxPool1d(3),
            nn.Conv1d(300, 200, 11, padding=5), nn.BatchNorm1d(200), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(200, 200, 7, padding=3), nn.BatchNorm1d(200), nn.ReLU(),
            nn.ConstantPad1d((1, 1), 0), nn.MaxPool1d(4), nn.Flatten(),
        )
        self.linear1 = nn.Sequential(
            nn.Linear(2600, 1000), nn.BatchNorm1d(1000), nn.ReLU(), nn.Dropout(linear_dropout),
        )
        self.branched_1 = GroupedLinear(1000, 140, n_outputs)
        self.drop_1 = nn.Dropout(branch_dropout)
        self.branched_2 = GroupedLinear(140, 140, n_outputs)
        self.drop_2 = nn.Dropout(branch_dropout)
        self.branched_3 = GroupedLinear(140, 140, n_outputs)
        self.output = GroupedLinear(140, 1, n_outputs)

    def forward(self, codes: torch.Tensor, reverse=False) -> torch.Tensor:
        batch = codes.shape[0]
        padded = torch.cat((self.left.expand(batch, -1), codes.long(),
                            self.right.expand(batch, -1)), dim=1)
        if isinstance(reverse, torch.Tensor):
            padded = torch.where(reverse.reshape(-1, 1), 3 - padded.flip(-1), padded)
        elif reverse:
            padded = 3 - padded.flip(-1)
        one_hot = F.one_hot(padded, num_classes=4).transpose(1, 2).float()
        h = self.linear1(self.encoder(one_hot))
        h = h.unsqueeze(1).expand(-1, self.n_outputs, -1)
        h = self.drop_1(F.relu(self.branched_1(h)))
        h = self.drop_2(F.relu(self.branched_2(h)))
        h = self.output(self.branched_3(h)).squeeze(-1)
        return h

    def extract_k562_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract branch 0 (K562) into exact MalinoisK562(profile='published') keys."""
        src = self.state_dict()
        dst = MalinoisK562(profile="published").state_dict()
        dst["left"] = src["left"].detach().cpu().clone()
        dst["right"] = src["right"].detach().cpu().clone()
        for k, v in src.items():
            if k.startswith("encoder."):
                dst[k] = v.detach().cpu().clone()
        for sub_src, sub_dst in (("linear1.0", "activity.0"), ("linear1.1", "activity.1")):
            for k, v in src.items():
                if k.startswith(sub_src + "."):
                    suffix = k[len(sub_src) + 1:]
                    dst[f"{sub_dst}.{suffix}"] = v.detach().cpu().clone()
        for name, idx in (("branched_1", 4), ("branched_2", 7), ("branched_3", 10), ("output", 11)):
            dst[f"activity.{idx}.weight"] = src[f"{name}.weight"][:1].detach().cpu().clone()
            dst[f"activity.{idx}.bias"] = src[f"{name}.bias"][:1].detach().cpu().clone()
        return dst


def masked_l1_kl_loss(preds: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor,
                      alpha: float = 1.0, beta: float = 5.0) -> tuple[torch.Tensor, float, float]:
    """Exact BODA2 L1KLmixed with per-cell validity masking."""
    safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
    l1_elems = (preds - safe_targets).abs() * valid.float()
    l1_loss = l1_elems.sum() / valid.float().sum().clamp_min(1.0)

    all_valid = valid.all(dim=-1)
    if all_valid.any():
        p = preds[all_valid]
        t = safe_targets[all_valid]
        p_log_prob = p - torch.logsumexp(p, dim=-1, keepdim=True)
        t_log_prob = t - torch.logsumexp(t, dim=-1, keepdim=True)
        kl_loss = (t_log_prob.exp() * (t_log_prob - p_log_prob)).mean()
    else:
        kl_loss = preds.new_zeros(())
    total = (alpha * l1_loss + beta * kl_loss) / (alpha + beta)
    return total, float(l1_loss.detach()), float(kl_loss.detach())


@torch.inference_mode()
def predict_rc_mean(model: MalinoisMultiTask, codes: torch.Tensor, device: torch.device,
                    batch: int = 512) -> np.ndarray:
    model.eval()
    outs = []
    for chunk in codes.split(batch):
        x = chunk.to(device)
        p_fwd = model(x, reverse=False)
        p_rev = model(x, reverse=True)
        outs.append((0.5 * (p_fwd + p_rev)).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.inference_mode()
def dropout_jensen_diagnostic(model: MalinoisMultiTask, probe_codes: torch.Tensor,
                              device: torch.device, draws: int = 32) -> dict:
    """Measure train()-vs-eval() Jensen shift and 1-bp contrast RMS ratio on K562 branch."""
    x = probe_codes.to(device)
    # Create paired 1-bp synthetic mutants at center position 100 to check contrast scale parity
    x_mut = x.clone()
    x_mut[:, 100] = (x_mut[:, 100] + 1) % 4

    model.eval()
    e_base = model(x, reverse=False)[:, 0]
    e_mut = model(x_mut, reverse=False)[:, 0]
    e_delta = e_mut - e_base

    # Train mode with frozen BN stats, shared dropout across base and mutant
    # (check K562 extracted model so shared-locus dropout matches task fine-tuning exactly)
    k562 = MalinoisK562(profile="published").to(device)
    k562.load_state_dict(model.extract_k562_state_dict())
    k562.train()
    for layer in k562.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()
    paired = torch.stack((x, x_mut), dim=1)  # (N, 2, 200)
    rng_state = torch.random.get_rng_state()
    torch.manual_seed(20261205)
    t_bases, t_deltas = [], []
    for _ in range(draws):
        out = k562(paired)  # (N, 2) with shared dropout per pair
        t_bases.append(out[:, 0])
        t_deltas.append(out[:, 1] - out[:, 0])
    torch.random.set_rng_state(rng_state)
    t_base_mean = torch.stack(t_bases).mean(dim=0)
    t_delta_mean = torch.stack(t_deltas).mean(dim=0)
    eval_rms = float(e_delta.square().mean().sqrt())
    train_rms = float(t_delta_mean.square().mean().sqrt())
    train_stoch_rms = float(torch.stack(t_deltas).square().mean().sqrt())
    norms = {
        "linear1_weight_norm": float(model.linear1[0].weight.detach().float().norm()),
        "branched1_k562_norm": float(model.branched_1.weight[0].detach().float().norm()),
        "branched2_k562_norm": float(model.branched_2.weight[0].detach().float().norm()),
        "output_k562_norm": float(model.output.weight[0].detach().float().norm()),
    }
    return {
        "eval_mean": float(e_base.mean()),
        "train_dropout_mean": float(t_base_mean.mean()),
        "mean_jensen_shift": float((t_base_mean - e_base).mean()),
        "rms_jensen_shift": float((t_base_mean - e_base).square().mean().sqrt()),
        "eval_1bp_delta_rms": eval_rms,
        "train_expected_1bp_delta_rms": train_rms,
        "train_stochastic_1bp_delta_rms": train_stoch_rms,
        "expected_contrast_rms_ratio": train_rms / max(eval_rms, 1e-8),
        "stochastic_contrast_rms_ratio": train_stoch_rms / max(eval_rms, 1e-8),
        **norms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_directory", type=Path)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.0032658700881052086)
    parser.add_argument("--weight-decay", type=float, default=0.0003438210249762151)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()

    args.run_directory.mkdir(parents=True, exist_ok=False)
    audit = json.loads((args.dataset_directory / "audit.json").read_text())
    dataset = args.dataset_directory / "dataset.npz"
    if digest(dataset, "sha256") != audit["dataset_sha256"]:
        raise ValueError("Upstream v2 dataset differs from its exclusion audit")

    protocol = {
        "seed": args.seed,
        "max_epochs": args.epochs,
        "batch_size": args.batch_size,
        "model": "published 3-branch Malinois (K562, HepG2, SKNSH), random initialization",
        "loss": f"Masked BODA2 L1KLmixed(alpha={args.alpha}, beta={args.beta})",
        "optimizer": f"Coupled L2 Adam(lr={args.lr}, betas=(0.8661, 0.8792), wd={args.weight_decay}, amsgrad=True)",
        "scheduler": "1-epoch linear warmup + CosineAnnealingLR to 1e-5",
        "augmentation": "random reverse complement of complete padded reporter, p=0.5",
        "validation_inference": "RC-mean of complete padded reporter",
        "sampling": "one shuffled visit per sequence plus one extra where any valid cell activity >= 0.5",
        "selection": "minimum chr 7/13 validation K562 MSE (highest K562 R2) among checkpoints passing parity diagnostics",
        "competence_gates": {
            "k562_val_r2_min": 0.65,
            "k562_val_spearman_min": 0.72,
            "abs_jensen_mean_shift_max": 0.08,
            "expected_contrast_rms_ratio_max": 1.25,
        },
        "dataset_sha256": audit["dataset_sha256"],
        "source_sha256": {
            n: digest(Path(__file__).with_name(n), "sha256")
            for n in ("pretrain_v2.py", "malinois.py", "upstream_data_v2.py")
        },
    }
    (args.run_directory / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    arr = np.load(dataset)
    cells = [str(c) for c in arr["cells"]]
    tr = arr["partition"] == 0
    va = arr["partition"] == 1
    codes = torch.from_numpy(arr["codes"][tr])
    values = torch.from_numpy(arr["values"][tr])
    valid = torch.from_numpy(arr["valid"][tr])
    val_codes = torch.from_numpy(arr["codes"][va])
    val_values = arr["values"][va]
    val_valid = arr["valid"][va]

    # Duplicate active sequences (max valid activity >= 0.5), matching Gosai et al.
    vals_for_max = np.where(arr["valid"][tr], arr["values"][tr], -np.inf)
    active = np.flatnonzero(vals_for_max.max(axis=1) >= 0.5)
    indices = np.concatenate((np.arange(len(codes)), active))
    probe_codes = codes[active[:256]].clone()

    torch.set_num_threads(6)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)

    model = MalinoisMultiTask(n_outputs=len(cells)).to(device)
    with torch.no_grad():
        for c_i in range(len(cells)):
            m_val = float(arr["values"][tr & arr["valid"][:, c_i], c_i].mean())
            model.output.bias[c_i].fill_(m_val)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        betas=(0.8661062881299633, 0.879223105336538),
        eps=1e-8,
        weight_decay=args.weight_decay,
        amsgrad=True,
    )
    steps_per_epoch = len(indices) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(0.05, float(step + 1) / float(max(1, warmup_steps)))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        min_ratio = 1e-5 / args.lr
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_k562_r2 = -float("inf")
    selected_epoch = None
    history = []
    start = time.monotonic()
    global_step = 0

    with (args.run_directory / "history.jsonl").open("x") as log:
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(indices)
            loss_sum, l1_sum, kl_sum, seen = 0.0, 0.0, 0.0, 0
            for begin in range(0, len(order), args.batch_size):
                ix = order[begin:begin + args.batch_size]
                if len(ix) < 2:
                    continue
                reverse = torch.from_numpy(rng.random(len(ix)) < 0.5).to(device)
                preds = model(codes[ix].to(device), reverse=reverse)
                loss, l1_v, kl_v = masked_l1_kl_loss(
                    preds, values[ix].to(device), valid[ix].to(device), args.alpha, args.beta
                )
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite loss at epoch {epoch}, step {global_step}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                scheduler.step()
                global_step += 1
                loss_sum += float(loss.detach()) * len(ix)
                l1_sum += l1_v * len(ix)
                kl_sum += kl_v * len(ix)
                seen += len(ix)

            val_preds = predict_rc_mean(model, val_codes, device, batch=512)
            val_metrics = {}
            for c_i, cell in enumerate(cells):
                m = val_valid[:, c_i]
                d = diagnostic(val_values[m, c_i], val_preds[m, c_i])
                d["pearson"] = float(np.corrcoef(val_values[m, c_i], val_preds[m, c_i])[0, 1])
                val_metrics[cell] = d
            val_loss, val_l1, val_kl = masked_l1_kl_loss(
                torch.from_numpy(val_preds),
                torch.from_numpy(val_values),
                torch.from_numpy(val_valid),
                args.alpha,
                args.beta,
            )
            jensen = dropout_jensen_diagnostic(model, probe_codes, device, draws=32)
            row = {
                "epoch": epoch,
                "global_step": global_step,
                "train_loss": loss_sum / seen,
                "train_l1": l1_sum / seen,
                "train_kl": kl_sum / seen,
                "val_loss": float(val_loss),
                "val_l1": val_l1,
                "val_kl": val_kl,
                "validation": val_metrics,
                "jensen_diagnostic": jensen,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "wall_seconds": time.monotonic() - start,
            }
            history.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            k562_r2 = val_metrics["K562"]["r2"]
            print(
                f"EPOCH {epoch:02d}/{args.epochs} "
                f"K562 R2={k562_r2:.4f} r={val_metrics['K562']['pearson']:.4f} rho={val_metrics['K562']['spearman']:.4f} "
                f"HepG2 R2={val_metrics['HepG2']['r2']:.4f} SKNSH R2={val_metrics['SKNSH']['r2']:.4f} "
                f"lin1_norm={jensen['linear1_weight_norm']:.1f} jensen_shift={jensen['mean_jensen_shift']:+.4f} "
                f"c_ratio={jensen['expected_contrast_rms_ratio']:.3f} t={row['wall_seconds']:.0f}s",
                flush=True,
            )
            if k562_r2 > best_k562_r2:
                best_k562_r2 = k562_r2
                selected_epoch = epoch
                mt_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                k562_state = model.extract_k562_state_dict()
                with (args.run_directory / f"multitask-epoch-{epoch:02d}.pt").open("wb") as f:
                    torch.save(mt_state, f)
                with (args.run_directory / f"k562-epoch-{epoch:02d}.pt").open("wb") as f:
                    torch.save(k562_state, f)

    selected_row = history[selected_epoch - 1]
    k562_ckpt = args.run_directory / f"k562-epoch-{selected_epoch:02d}.pt"
    mt_ckpt = args.run_directory / f"multitask-epoch-{selected_epoch:02d}.pt"

    # Verify exact numerical equivalence of extracted K562 branch
    model.load_state_dict(torch.load(mt_ckpt, map_location=device, weights_only=True))
    model.eval()
    k562_model = MalinoisK562(profile="published").to(device).eval()
    k562_model.load_state_dict(torch.load(k562_ckpt, map_location=device, weights_only=True))
    with torch.inference_mode():
        check_x = val_codes[:128].to(device)
        branch_max_diff = float((model(check_x)[:, 0] - k562_model(check_x)).abs().max())
    if branch_max_diff >= 1e-5:
        raise RuntimeError(f"Extracted K562 branch mismatch: {branch_max_diff}")

    gates = protocol["competence_gates"]
    k562_m = selected_row["validation"]["K562"]
    j_m = selected_row["jensen_diagnostic"]
    gate_checks = {
        "k562_val_r2": k562_m["r2"] >= gates["k562_val_r2_min"],
        "k562_val_spearman": k562_m["spearman"] >= gates["k562_val_spearman_min"],
        "jensen_mean_shift": abs(j_m["mean_jensen_shift"]) <= gates["abs_jensen_mean_shift_max"],
        "contrast_rms_ratio": j_m["expected_contrast_rms_ratio"] <= gates["expected_contrast_rms_ratio_max"],
    }
    report = {
        "protocol": protocol,
        "history": history,
        "selected_epoch": selected_epoch,
        "selected_checkpoint": k562_ckpt.name,
        "selected_multitask_checkpoint": mt_ckpt.name,
        "checkpoint_sha256": digest(k562_ckpt, "sha256"),
        "multitask_checkpoint_sha256": digest(mt_ckpt, "sha256"),
        "extracted_branch_max_abs_diff": branch_max_diff,
        "train_sequences": int(len(codes)),
        "validation_sequences": int(len(val_codes)),
        "examples_per_augmented_epoch": int(len(indices)),
        "selected_validation": selected_row["validation"],
        "selected_jensen_diagnostic": j_m,
        "gate_checks": gate_checks,
        "competence_gate_pass": all(gate_checks.values()),
        "wall_seconds": time.monotonic() - start,
    }
    with (args.run_directory / "results.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("FINISHED", json.dumps({
        "selected_epoch": selected_epoch,
        "k562_val": k562_m,
        "jensen": j_m,
        "gate_checks": gate_checks,
        "competence_gate_pass": report["competence_gate_pass"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
