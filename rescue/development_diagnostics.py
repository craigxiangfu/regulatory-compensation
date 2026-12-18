"""Per-locus diagnostics for new development fits; no confidence intervals.

Every macro value is a mean of defined per-locus statistics, never a pooled
candidate statistic. Top-five outcomes use only eligible loci; when none are
eligible those three macro values are None and other diagnostics remain usable.
"""

import numpy as np
import torch
from torch.nn import functional as F

from .audit_results import diagnostic, quantities
from .objective import reliable_gap
from .pilot import MIN_GAP, nominate_element


QUANTITIES = ("activity", "high_effect", "low_effect", "interaction", "utility", "effect")
STATISTICS = ("mae", "r2", "spearman", "predicted_sd", "measured_sd")
ZERO_BASELINES = ("high_effect", "low_effect", "effect", "interaction")
TOP_OUTCOMES = ("top5_utility", "top5_restoration", "top5_disturbance")


@torch.inference_mode()
def evaluate(model, data, elements, device):
    """Evaluate an Element mapping with the model's own orientation policy.

    Zero-MSE skill is ``1 - mean((target-prediction)^2)/mean(target^2)``
    within each locus; macro skill averages those locus skills. It is None
    where the zero baseline has exactly zero squared error. Combined ``effect``
    metrics concatenate the two backgrounds within each locus before scoring.
    Undefined correlations and R2 values are excluded from their macro means;
    ``defined_loci`` records the contributing locus count for every macro value.
    Empty element collections produce None macro values and zero eligible loci.
    """
    metric_names = [f"{quantity}_{stat}" for quantity in QUANTITIES for stat in STATISTICS]
    metric_names += [f"{name}_{suffix}" for name in ZERO_BASELINES
                     for suffix in ("mse", "zero_mse_skill")]
    metric_names += [f"zero_{name}_{suffix}" for name in ZERO_BASELINES for suffix in ("mae", "mse")]
    metric_names += ["activity_loss", "activity_mse", "predicted_gap", "measured_gap",
                     "parent_gap_mae", *TOP_OUTCOMES]
    rows = []
    for element in elements:
        item = data[element]
        prediction, _, top = nominate_element(model, item.parents, item.mutants, device)
        if not torch.isfinite(prediction).all():
            raise ValueError(f"Nonfinite development predictions for {element}")
        predicted = quantities(prediction.double().numpy())
        measured = quantities(item.measured.double().cpu().numpy())
        for values in (predicted, measured):
            values["effect"] = np.concatenate((values["high_effect"], values["low_effect"]))
        row = {"element": str(element)}
        for quantity in QUANTITIES:
            row.update({f"{quantity}_{stat}": value for stat, value in
                        diagnostic(measured[quantity], predicted[quantity]).items()})
        row["activity_loss"] = float(F.smooth_l1_loss(torch.from_numpy(predicted["activity"]),
                                                     torch.from_numpy(measured["activity"]), beta=.5))
        row["activity_mse"] = float(np.square(measured["activity"] - predicted["activity"]).mean())
        for name in ZERO_BASELINES:
            zero_mse = float(np.square(measured[name]).mean())
            mse = float(np.square(measured[name] - predicted[name]).mean())
            row.update({f"zero_{name}_mae": float(np.abs(measured[name]).mean()),
                        f"zero_{name}_mse": zero_mse, f"{name}_mse": mse,
                        f"{name}_zero_mse_skill": 1 - mse / zero_mse if zero_mse else None})
        gap = float(item.measured[0, 0] - item.measured[0, 1])
        predicted_gap = float(prediction[0, 0] - prediction[0, 1])
        row.update(predicted_gap=predicted_gap, measured_gap=gap,
                   parent_gap_mae=abs(predicted_gap - gap))
        eligible = bool(reliable_gap(item.measured[0], item.errors[0], MIN_GAP))
        row["eligible"] = eligible
        row.update({name: None for name in TOP_OUTCOMES})
        if eligible:
            top_indices = top.numpy()
            selected = item.measured[top].double().cpu().numpy()
            high = float(item.measured[0, 0])
            row.update(top5_utility=float(measured["utility"][top_indices].mean()),
                       top5_restoration=float(1 - np.abs(selected[:, 3] - high).mean() / gap),
                       top5_disturbance=float(np.abs(selected[:, 2] - high).mean()))
        rows.append(row)
    macro, defined_loci = {}, {}
    for name in metric_names:
        defined = [row[name] for row in rows if row[name] is not None]
        macro[name] = float(np.mean(defined)) if defined else None
        defined_loci[name] = len(defined)
    return {"macro": macro, "per_element": rows,
            "eligible_loci": sum(row["eligible"] for row in rows),
            "defined_loci": defined_loci}
