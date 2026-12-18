"""Deterministic, exact fitting-population objective for development controls."""

import numpy as np
import torch

from .development_objective import population_objective
from .objective_v2 import population_metadata
from .pilot import GAMMA, MIN_GAP, nominate_element


@torch.inference_mode()
def deterministic_objective(model, data, config, arm, device):
    """Average full per-locus fitting objectives without dropout or sampling.

    ``data`` must contain only the fitting candidates whose objective is being
    inspected. All regression candidates and all reliable preference pairs are
    included. Metadata is rebuilt exclusively from these fitting labels and
    their errors, never from validation or unused-edit labels. Predictions use
    the same ``nominate_element`` path and model orientation policy as ordinary
    development diagnostics. Loss arithmetic uses float32 CPU tensors.

    ``components`` are unweighted component means; ``loss`` applies the active
    configuration weights. No-pair loci contribute zero preference loss and
    retain explicit flags/counts. As with other diagnostics, the model remains
    in evaluation mode afterward. This deterministic evaluation is not the
    expectation of the nonlinear objective over training dropout draws.
    """
    if arm not in ("activity", "aware"):
        raise ValueError("arm must be 'activity' or 'aware'")
    if not data:
        raise ValueError("A fitting-population objective needs at least one locus")
    aware = arm == "aware"
    weights = config["weights"]
    temperature = config["temperature"]
    gamma, minimum_gap = config.get("gamma", GAMMA), config.get("minimum_gap", MIN_GAP)
    rows = []
    for element, item in data.items():
        if not len(item.edits):
            raise ValueError(f"No fitting candidates for {element}")
        predicted, _, _ = nominate_element(model, item.parents, item.mutants, device)
        predicted = predicted.detach().to(device="cpu", dtype=torch.float32)
        measured = item.measured.detach().to(device="cpu", dtype=torch.float32)
        errors = item.errors.detach().to(device="cpu", dtype=torch.float32)
        metadata = population_metadata(measured, errors, gamma, minimum_gap)
        pairs = torch.as_tensor(metadata["pairs"], dtype=torch.long)
        has_preferences = bool(len(pairs))
        pair_predictions = (predicted[pairs].unsqueeze(0) if has_preferences
                            else predicted.new_zeros((1, 1, 2, 4)))
        loss, parts = population_objective(
            predicted.unsqueeze(0), measured.unsqueeze(0), errors.unsqueeze(0),
            [metadata["candidate_count"]], [metadata["effect_weight_sum"]],
            [metadata["interaction_weight_sum"]], pair_predictions, [has_preferences],
            aware=aware, gamma=gamma, weights=weights, temperature=temperature,
        )
        if not torch.isfinite(loss) or any(not torch.isfinite(value) for value in parts.values()):
            raise ValueError(f"Nonfinite fitting objective for {element}")
        active = {"activity": True,
                  "effect": aware and weights[0] > 0,
                  "interaction": aware and weights[1] > 0,
                  "preference": aware and weights[2] > 0 and has_preferences}
        rows.append({"element": str(element), "loss": float(loss),
                     "components": {name: float(value) for name, value in parts.items()},
                     "candidate_count": metadata["candidate_count"],
                     "reliable_preference_pairs": len(pairs),
                     "has_preferences": has_preferences, "active_components": active})
    return {"loss": float(np.mean([row["loss"] for row in rows])),
            "components": {name: float(np.mean([row["components"][name] for row in rows]))
                           for name in rows[0]["components"]},
            "per_element": rows}
