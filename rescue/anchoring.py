"""L2 starting-point penalty, leaving the final affine readout unpenalized."""

from math import isfinite
import torch


READOUT_KEYS = {"activity.11.weight", "activity.11.bias"}


class StartingPointPenalty:
    """lambda/2 times the summed squared displacement of non-readout parameters.

    This is an explicit loss term, not optimizer weight decay. References are
    detached clones of the common initializer. Buffers are never penalized.
    """

    def __init__(self, model, initial, strength):
        self.strength = float(strength)
        if not isfinite(self.strength) or self.strength < 0:
            raise ValueError("Anchor strength must be finite and nonnegative")
        self.parameters = {k: p for k, p in model.named_parameters() if k not in READOUT_KEYS}
        if not self.parameters:
            raise ValueError("No parameters to anchor")
        self.reference = {}
        for name, value in self.parameters.items():
            if value.shape != initial[name].shape:
                raise ValueError(f"Initializer shape mismatch for {name}")
            self.reference[name] = initial[name].detach().to(device=value.device, dtype=value.dtype).clone()

    def squared_distance(self):
        return torch.stack([(p - self.reference[name]).square().sum()
                            for name, p in self.parameters.items()]).sum()

    def __call__(self):
        if not self.strength:
            return next(iter(self.parameters.values())).new_zeros(())
        return .5 * self.strength * self.squared_distance()


def drift(state, initial):
    """CPU float64 state displacement, separately for features and readout."""
    squares = {name: float((value.detach().cpu().double() - initial[name].cpu().double()).square().sum())
               for name, value in state.items() if value.is_floating_point()}
    return {"feature_squared_distance": sum(v for k, v in squares.items() if k not in READOUT_KEYS),
            "readout_squared_distance": sum(v for k, v in squares.items() if k in READOUT_KEYS),
            "per_tensor_squared_distance": squares}
