"""Deterministic feature caching for restricted Malinois readout adaptation.

The existing model performs all feature computation. A temporary local hook
observes the input to its final affine layer; no architecture is reimplemented.
Caches contain the mean forward/whole-reporter-RC features, so a trainable final
affine readout is algebraically equivalent to the model's RC-mean prediction.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _final_layer(model):
    if getattr(model, "orientation_policy", None) != "rc_mean":
        raise ValueError("Restricted features require the rc_mean orientation policy")
    if len(model.activity) != 12:
        raise ValueError("Expected the published twelve-module Malinois activity head")
    layer = model.activity[11]
    if tuple(layer.weight.shape) != (1, 140, 1) or tuple(layer.bias.shape) != (1, 1, 1):
        raise ValueError("Expected the final 140-to-one Malinois affine layer")
    return layer


def freeze_for_readout(model):
    """Freeze all parameters except activity.11 and disable dropout/BN updates.

    The returned model stays in evaluation mode while its final 141 parameters
    remain differentiable. Train a separate ``FeatureReadout`` on cached
    features without calling ``model.train()`` on this frozen feature source.
    """
    final = _final_layer(model)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    final.weight.requires_grad_(True)
    final.bias.requires_grad_(True)
    return model


@torch.inference_mode(False)
@torch.no_grad()
def extract_features(model, codes, *, batch_size=256, output_device="cpu", reverse=False):
    """Return detached features shaped ``(*codes.shape[:-1], 140)``.

    Inputs may be sequences or locus-grouped sequences, with 200 base codes
    each. Processing is chunked by individual sequences. The model must be in
    evaluation mode, so chunking cannot change dropout or BatchNorm behavior.
    ``reverse`` has the same boolean/per-sequence tensor meaning as the model;
    changing it only swaps the two orientations in their symmetric mean.

    Features default to CPU for compact persistent caches. They are valid only
    while every pre-readout parameter, buffer and preprocessing policy remains
    unchanged. Save the source checkpoint hash and orientation policy alongside
    any persistent cache. Extraction does not modify model state or parameters.
    Returned tensors are ordinary detached tensors, including when the caller
    is inside inference_mode, so a trainable readout may save them for backward.
    """
    final = _final_layer(model)
    if model.training or any(layer.training for layer in model.modules()
                             if isinstance(layer, (nn.Dropout, nn.modules.batchnorm._BatchNorm))):
        raise ValueError("Feature extraction requires eval mode with frozen dropout and BatchNorm")
    if codes.ndim not in (2, 3) or codes.shape[-1] != 200:
        raise ValueError("Expected sequences or grouped 200-base sequences")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    shape = codes.shape[:-1]
    flattened = codes.reshape(-1, 200)
    if isinstance(reverse, torch.Tensor):
        if reverse.numel() != len(flattened):
            raise ValueError("reverse must have one flag per input sequence")
        reverse = reverse.reshape(-1)
    if not len(flattened):
        return torch.empty((*shape, 140), dtype=final.weight.dtype, device=output_device)
    captured = []

    def capture(_module, arguments):
        captured.append(arguments[0].detach())

    handle = final.register_forward_pre_hook(capture)
    features = []
    try:
        for start in range(0, len(flattened), batch_size):
            chunk = flattened[start:start + batch_size].to(final.weight.device)
            flags = reverse[start:start + len(chunk)] if isinstance(reverse, torch.Tensor) else reverse
            captured.clear()
            model(chunk, reverse=flags)
            if len(captured) != 1 or captured[0].shape != (2 * len(chunk), 140):
                raise RuntimeError("Unexpected final-layer hook invocation or RC feature shape")
            # A 2D input becomes (sequences, 2 orientations, 200) in the
            # development wrapper. Adjacent flattened rows are the pair.
            paired = captured[0].reshape(len(chunk), 2, 140)
            averaged = (paired[:, 0] + paired[:, 1]) * .5
            features.append(averaged.to(output_device))
    finally:
        handle.remove()
    return torch.cat(features).reshape(*shape, 140)


class FeatureReadout(nn.Module):
    """A 141-parameter affine head, keeping the source parameter shapes."""

    def __init__(self, weight, bias):
        super().__init__()
        if tuple(weight.shape) != (1, 140, 1) or tuple(bias.shape) != (1, 1, 1):
            raise ValueError("Expected weight (1,140,1) and bias (1,1,1)")
        self.weight = nn.Parameter(weight.detach().clone())
        self.bias = nn.Parameter(bias.detach().clone())

    @classmethod
    def from_model(cls, model):
        final = _final_layer(model)
        return cls(final.weight, final.bias)

    def forward(self, features):
        return F.linear(features, self.weight[0].T, self.bias[0, 0]).squeeze(-1)

    @torch.no_grad()
    def copy_to_model(self, model):
        """Copy the fitted affine parameters back without changing the encoder."""
        final = _final_layer(model)
        final.weight.copy_(self.weight)
        final.bias.copy_(self.bias)
        return model
