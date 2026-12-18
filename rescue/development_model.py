"""Development-only Malinois policies with unchanged checkpoint structure.

Dropout scale and orientation policy are protocol settings, not state-dict
entries. Record both alongside every fitted checkpoint. Existing experiment
code and its saved checkpoints remain unchanged.
"""

import math

import torch
from torch import nn

from .malinois import MalinoisK562


class DevelopmentMalinoisK562(MalinoisK562):
    """Published architecture with configurable dropout and orientation policy.

    ``forward`` delegates exactly to the existing model. ``rc_mean`` averages
    scalar outputs for a reporter and its whole-reporter reverse complement,
    during both training and evaluation. It does not reverse just the insert.

    In a grouped input (loci, sequences, 200), both orientations are appended
    on the sequence axis before the one model call. The inherited dropout
    therefore shares one mask across every sequence and orientation per locus.
    With an ungrouped (sequences, 200) input, each sequence and its reverse
    complement form one independent dropout group.

    Task transfer should freeze BatchNorm running statistics. Call ``train()``
    followed by ``freeze_batchnorm_stats()`` after each validation phase.
    BatchNorm affine parameters remain trainable.
    """

    def __init__(self, dropout_scale=1.0, orientation_policy="forward"):
        if not math.isfinite(dropout_scale) or dropout_scale < 0:
            raise ValueError("dropout_scale must be finite and nonnegative")
        if orientation_policy not in ("forward", "rc_mean"):
            raise ValueError("orientation_policy must be 'forward' or 'rc_mean'")
        super().__init__()
        for layer in self.modules():
            if isinstance(layer, nn.Dropout):
                scaled = layer.p * dropout_scale
                if scaled >= 1:
                    raise ValueError("Scaled dropout probabilities must be less than one")
                layer.p = scaled
        self.dropout_scale = float(dropout_scale)
        self.orientation_policy = orientation_policy

    def freeze_batchnorm_stats(self):
        """Freeze running statistics without freezing affine parameters."""
        for layer in self.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.eval()
        return self

    def forward(self, codes, reverse=False):
        if self.orientation_policy == "forward":
            return super().forward(codes, reverse=reverse)
        if codes.ndim not in (2, 3) or codes.shape[-1] != 200:
            raise ValueError("Expected sequences or grouped 200-base sequences")
        grouped = codes if codes.ndim == 3 else codes.unsqueeze(1)
        loci, sequences = grouped.shape[:2]
        if isinstance(reverse, torch.Tensor):
            if reverse.numel() != loci * sequences:
                raise ValueError("reverse must have one flag per input sequence")
            first = reverse.to(device=codes.device, dtype=torch.bool).reshape(loci, sequences)
        else:
            first = torch.full((loci, sequences), bool(reverse), dtype=torch.bool,
                               device=codes.device)
        flags = torch.cat((first, ~first), dim=1)
        paired = torch.cat((grouped, grouped), dim=1)
        prediction = super().forward(paired, reverse=flags)
        averaged = (prediction[:, :sequences] + prediction[:, sequences:]) * 0.5
        return averaged if codes.ndim == 3 else averaged.squeeze(1)
