"""K562 branch of Malinois, with an explicit legacy profile for old checkpoints."""

from collections.abc import Iterable
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


# Reporter flanks from the Malinois authors' BODA2 constants, commit d74deca.
UPSTREAM = (
    "ACGAAAATGTTGGATGCTCATACTCGTCCTTTTTCAATATTATTGAAGCATTTATCAGGGTTACTAGTACGTCTCTCAAGGATAAGTAAGTAATATTAAGGTAC"
    "GGGAGGTATTGGACAGGCCGCAATAAAATATCTTTATTTTCATTACATCTGTGTGTTGGTTTTTTGTGTGAATCGATAGTACTAACATACGCTCTCCATCAAAA"
    "CAAAACGAAACAAAACAAACTAGCAAAATAGGCTGTCCCCAGTGCAAGTGCAGGTGCCAGAACATTTCTCTGGCCTAACTGGCCGCTTGACG"
)[-200:]
DOWNSTREAM = (
    "CACTGCGGCTCCTGCGATCTAACTGGCCGGTACCTGAGCTCGCTAGCCTCGAGGATATCAAGATCTGGCCTCGGCGGCCAAGCTTAGACACTAGAGGGTATATA"
    "ATGGAAGCTCGACTTCCAGCTTGGCAATCCGGTACTGTTGGTAAAGCCACCATGGTGAGCAAGGGCGAGGAGCTGTTCACCGGGGTGGTGCCCATCCTGGTCGA"
    "GCTGGACGGCGACGTAAACGGCCACAAGTTCAGCGTGTCCGGCGAGGGCGAGGGCGATGCCACCTACGGCAAGCTGACCCTGAAGTTCATCT"
)[:200]


BASES = b"ACGT"
BASE_CODES = bytes(BASES.index(byte) if byte in BASES else 255 for byte in range(256))


def encode_inserts(sequences: Iterable[str]) -> torch.Tensor:
    codes = bytearray()
    for sequence in sequences:
        if len(sequence) != 200:
            raise ValueError("Expected a 200-base reporter sequence")
        codes.extend(sequence.encode("ascii").translate(BASE_CODES))
    if 255 in codes:
        raise ValueError("Reporter sequences must contain only A, C, G and T")
    return torch.frombuffer(codes, dtype=torch.uint8).reshape(-1, 200)


PUBLISHED_LINEAR_DROPOUT = 0.11625456877954289
PUBLISHED_BRANCH_DROPOUT = 0.5757068086404574


class SingleBranchLinear(nn.Module):
    """One branch of BODA2 GroupedLinear, including its initialization convention."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(1, 1, out_features))
        nn.init.kaiming_uniform_(self.weight, a=sqrt(3))
        nn.init.uniform_(self.bias, -1 / sqrt(in_features * out_features),
                         1 / sqrt(in_features * out_features))

    def forward(self, values):
        return F.linear(values, self.weight[0].T, self.bias[0, 0])


class MalinoisK562(nn.Module):
    def __init__(self, profile="published"):
        super().__init__()
        if profile not in ("legacy", "published"):
            raise ValueError(f"Unknown architecture profile: {profile}")
        self.profile = profile
        self.register_buffer("left", encode_inserts([UPSTREAM])[0].long())
        self.register_buffer("right", encode_inserts([DOWNSTREAM])[0].long())
        self.encoder = nn.Sequential(
            nn.Conv1d(4, 300, 19, padding=9), nn.BatchNorm1d(300), nn.ReLU(), nn.MaxPool1d(3),
            nn.Conv1d(300, 200, 11, padding=5), nn.BatchNorm1d(200), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(200, 200, 7, padding=3), nn.BatchNorm1d(200), nn.ReLU(),
            nn.ConstantPad1d((1, 1), 0), nn.MaxPool1d(4), nn.Flatten(),
        )
        if profile == "legacy":
            self.activity = nn.Sequential(
                nn.Linear(2600, 1000), nn.BatchNorm1d(1000), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(1000, 140), nn.ReLU6(),
                nn.Linear(140, 140), nn.ReLU6(),
                nn.Linear(140, 140), nn.Linear(140, 1),
            )
        else:
            # Values verified in the released torch_checkpoint.pt model_hparams,
            # not the constructor defaults of BassetBranched.
            self.activity = nn.Sequential(
                nn.Linear(2600, 1000), nn.BatchNorm1d(1000), nn.ReLU(),
                nn.Dropout(PUBLISHED_LINEAR_DROPOUT),
                SingleBranchLinear(1000, 140), nn.ReLU(), nn.Dropout(PUBLISHED_BRANCH_DROPOUT),
                SingleBranchLinear(140, 140), nn.ReLU(), nn.Dropout(PUBLISHED_BRANCH_DROPOUT),
                SingleBranchLinear(140, 140), SingleBranchLinear(140, 1),
            )

    def forward(self, codes: torch.Tensor, reverse=False) -> torch.Tensor:
        shape = codes.shape[:-1]
        if codes.ndim not in (2, 3):
            raise ValueError("Expected sequences or a batch of grouped sequences")
        codes = codes.reshape(-1, 200)
        batch = codes.shape[0]
        padded = torch.cat((self.left.expand(batch, -1), codes.long(),
                            self.right.expand(batch, -1)), dim=1)
        # Authors' augmentation reverses the complete padded reporter, rather
        # than reversing the insert while leaving the vector context fixed.
        if isinstance(reverse, torch.Tensor):
            padded = torch.where(reverse.reshape(-1, 1), 3 - padded.flip(-1), padded)
        elif reverse:
            padded = 3 - padded.flip(-1)
        one_hot = F.one_hot(padded, num_classes=4).transpose(1, 2).float()
        hidden = self.encoder(one_hot)
        for layer in self.activity:
            if isinstance(layer, nn.Dropout) and len(shape) == 2 and self.training:
                # A common stochastic function for all sequences of each locus.
                # Independent masks otherwise create nonzero mutation effects
                # even when parent and mutant sequences are identical.
                mask = F.dropout(hidden.new_ones(shape[0], 1, hidden.shape[-1]),
                                 p=layer.p, training=True)
                hidden = (hidden.reshape(*shape, -1) * mask).flatten(0, 1)
            else:
                hidden = layer(hidden)
        return hidden.squeeze(1).reshape(shape)

    def load_published_state(self, state):
        """Load the K562 (index zero) branch for architecture verification only."""
        if self.profile != "published":
            raise ValueError("Published weights require the published profile")
        current = self.state_dict()
        for conv, index in ((1, 0), (2, 4), (3, 8)):
            for suffix in ("weight", "bias"):
                current[f"encoder.{index}.{suffix}"] = state[f"conv{conv}.conv.{suffix}"]
            for suffix in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                current[f"encoder.{index + 1}.{suffix}"] = state[f"conv{conv}.bn_layer.{suffix}"]
        for suffix in ("weight", "bias"):
            current[f"activity.0.{suffix}"] = state[f"linear1.linear.{suffix}"]
        for suffix in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
            current[f"activity.1.{suffix}"] = state[f"linear1.bn_layer.{suffix}"]
        for source, index in (("branched.branched_layer_1", 4),
                              ("branched.branched_layer_2", 7),
                              ("branched.branched_layer_3", 10), ("output", 11)):
            for suffix in ("weight", "bias"):
                current[f"activity.{index}.{suffix}"] = state[f"{source}.{suffix}"][:1]
        self.load_state_dict(current)
