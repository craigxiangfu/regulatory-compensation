"""A shared nonfocal substitution on two oriented parent sequences."""

from dataclasses import dataclass


DNA = frozenset("ACGT")


@dataclass(frozen=True, order=True)
class Edit:
    position: int
    reference: str
    alternate: str

    def __post_init__(self):
        if self.position < 0 or self.reference not in DNA or self.alternate not in DNA:
            raise ValueError("Expected a zero-based position and two DNA bases")
        if self.reference == self.alternate:
            raise ValueError("A substitution must change the base")

    def apply(self, sequence: str) -> str:
        if self.position >= len(sequence) or sequence[self.position] != self.reference:
            raise ValueError("Edit does not match the parent sequence")
        return sequence[:self.position] + self.alternate + sequence[self.position + 1:]


@dataclass(frozen=True)
class ParentPair:
    high: str
    low: str

    def __post_init__(self):
        if len(self.high) != len(self.low) or set(self.high + self.low) - DNA:
            raise ValueError("Expected equal-length ACGT parent sequences")
        if sum(high != low for high, low in zip(self.high, self.low)) != 1:
            raise ValueError("Dense-map parents must differ by exactly one focal SNV")

    def quartet(self, edit: Edit) -> tuple[str, str, str, str]:
        return self.high, self.low, edit.apply(self.high), edit.apply(self.low)
