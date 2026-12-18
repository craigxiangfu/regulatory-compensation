import unittest

import numpy as np
import torch

from rescue.malinois import MalinoisK562, encode_inserts
from rescue.upstream_data import NearIndex, reverse_complement


class UpstreamExclusionTests(unittest.TestCase):
    def test_augmentation_reverses_the_complete_padded_reporter(self):
        torch.set_num_threads(2)
        model = MalinoisK562().eval()
        codes = torch.randint(4, (2, 200), dtype=torch.uint8)
        captured = []
        hook = model.encoder.register_forward_pre_hook(lambda module, args: captured.append(args[0].clone()))
        with torch.inference_mode():
            default = model(codes)
            false = model(codes, reverse=torch.zeros(2, dtype=torch.bool))
            model(codes, reverse=torch.ones(2, dtype=torch.bool))
        hook.remove()
        torch.testing.assert_close(default, false, atol=0, rtol=0)
        torch.testing.assert_close(captured[2], captured[0].flip((1, 2)), atol=0, rtol=0)

    def test_seed_search_matches_exhaustive_both_strands_and_boundary_shifts(self):
        rng = np.random.default_rng(884)
        alphabet = np.array(list("ACGT"))
        targets = ["".join(alphabet[rng.integers(4, size=n)]) for n in (189, 192, 197, 200)]
        queries = []
        for target in targets:
            for reverse in (False, True):
                seq = reverse_complement(target) if reverse else target
                for offset in (-20, -9, 0, 11, 20):
                    for mismatches in (0, 9, 11):
                        query = list("".join(alphabet[rng.integers(4, size=200)]))
                        a, b = max(offset, 0), max(-offset, 0)
                        n = min(200 - a, len(seq) - b)
                        query[a:a+n] = seq[b:b+n]
                        for p in rng.choice(np.arange(a, a+n), mismatches, replace=False):
                            query[p] = alphabet[(list(alphabet).index(query[p]) + 1) % 4]
                        queries.append("".join(query))
        queries.extend("".join(alphabet[rng.integers(4, size=200)]) for _ in range(10))
        exhaustive = []
        for query in queries:
            hit = False
            for target in targets:
                for seq in (target, reverse_complement(target)):
                    for offset in range(-20, 21):
                        a, b = max(offset, 0), max(-offset, 0)
                        n = min(200 - a, len(seq) - b)
                        if n >= 180 and sum(x == y for x, y in zip(query[a:a+n], seq[b:b+n])) * 100 >= 95*n:
                            hit = True
            exhaustive.append(hit)
        found, _ = NearIndex(targets).search(encode_inserts(queries).numpy())
        np.testing.assert_array_equal(found, exhaustive)
        self.assertTrue(found.any())
        self.assertTrue((~found).any())


if __name__ == "__main__":
    unittest.main()
