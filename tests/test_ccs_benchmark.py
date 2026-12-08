import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ccs_benchmark import guided_search
from experiment import EPS, VOCAB, LENGTHS, enumerate_space, embed_prompt, score, score_gradient
from taylor_certificate import gradient_lipschitz_bound, move_certificate


class CCSTest(unittest.TestCase):
    def test_budget_and_reproducibility(self):
        for length in LENGTHS:
            for budget in (1, 2, 3, 12, 72):
                for charge in (0, 1):
                    for certified in (False, True):
                        result = guided_search(length, budget, 7, certified, charge)
                        self.assertEqual(result, guided_search(length, budget, 7, certified, charge))
                        prompt, value, calls, gradients, ranked, certificates, skipped = result
                        self.assertEqual(calls + charge*gradients, budget)
                        self.assertAlmostEqual(value, score(prompt), places=12)
                        self.assertEqual(certificates, ranked if certified else 0)
                        self.assertLessEqual(skipped, certificates)

    def test_invalid_budget(self):
        for args in ((0, 1, 0, True, 0), (2, 0, 0, True, 0), (2, 2, 0, True, 2)):
            with self.assertRaises(ValueError):
                guided_search(*args)

    def test_full_neighborhood_screening(self):
        bound = gradient_lipschitz_bound()
        rejected = total = 0
        for length in LENGTHS:
            for prompt in enumerate_space(length):
                origin = embed_prompt(prompt)
                gradient = score_gradient(origin)
                base = score(prompt)
                gains, surviving = [], []
                for i, old in enumerate(prompt):
                    for token in VOCAB:
                        if token == old:
                            continue
                        candidate = prompt[:i] + (token,) + prompt[i+1:]
                        upper = move_certificate(origin, embed_prompt(candidate), gradient, bound)['upper']
                        gain = score(candidate)-base
                        gains.append(gain)
                        total += 1
                        if upper < -EPS:
                            self.assertLess(gain, -EPS)
                            rejected += 1
                        else:
                            surviving.append(gain)
                self.assertEqual(max([0.] + gains), max([0.] + surviving))
        self.assertEqual(total, 29520)
        self.assertEqual(rejected, 9103)


if __name__ == '__main__':
    unittest.main()
