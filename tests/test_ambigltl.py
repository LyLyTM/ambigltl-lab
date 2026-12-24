import unittest
from fractions import Fraction as F

from ambigltl.core import (
    A, B, READING_SETS, class_census, clear_weights, cover_probability,
    evaluate, expected_distinct, flag_precision, flag_probability,
    intended_hit, majority_error, optimal_questions, random_questions,
    recognition_probability, separation, signature, verdict_shares,
)

SKEW = [F(4, 5), F(1, 10), F(1, 10)]
HARD = clear_weights(F(3, 5))


class TestLTLf(unittest.TestCase):
    def test_strong_next_false_at_end(self):
        self.assertFalse(evaluate(("X", A), (1,)))
        self.assertTrue(evaluate(("X", A), (0, 1)))

    def test_until_needs_witness(self):
        self.assertTrue(evaluate(("U", A, B), (1, 1, 2)))
        self.assertFalse(evaluate(("U", A, B), (1, 1, 1)))
        self.assertTrue(evaluate(("W", A, B), (1, 1, 1)))

    def test_until_plus_eventually_collapses_finite(self):
        fs = READING_SETS["until vs until+eventually"]
        self.assertEqual(signature(fs[0], 4), signature(fs[1], 4))
        self.assertEqual(verdict_shares(fs, 4)[0], F(0))

    def test_always_eventually_collapses_to_last(self):
        fs = READING_SETS["always-eventually scope"]
        self.assertEqual(signature(fs[0], 4), signature(fs[1], 4))
        self.assertNotEqual(signature(fs[0], 4), signature(fs[2], 4))

    def test_census_size5(self):
        n, classes, largest, share = class_census(5, 4)
        self.assertEqual((n, classes, largest), (2134, 368, 182))
        self.assertEqual(share, F(45770, 2275911))

    def test_discriminating_until_rare(self):
        fs = READING_SETS["until vs weak-until"]
        self.assertEqual(verdict_shares(fs, 4)[0], F(1, 256))
        self.assertEqual(verdict_shares(fs, 5)[0], F(1, 1024))

    def test_verdict_shares_sum_to_one(self):
        for fs in READING_SETS.values():
            self.assertEqual(sum(verdict_shares(fs, 4)), F(1))

    def test_recognition_random_runs(self):
        self.assertEqual(recognition_probability(F(1, 256), 256),
                         1 - F(255, 256) ** 256)


class TestFlag(unittest.TestCase):
    def test_flag_formula(self):
        self.assertEqual(flag_probability([F(1, 2), F(1, 2)], 5), F(15, 16))

    def test_clear_hard_flags_more_than_ambiguous_skewed(self):
        self.assertGreater(flag_probability(HARD, 5), flag_probability(SKEW, 5))
        self.assertEqual(flag_probability(HARD, 5), F(114, 125))
        self.assertEqual(flag_probability(SKEW, 5), F(6723, 10000))

    def test_dominant_mass_identity(self):
        # Same dominant mass 4/5: clear p=4/5 and skewed ambiguous flag alike.
        clear = flag_probability(clear_weights(F(4, 5)), 5)
        self.assertLess(abs(clear - flag_probability(SKEW, 5)), F(1, 1000))

    def test_error_spread_barely_moves_flag(self):
        f1 = flag_probability(clear_weights(F(3, 5), 1), 5)
        f32 = flag_probability(clear_weights(F(3, 5), 32), 5)
        self.assertLess(f32 - f1, F(1, 50))

    def test_single_reading_never_flags(self):
        self.assertEqual(flag_probability([F(1)], 10), F(0))


class TestSeparation(unittest.TestCase):
    def test_bayes_error_large_at_n5(self):
        tv, err = separation(HARD, SKEW, 5)
        self.assertEqual(tv, F(71, 200))
        self.assertEqual(err, F(129, 400))

    def test_more_samples_help_slowly(self):
        errs = [separation(HARD, SKEW, n)[1] for n in (3, 5, 10, 20)]
        self.assertEqual(errs, sorted(errs, reverse=True))
        self.assertGreater(errs[-1], F(1, 10))

    def test_flag_precision_low_at_low_prevalence(self):
        fa, fc = flag_probability(SKEW, 5), flag_probability(HARD, 5)
        self.assertEqual(flag_precision(F(1, 10), fa, fc), F(249, 3289))
        self.assertLess(flag_precision(F(1, 2), fa, fc), F(1, 2))


class TestListing(unittest.TestCase):
    def test_cover_uniform(self):
        self.assertEqual(cover_probability([F(1, 3)] * 3, 5), F(50, 81))

    def test_cover_skewed_much_worse(self):
        self.assertLess(cover_probability(SKEW, 10),
                        cover_probability([F(1, 3)] * 3, 10) / 2)

    def test_expected_distinct_bounds(self):
        self.assertLess(expected_distinct(SKEW, 10), F(5, 2))
        self.assertGreater(expected_distinct([F(1, 3)] * 3, 10), F(29, 10))


class TestClarification(unittest.TestCase):
    def test_optimal_until_one_question(self):
        fs = READING_SETS["until vs weak-until"]
        self.assertEqual(optimal_questions(fs, [F(1, 2)] * 2, 4), F(1))
        self.assertEqual(random_questions(fs, [F(1, 2)] * 2, 4), F(256))

    def test_optimal_order_three_readings(self):
        fs = READING_SETS["eventually-both order"]
        w = [F(1, 3)] * 3
        self.assertEqual(optimal_questions(fs, w, 4), F(5, 3))
        self.assertEqual(random_questions(fs, w, 4), F(896, 51))

    def test_equivalent_readings_impossible(self):
        fs = READING_SETS["always-eventually scope"]
        w = [F(1, 3)] * 3
        self.assertIsNone(optimal_questions(fs, w, 4))
        self.assertIsNone(random_questions(fs, w, 4))

    def test_skewed_prior_cheaper(self):
        fs = READING_SETS["next scope"]
        uniform = optimal_questions(fs, [F(1, 3)] * 3, 4)
        skewed = optimal_questions(fs, SKEW, 4)
        self.assertLess(skewed, uniform)

    def test_majority_error(self):
        self.assertEqual(majority_error(F(1, 4), 1), F(1, 4))
        self.assertLess(majority_error(F(1, 4), 9), F(1, 20))
        self.assertGreater(majority_error(F(2, 5), 15), F(1, 5))


class TestIntendedHit(unittest.TestCase):
    def test_sample_match_uniform_intended(self):
        self.assertEqual(intended_hit(SKEW, [F(1, 3)] * 3, "sample"), F(1, 3))

    def test_dominant_beats_sample_when_intended_skewed(self):
        self.assertEqual(intended_hit(SKEW, SKEW, "sample"), F(33, 50))
        self.assertEqual(intended_hit(SKEW, SKEW, "dominant"), F(4, 5))

    def test_list_all_perfect(self):
        self.assertEqual(intended_hit(SKEW, SKEW, "list"), F(1))


if __name__ == "__main__":
    unittest.main()
