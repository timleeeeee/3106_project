"""Small offline regression tests for the recommender and evaluation protocol."""

from dataclasses import replace
import unittest

import numpy as np

from data_io import split_ratings
from experiment import MIN_CANDIDATES, Pair, eligible_pairs, evaluate_test, make_pair, tune_scale
from recommender import adaptive_weight, blend, fit, midrank_table


class MethodTests(unittest.TestCase):
    def test_knn_hand_calculation_and_fallback(self):
        # Viewer 2 agrees with viewer 1 on the first five films and gives film 6 a 5.
        # Viewer 3 has opposite preferences and must not enter the prediction.
        train = np.array([[1, 2, 3, 4, 5, 0, 0],
                          [1, 2, 3, 4, 5, 5, 0],
                          [5, 4, 3, 2, 1, 1, 0]])
        model = fit(train)
        self.assertAlmostEqual(model.predicted[0, 5], 3 + (5 - 20 / 6))
        self.assertEqual(model.predicted[0, 6], 3)
        self.assertFalse(model.eligible_movies[6])

    def test_percentiles_count_ties_and_ignore_missing(self):
        train = np.array([[1, 3, 3, 5, 0]])
        np.testing.assert_allclose(midrank_table(train)[0], [.125, .25, .5, .75, .875])

    def test_adaptive_weight_and_common_scale(self):
        weights = adaptive_weight(np.array([0, .5, 1, 2]), 1.)
        np.testing.assert_allclose(weights, [0, .5, 1, 1])
        np.testing.assert_allclose(blend(.25, .75, weights), [.25, .5, .75, .75])

        # Identical training means set weight to zero, even when percentile scores differ.
        train = np.array([[1, 2, 3, 4, 5, 0], [2, 2, 3, 4, 4, 0]])
        model = fit(train)
        films = np.arange(6)
        pair = make_pair(model, 0, 1, films)
        expected_raw = (model.predicted[:, films].mean(axis=0) - 1) / 4
        np.testing.assert_allclose(pair.scores(1.)["adaptive"], expected_raw)

    def test_adaptive_can_pick_a_third_movie(self):
        pair = Pair(0, 1, np.array([10, 20, 30]), .5,
                    raw=np.array([.9, .8, .4]), percentile=np.array([.1, .6, .8]))
        winners = {rule: pair.films[np.argmax(scores)] for rule, scores in pair.scores(1.).items()}
        self.assertEqual(winners, {"raw": 10, "percentile": 30, "adaptive": 20})


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(23)
        cls.ratings = rng.integers(1, 6, size=(40, 100), dtype=np.uint8)
        cls.split = split_ratings(cls.ratings, seed=17)
        cls.model = fit(cls.split.train)

    def test_split_is_disjoint_complete_and_repeatable(self):
        s = self.split
        self.assertFalse(np.any((s.train > 0) & (s.holdout > 0)))
        np.testing.assert_array_equal(s.train + s.holdout, self.ratings)
        self.assertFalse(set(s.validation_users) & set(s.test_users))
        self.assertEqual(set(s.validation_users) | set(s.test_users), set(range(len(self.ratings))))
        np.testing.assert_array_equal(s.train, split_ratings(self.ratings, seed=17).train)

    def test_candidates_require_both_hidden_ratings_and_training_support(self):
        pair = next(eligible_pairs(self.split, self.model, self.split.test_users))
        self.assertGreaterEqual(len(pair.films), MIN_CANDIDATES)
        for user in (pair.a, pair.b):
            self.assertTrue(np.all(self.split.train[user, pair.films] == 0))
            self.assertTrue(np.all(self.split.holdout[user, pair.films] > 0))
        self.assertTrue(np.all(self.model.eligible_movies[pair.films]))
        self.assertTrue(np.all(np.diff(pair.films) > 0))

    def test_validation_ignores_test_outcomes(self):
        s = self.split
        altered = s.holdout.copy()
        ratings = altered[s.test_users]
        altered[s.test_users] = np.where(ratings > 0, 6 - ratings, 0)
        other = replace(s, holdout=altered)
        self.assertEqual(tune_scale(s, self.model), tune_scale(other, self.model))

    def test_all_rules_score_the_same_pairs(self):
        result = evaluate_test(self.split, self.model, 1.)
        groups = result["groups"]
        for method in groups["all"]:
            self.assertEqual(groups["all"][method]["pairs"], result["eligible_pairs"])
            self.assertEqual(groups["similar"][method]["pairs"] + groups["different"][method]["pairs"],
                             result["eligible_pairs"])
            self.assertLessEqual(groups["all"][method]["joint_favourite_hits"], result["eligible_pairs"])
        self.assertEqual(groups["all"]["raw"]["pick_differs_from_raw"], 0)


if __name__ == "__main__":
    unittest.main()
