"""Tune the adaptive rule on validation pairs, then evaluate all eligible test pairs."""

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np

from recommender import FAVOURITE, adaptive_weight, blend, group_scores


MIN_CANDIDATES = 5
GAP_CUTOFF = 0.5
SCALES = (0.25, 0.5, 1.0, 1.5, 2.0)
METHODS = ("raw", "percentile", "adaptive")


@dataclass
class Pair:
    a: int
    b: int
    films: np.ndarray
    gap: float
    raw: np.ndarray
    percentile: np.ndarray

    def scores(self, scale):
        weight = adaptive_weight(self.gap, scale)
        return {"raw": self.raw, "percentile": self.percentile,
                "adaptive": blend(self.raw, self.percentile, weight)}


def make_pair(model, a, b, films):
    raw, percentile = group_scores(model, a, b, films)
    return Pair(a, b, films, abs(float(model.means[a] - model.means[b])), raw, percentile)


def eligible_pairs(split, model, users):
    """Use only movie IDs to determine eligibility. Every rule gets the same candidates."""
    known = {u: set(np.flatnonzero((split.holdout[u] > 0) & model.eligible_movies))
             for u in users}
    for a, b in combinations(users, 2):
        shared = known[a] & known[b]
        if len(shared) >= MIN_CANDIDATES:
            # argmax returns the first maximum, so ties use the smallest MovieLens ID.
            yield make_pair(model, a, b, np.array(sorted(shared), dtype=int))


def observed_outcomes(split, model, pair):
    """Measured outcomes for already-rated candidates, used only for evaluation."""
    a_stars = split.holdout[pair.a, pair.films]
    b_stars = split.holdout[pair.b, pair.films]
    lower_rank = np.minimum(model.actual_percentiles(pair.a, a_stars),
                            model.actual_percentiles(pair.b, b_stars))
    return lower_rank >= FAVOURITE, (a_stars + b_stars) / 2, lower_rank


def tune_scale(split, model):
    """Select a gap scale on validation only. A tie prefers higher mean stars, then larger scale."""
    hits = np.zeros(len(SCALES), dtype=int)
    stars = np.zeros(len(SCALES))
    scales = np.asarray(SCALES)
    count = 0
    for pair in eligible_pairs(split, model, split.validation_users):
        weights = adaptive_weight(pair.gap, scales)[:, None]
        picks = np.argmax(blend(pair.raw, pair.percentile, weights), axis=1)
        favourite, mean_stars, _ = observed_outcomes(split, model, pair)
        hits += favourite[picks]
        stars += mean_stars[picks]
        count += 1
    if count == 0:
        raise ValueError("No eligible validation pairs. At least five shared held-out movies are needed.")
    best = max(range(len(SCALES)), key=lambda i: (hits[i], stars[i], SCALES[i]))
    rows = [{"scale": scale, "joint_favourite_rate": float(hits[i] / count),
             "mean_stars": float(stars[i] / count)}
            for i, scale in enumerate(SCALES)]
    return {"selected_scale": SCALES[best], "eligible_pairs": count,
            "possible_pairs": comb(len(split.validation_users), 2), "grid": rows}


@dataclass
class Totals:
    count: int = 0
    favourites: int = 0
    stars: float = 0.0
    lower_percentile: float = 0.0
    changed_from_raw: int = 0

    def record(self, favourite, stars, lower_percentile, changed):
        self.count += 1
        self.favourites += int(favourite)
        self.stars += float(stars)
        self.lower_percentile += float(lower_percentile)
        self.changed_from_raw += int(changed)

    def summary(self):
        def mean(total):
            return total / self.count if self.count else None

        return {"pairs": self.count, "joint_favourite_hits": self.favourites,
                "joint_favourite_rate": mean(self.favourites), "mean_stars": mean(self.stars),
                "mean_lower_percentile": mean(self.lower_percentile),
                "pick_differs_from_raw": self.changed_from_raw}


def evaluate_test(split, model, scale):
    groups = {g: {method: Totals() for method in METHODS}
              for g in ("all", "similar", "different")}
    users = set()
    candidate_count = 0
    for pair in eligible_pairs(split, model, split.test_users):
        users.update((pair.a, pair.b))
        candidate_count += len(pair.films)
        band = "similar" if pair.gap < GAP_CUTOFF else "different"
        choices = {name: int(np.argmax(scores)) for name, scores in pair.scores(scale).items()}
        favourites, stars, lower = observed_outcomes(split, model, pair)
        for name, index in choices.items():
            outcome = (favourites[index], stars[index], lower[index], index != choices["raw"])
            groups["all"][name].record(*outcome)
            groups[band][name].record(*outcome)

    count = groups["all"]["raw"].count
    if count == 0:
        raise ValueError("No eligible test pairs for this split.")
    # Individual error uses each held-out test rating once, including rare movies.
    local_users, films = np.nonzero(split.holdout[split.test_users])
    test_users = split.test_users[local_users]
    errors = model.predicted[test_users, films] - split.holdout[test_users, films]
    return {
        "possible_pairs": comb(len(split.test_users), 2), "eligible_pairs": count,
        "represented_users": len(users), "mean_candidates": candidate_count / count,
        "knn_heldout_ratings": len(errors), "knn_mae": float(np.abs(errors).mean()),
        "knn_rmse": float(np.sqrt(np.mean(errors ** 2))),
        "groups": {band: {method: totals.summary() for method, totals in methods.items()}
                   for band, methods in groups.items()},
    }
