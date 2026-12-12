"""Mean-centred user k-NN and the three two-viewer scoring rules."""

from dataclasses import dataclass

import numpy as np


K = 30
MIN_COMMON = 5
SHRINKAGE = 10
MIN_FILM_RATINGS = 5
FAVOURITE = 2 / 3


def midrank_table(train):
    """Per-user percentile at each whole star, with half credit for ties."""
    counts = np.stack([(train == stars).sum(axis=1) for stars in range(1, 6)], axis=1)
    return (np.cumsum(counts, axis=1) - 0.5 * counts) / counts.sum(axis=1, keepdims=True)


def neighbour_similarities(train, means):
    """Cosine of mean-centred ratings over shared movies, dampened for low overlap."""
    seen = (train > 0).astype(np.float64)
    centred = (train - means[:, None]) * seen
    overlap = seen @ seen.T
    # Entry (a, b) sums a's squared deviations on films b has also rated.
    shared_energy = np.square(centred) @ seen.T
    norm = np.sqrt(shared_energy * shared_energy.T)
    valid = (overlap >= MIN_COMMON) & (norm > 0)
    similarity = np.zeros_like(norm)
    np.divide(centred @ centred.T, norm, out=similarity, where=valid)
    similarity *= overlap / (overlap + SHRINKAGE)
    np.maximum(similarity, 0, out=similarity)
    np.fill_diagonal(similarity, 0)
    return similarity, centred


@dataclass
class Model:
    means: np.ndarray
    predicted: np.ndarray
    percentiles: np.ndarray
    midranks: np.ndarray
    eligible_movies: np.ndarray

    def actual_percentiles(self, user, ratings):
        """Look up percentile ranks for known, nonzero whole-star ratings."""
        return self.midranks[user, ratings.astype(int) - 1]


def fit(train):
    """Predict stars using up to K positive neighbours who rated the target movie."""
    counts = (train > 0).sum(axis=1)
    if np.any(counts == 0):
        raise ValueError("The model needs training history for every viewer.")
    means = train.sum(axis=1) / counts
    similarity, centred = neighbour_similarities(train, means)
    predicted = np.broadcast_to(means[:, None], train.shape).copy()
    for film in range(train.shape[1]):
        raters = np.flatnonzero(train[:, film])
        if not len(raters):
            continue
        weights = similarity[:, raters]
        # Stable ordering makes tied similarities favour lower MovieLens user IDs.
        best = np.argsort(-weights, axis=1, kind="stable")[:, :K]
        top_weights = np.take_along_axis(weights, best, axis=1)
        total = top_weights.sum(axis=1)
        residuals = centred[raters[best], film]
        adjustment = np.zeros_like(means)
        np.divide((top_weights * residuals).sum(axis=1), total,
                  out=adjustment, where=total > 0)
        predicted[:, film] += adjustment
    np.clip(predicted, 1, 5, out=predicted)

    ranks = midrank_table(train)
    percentiles = np.empty_like(predicted)
    for user, row in enumerate(predicted):
        percentiles[user] = np.interp(row, [1, 2, 3, 4, 5], ranks[user])
    return Model(means, predicted, percentiles, ranks, (train > 0).sum(axis=0) >= MIN_FILM_RATINGS)


def group_scores(model, a, b, films):
    """Both component scores use a 0–1 scale and exactly the same star predictions."""
    stars = (model.predicted[a, films] + model.predicted[b, films]) / 2
    percentiles = (model.percentiles[a, films] + model.percentiles[b, films]) / 2
    return (stars - 1) / 4, percentiles


def adaptive_weight(gap, scale):
    """At a mean-rating gap of 'scale' stars, give percentiles full weight."""
    return np.minimum(gap / scale, 1.0)


def blend(raw, percentile, weight):
    return (1 - weight) * raw + weight * percentile
