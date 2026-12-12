"""Command-line entry point for a two-viewer movie recommender."""

import argparse
import json
from pathlib import Path

import numpy as np

from data_io import (DEFAULT_ARCHIVE, DEFAULT_SEED, DIGEST, load_movies, read_archive,
                     save_bytes, split_ratings)
from experiment import (GAP_CUTOFF, MIN_CANDIDATES, eligible_pairs, evaluate_test,
                        make_pair, tune_scale)
from recommender import (FAVOURITE, K, MIN_COMMON, MIN_FILM_RATINGS, SHRINKAGE,
                         adaptive_weight, fit)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE,
                        help="path for the official ml-100k.zip (downloaded if absent)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="split seed (default: 3106)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="cache and verify the dataset for offline use")

    evaluate = commands.add_parser("evaluate", help="tune on validation pairs and evaluate on test pairs")
    evaluate.add_argument("--out", type=Path, default=Path("results/metrics.json"),
                          help="write the aggregate benchmark to this JSON file")

    demo = commands.add_parser("demo", help="compare the three picks on a held-out movie night")
    select = demo.add_mutually_exclusive_group()
    select.add_argument("--case", choices=("disagree", "similar", "different"), default="disagree",
                        help="disagree = adaptive and raw choose different movies (default)")
    select.add_argument("--users", type=int, nargs=2, metavar=("A", "B"),
                        help="select a particular pair of test viewers by MovieLens ID")
    reveal = demo.add_mutually_exclusive_group()
    reveal.add_argument("--reveal", action="store_true", help="print the actual ratings immediately")
    reveal.add_argument("--interactive", action="store_true", help="pause before revealing actual ratings")

    recommend = commands.add_parser("recommend", help="rank unseen movies for two existing viewers")
    recommend.add_argument("users", type=int, nargs=2, metavar="ID",
                           help="two distinct MovieLens viewer IDs")
    recommend.add_argument("--top", type=int, default=5, help="titles per rule (default: 5)")
    return parser


def validate_user_ids(ids, n_users):
    a, b = ids
    if a == b:
        raise ValueError("Choose two distinct viewers.")
    if min(ids) < 1 or max(ids) > n_users:
        raise ValueError(f"MovieLens viewer IDs must be between 1 and {n_users}.")
    return a - 1, b - 1


def demo_pair(args, split, model, scale):
    if args.users:
        users = validate_user_ids(args.users, len(model.means))
        if not set(users).issubset(split.test_users):
            raise ValueError("Both demo viewers must be in the test cohort. Try 'demo --case disagree'.")
        case = next(eligible_pairs(split, model, users), None)
        if case is None:
            raise ValueError(f"These viewers share fewer than {MIN_CANDIDATES} eligible held-out movies.")
        return case

    for case in eligible_pairs(split, model, split.test_users):
        if args.case == "disagree":
            scores = case.scores(scale)
            if np.argmax(scores["adaptive"]) != np.argmax(scores["raw"]):
                return case
        elif (args.case == "similar") == (case.gap < GAP_CUTOFF):
            return case
    raise ValueError("No test pair matches this case. Try a different case or split seed.")


def show_demo(args, split, model, titles, scale):
    pair = demo_pair(args, split, model, scale)
    a, b = pair.a, pair.b
    weight = adaptive_weight(pair.gap, scale)
    print(f"Viewers {a + 1} and {b + 1} | {len(pair.films)} shared held-out candidates")
    for user in (a, b):
        print(f"  Viewer {user + 1}: {np.count_nonzero(split.train[user])} training ratings, "
              f"average {model.means[user]:.2f} stars")
    print(f"Gap {pair.gap:.2f} stars | validation scale {scale:g} | percentile weight {weight:.1%}")
    choices = {}
    print("\nPredicted picks (one winner per rule)")
    for name, scores in pair.scores(scale).items():
        index = int(np.argmax(scores))
        movie = pair.films[index]
        choices[name] = movie
        print(f"  {name:10} {titles[movie]} [#{movie + 1}]")
        print(f"             predicted stars {model.predicted[a, movie]:.2f}, "
              f"{model.predicted[b, movie]:.2f} | personal percentiles "
              f"{model.percentiles[a, movie]:.0%}, {model.percentiles[b, movie]:.0%}"
              f" | group score {scores[index]:.3f}")
    if args.interactive:
        input("\nPress Enter to reveal both viewers' actual ratings ... ")
    if args.reveal or args.interactive:
        print("\nActual ratings (hidden from the recommender)")
        for name, movie in choices.items():
            stars = split.holdout[[a, b], movie]
            ranks = model.midranks[[a, b], stars.astype(int) - 1]
            hit = "yes" if min(ranks) >= FAVOURITE else "no"
            print(f"  {name:10} {titles[movie]}: {stars[0]}, {stars[1]} stars | "
                  f"both personal favourites: {hit}")


def show_recommendations(model, ratings, titles, users, scale, top):
    a, b = users
    films = np.flatnonzero((ratings[a] == 0) & (ratings[b] == 0) & model.eligible_movies)
    if not len(films):
        raise ValueError("No eligible unseen movies for this pair.")
    pair = make_pair(model, a, b, films)
    weight = adaptive_weight(pair.gap, scale)
    print(f"Viewers {a + 1} and {b + 1} | {len(films)} unseen candidates | "
          f"gap {pair.gap:.2f} | adaptive percentile weight {weight:.1%}")
    for name, scores in pair.scores(scale).items():
        print(f"\n{name.title()}")
        for rank, i in enumerate(np.argsort(-scores, kind="stable")[:top], 1):
            film = films[i]
            print(f"  {rank}. {titles[film]} [#{film + 1}] | predicted stars "
                  f"{model.predicted[a, film]:.2f}, {model.predicted[b, film]:.2f}")


def run_evaluation(args, ratings, split, model, tuning):
    test = evaluate_test(split, model, tuning["selected_scale"])
    results = {
        "dataset": "MovieLens 100K", "archive_sha256": DIGEST, "seed": args.seed,
        "users": ratings.shape[0], "movies": ratings.shape[1],
        "ratings": int(np.count_nonzero(ratings)), "train_ratings": int(np.count_nonzero(split.train)),
        "validation_users": len(split.validation_users), "test_users": len(split.test_users),
        "validation_ratings": int(np.count_nonzero(split.holdout[split.validation_users])),
        "test_ratings": int(np.count_nonzero(split.holdout[split.test_users])),
        "settings": {"neighbours": K, "min_common": MIN_COMMON, "similarity_shrinkage": SHRINKAGE,
                     "min_film_ratings": MIN_FILM_RATINGS, "min_shared_candidates": MIN_CANDIDATES,
                     "favourite_percentile": FAVOURITE, "gap_cutoff_stars": GAP_CUTOFF},
        "tuning": tuning, "test": test,
    }
    content = json.dumps(results, indent=2, allow_nan=False) + "\n"
    save_bytes(args.out, content.encode("utf-8"))
    print(f"Validation: {tuning['eligible_pairs']:,} pairs | selected scale: {tuning['selected_scale']:g}")
    print(f"Test: {test['eligible_pairs']:,} eligible pairs | individual k-NN MAE: {test['knn_mae']:.3f}")
    print("\nGroup      Rule          Pairs    Joint favourites    Mean stars")
    for band, methods in test["groups"].items():
        for name, stats in methods.items():
            if stats["pairs"]:
                print(f"{band:10} {name:10} {stats['pairs']:7,}"
                      f" {stats['joint_favourite_rate']:18.3%} {stats['mean_stars']:13.4f}")
    print(f"\nSaved {args.out}")


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.seed < 0:
            raise ValueError("Choose a nonnegative seed.")
        if args.command == "download":
            read_archive(args.archive)
            print(f"Verified {args.archive}")
            return
        ratings, titles = load_movies(args.archive)
        if args.command == "recommend":
            users = validate_user_ids(args.users, len(ratings))
            if args.top < 1:
                raise ValueError("--top must be at least 1.")
        split = split_ratings(ratings, args.seed)
        model = fit(split.train)
        tuning = tune_scale(split, model)
        scale = tuning["selected_scale"]
        if args.command == "evaluate":
            run_evaluation(args, ratings, split, model, tuning)
        elif args.command == "demo":
            show_demo(args, split, model, titles, scale)
        else:
            # Serving can use all known ratings after the weight has been selected.
            show_recommendations(fit(ratings), ratings, titles, users, scale, args.top)
    except (ValueError, OSError, EOFError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
