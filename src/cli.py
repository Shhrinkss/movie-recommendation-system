"""Command line interface.

Examples:
    python -m src.cli recommend --title "Inception" --n 5
    python -m src.cli recommend-user --user user_01 --n 5
    python -m src.cli hybrid --user user_01 --n 5
    python -m src.cli evaluate --k 5
    python -m src.cli list-movies
"""

import argparse
import sys

from src.collaborative import CollaborativeRecommender, UnknownUserError
from src.content_based import ContentBasedRecommender, UnknownTitleError
from src.data import load_dataset
from src.evaluate import evaluate, format_evaluation
from src.hybrid import HybridRecommender


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Movie recommendations from a small sample/synthetic dataset: "
            "content-based, collaborative, or a hybrid of both."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("recommend", help="Movies similar to a title you liked")
    p.add_argument("--title", required=True, help='e.g. --title "Inception"')
    p.add_argument("--n", type=int, default=5, help="How many to show (default 5)")

    p = sub.add_parser("recommend-user", help="Collaborative picks for a user")
    p.add_argument("--user", required=True, help="e.g. --user user_01")
    p.add_argument("--n", type=int, default=5, help="How many to show (default 5)")

    p = sub.add_parser("hybrid", help="Blended collaborative + content picks")
    p.add_argument("--user", required=True, help="e.g. --user user_01")
    p.add_argument("--n", type=int, default=5, help="How many to show (default 5)")

    p = sub.add_parser("evaluate", help="Hold-out RMSE/MAE and precision@k/recall@k")
    p.add_argument("--k", type=int, default=5, help="Ranking cut-off (default 5)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")

    sub.add_parser("list-movies", help="Show every movie in the sample catalogue")
    return parser


def _print_recommendations(header: str, results: list[dict], score_label: str) -> None:
    print(header)
    if not results:
        print("  (nothing left to recommend — this user has rated everything!)")
        return
    for rank, r in enumerate(results, start=1):
        score = r.get("predicted_rating", r.get("score"))
        line = (
            f"{rank}. {r['title']} ({r['year']}) "
            f"[{r['genres'].replace('|', ', ')}] — {score_label}: {score}"
        )
        if "content_score" in r:  # hybrid: also show why it ranked here
            line += f" (blended score: {r['score']})"
        print(line)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        movies, ratings = load_dataset()

        if args.command == "list-movies":
            print(f"{len(movies)} movies in the sample catalogue:")
            for _, m in movies.iterrows():
                print(
                    f"  {m['title']} ({m['year']}) "
                    f"[{str(m['genres']).replace('|', ', ')}]"
                )
        elif args.command == "recommend":
            model = ContentBasedRecommender(movies)
            exact = model.find_title(args.title)
            results = model.recommend(args.title, n=args.n)
            _print_recommendations(
                f"Because you liked '{exact}', you might also like:",
                results,
                "similarity",
            )
        elif args.command == "recommend-user":
            model = CollaborativeRecommender(movies, ratings)
            results = model.recommend_for_user(args.user, n=args.n)
            _print_recommendations(
                f"Top picks for {args.user} (collaborative filtering):",
                results,
                "predicted rating",
            )
        elif args.command == "hybrid":
            model = HybridRecommender(movies, ratings)
            results = model.recommend_for_user(args.user, n=args.n)
            _print_recommendations(
                f"Top picks for {args.user} (hybrid blend):",
                results,
                "predicted rating",
            )
        elif args.command == "evaluate":
            print(format_evaluation(evaluate(movies, ratings, k=args.k, seed=args.seed)))
    except (UnknownTitleError, UnknownUserError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
