"""Honest evaluation on held-out ratings.

We hide 20% of the (synthetic) ratings, train collaborative filtering
on the other 80%, then check two things on the hidden part:

- Rating prediction: RMSE and MAE of predicted vs actual stars,
  compared with a dumb baseline that always guesses the average.
- Ranking: precision@k and recall@k — of the top-k movies we
  recommend to a user, how many did they actually rate 4+ in the
  held-out set, and what share of their held-out favourites did we find?

Everything is seeded, so the same command gives the same numbers.
These numbers only describe my little synthetic dataset.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.collaborative import CollaborativeRecommender

RELEVANT_THRESHOLD = 4.0


def evaluate(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    k: int = 5,
    test_size: float = 0.2,
    seed: int = 42,
) -> dict:
    """Hold-out evaluation; returns a dict of metrics."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    train, test = train_test_split(
        ratings, test_size=test_size, random_state=seed, shuffle=True
    )
    model = CollaborativeRecommender(movies, train.reset_index(drop=True))
    baseline = float(train["rating"].mean())

    errors, baseline_errors = [], []
    for _, row in test.iterrows():
        if row["user_id"] not in model.user_item.index:
            continue  # user ended up only in the test split: can't predict
        predicted = model.predict_rating(row["user_id"], int(row["movie_id"]))
        errors.append(predicted - float(row["rating"]))
        baseline_errors.append(baseline - float(row["rating"]))
    errors = np.array(errors)
    baseline_errors = np.array(baseline_errors)

    precisions, recalls = [], []
    for user_id, user_test in test.groupby("user_id"):
        if user_id not in model.user_item.index:
            continue
        relevant = {
            int(m)
            for m in user_test.loc[
                user_test["rating"] >= RELEVANT_THRESHOLD, "movie_id"
            ]
        }
        if not relevant:
            continue
        recommended = {
            r["movie_id"] for r in model.recommend_for_user(user_id, n=k)
        }
        hits = len(recommended & relevant)
        precisions.append(hits / k)
        recalls.append(hits / len(relevant))

    return {
        "seed": seed,
        "k": k,
        "train_ratings": int(len(train)),
        "test_ratings": int(len(test)),
        "rmse": round(float(np.sqrt(np.mean(errors**2))), 4),
        "mae": round(float(np.mean(np.abs(errors))), 4),
        "baseline_rmse": round(float(np.sqrt(np.mean(baseline_errors**2))), 4),
        "precision_at_k": round(float(np.mean(precisions)), 4) if precisions else 0.0,
        "recall_at_k": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        "users_evaluated_for_ranking": len(precisions),
    }


def format_evaluation(metrics: dict) -> str:
    lines = [
        "Evaluation on held-out synthetic ratings "
        f"(seed={metrics['seed']}, train={metrics['train_ratings']}, "
        f"test={metrics['test_ratings']})",
        f"  RMSE (collaborative): {metrics['rmse']:.4f}",
        f"  MAE  (collaborative): {metrics['mae']:.4f}",
        f"  RMSE (always guess the average): {metrics['baseline_rmse']:.4f}",
        f"  Precision@{metrics['k']}: {metrics['precision_at_k']:.4f}",
        f"  Recall@{metrics['k']}:    {metrics['recall_at_k']:.4f} "
        f"({metrics['users_evaluated_for_ranking']} users had a 4+ star "
        "movie in the held-out set)",
        "Note: small synthetic dataset for learning — these numbers "
        "don't describe any real audience.",
    ]
    return "\n".join(lines)
