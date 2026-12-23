import pytest

from src.evaluate import evaluate
from src.hybrid import HybridRecommender


def test_hybrid_excludes_rated_and_sorts(movies, ratings):
    model = HybridRecommender(movies, ratings)
    results = model.recommend_for_user("user_01", n=5)
    assert len(results) == 5
    rated = set(ratings.loc[ratings["user_id"] == "user_01", "movie_id"])
    assert not ({r["movie_id"] for r in results} & rated)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_evaluate_returns_sensible_metrics(movies, ratings):
    metrics = evaluate(movies, ratings, k=5, seed=42)
    assert metrics["train_ratings"] + metrics["test_ratings"] == len(ratings)
    assert 0 < metrics["rmse"] < 2
    assert 0 < metrics["mae"] <= metrics["rmse"]
    assert 0.0 <= metrics["precision_at_k"] <= 1.0
    assert 0.0 <= metrics["recall_at_k"] <= 1.0
    assert metrics["users_evaluated_for_ranking"] > 0


def test_evaluate_is_deterministic(movies, ratings):
    assert evaluate(movies, ratings, seed=7) == evaluate(movies, ratings, seed=7)


def test_evaluate_rejects_bad_k(movies, ratings):
    with pytest.raises(ValueError):
        evaluate(movies, ratings, k=0)
